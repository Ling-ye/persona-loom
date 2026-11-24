"""Leakage checks, exact target export and atomic immutable dataset publication."""
from __future__ import annotations

import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from ..models import digest, now
from .character import character_for, voice_dossier
from .contracts import BehaviorPack, DatasetRelease, DialogueRecord
from .generation import deterministic_checks
from .store import file_hash, read_rows, write_json, write_rows


def isolation_keys(record):
    keys = set(record.plan.group_ids) | {"scenario:" + record.plan.family}
    keys.update("failure:" + key for key in record.failure_case_ids)
    for transform in record.lineage:
        keys.update("parent:" + p for p in transform.parent_ids)
    return keys


def assert_isolation(records, store=None):
    groups, signatures, ids = {}, {}, set()
    for record in records:
        if record.id in ids:
            raise ValueError("Duplicate record: " + record.id)
        ids.add(record.id)
        keys = isolation_keys(record)
        if store:
            for ref in record.plan.evidence_ids:
                evidence = store.get("evidence", ref)
                if evidence["split"] != record.plan.split:
                    raise ValueError("Evidence split differs from dialogue: " + ref)
                keys.update(evidence["group_ids"])
        for key in keys:
            previous = groups.setdefault(key, record.plan.split)
            if previous != record.plan.split:
                raise ValueError("Cross-split source/event/family/derivation: " + key)
        signature = digest([m.content for m in record.messages if m.role == "user"])
        if signature in signatures:
            raise ValueError("Duplicate user conversation: " + record.id)
        signatures[signature] = record.id
    # Transitive overlap is covered: every shared node must have a single split.
    return {"groups": len(groups), "records": len(ids), "cross_split_conflicts": 0}


def carried_history(store, recipe_id):
    """Keep earlier metadata rewrites auditable when data crosses another version."""
    nodes = {r["target_record_id"]: r for r in store.objects("dialogue_reuse")}
    history = {}
    for root in [r for r in nodes.values() if r["recipe_id"] == recipe_id]:
        seen = {root["target_record_id"]}
        parent_id = root["source_record_id"]
        while parent_id in nodes:
            if parent_id in seen:
                raise ValueError("Cyclic dialogue reuse history")
            seen.add(parent_id)
            parent = nodes[parent_id]
            history[parent_id] = parent
            parent_id = parent["source_record_id"]
    recipes = {r["recipe_id"] for r in history.values()}
    bindings = [r for r in store.objects("data_reuse_binding") if r["recipe_id"] in recipes]
    return [history[key] for key in sorted(history)], bindings


def factory_rows(record: DialogueRecord):
    """Factory supports all/last; arbitrary target sets become masked prefixes."""
    from .context import assert_student_messages
    assert_student_messages(record.plan, record.messages)
    n = record.plan.turns
    targets = record.supervised_assistant_indices
    base = {
        **({"character_id": record.plan.character_id, "boundary_focus": record.plan.boundary_focus}
           if record.plan.character_id else {}),
        **({"input_policy": record.plan.input_policy,
            "student_system_mode": record.plan.student_system_mode,
            "student_context": record.plan.context.model_dump(mode="json")}
           if record.plan.input_policy else {}),
        "sample_id": record.id, "split": record.plan.split, "kind": "rewritten" if record.plan.category == "alignment"
        else "synthetic", "category": record.plan.category, "group_id": record.plan.family,
        "group_ids": record.plan.group_ids, "evidence_ids": record.plan.evidence_ids,
        "failure_case_ids": record.failure_case_ids, "behavior_id": record.plan.behavior_id,
        "behavior_sha256": record.plan.behavior_sha256,
        "review": {"accepted": bool(record.reviews) and all(r.accepted for r in record.reviews),
                   "reason": "Independent source/behavior/multi-turn review", "reviews": [r.model_dump() for r in record.reviews]},
        "human_reviewed": any(r.human for r in record.reviews),
        "record_sha256": digest(record.model_dump(mode="json")),
    }
    if targets == list(range(n)) or targets == [n - 1]:
        return [{**base, "messages": [m.model_dump() for m in record.messages],
                 "supervision": "all_assistant" if targets == list(range(n)) else "last_assistant"}]
    offset = int(record.messages[0].role == "system")
    return [{**base, "sample_id": record.id + f":target:{target}",
             "messages": [m.model_dump() for m in record.messages[:offset + 2 * (target + 1)]],
             "supervision": "last_assistant"} for target in targets]


def turn_bucket(turns):
    return "1" if turns == 1 else "2-6" if turns <= 6 else "7-12"


def supervision_statistics(records):
    """Report source dialogues and actual training sequences separately.

    A long source can become short segments or target prefixes. Only the
    exported sequences tell us whether SFT still sees multi-turn context.
    """
    def profile(items):
        buckets = Counter(turn_bucket(r.plan.turns) for r in items)
        exported = [row for r in items for row in factory_rows(r)]
        exported_buckets = Counter(turn_bucket(sum(m["role"] == "assistant" for m in row["messages"]))
                                   for row in exported)
        assistant_turns = sum(r.plan.turns for r in items)
        supervised_turns = sum(len(r.supervised_assistant_indices) for r in items)
        multi = sum(r.plan.turns > 1 for r in items)
        return {
            "dialogue_records": len(items),
            "turn_buckets": {key: buckets[key] for key in ("1", "2-6", "7-12")},
            "multi_turn_records": multi,
            "multi_turn_fraction": multi / len(items) if items else 0,
            "assistant_turns": assistant_turns,
            "supervised_assistant_turns": supervised_turns,
            "supervised_continuations": sum(i > 0 for r in items for i in r.supervised_assistant_indices),
            "history_only_assistant_turns": assistant_turns - supervised_turns,
            "exported_sequences": len(exported),
            "exported_turn_buckets": {key: exported_buckets[key] for key in ("1", "2-6", "7-12")},
        }
    records = list(records)
    return {**profile(records), "by_split": {
        split: profile([r for r in records if r.plan.split == split])
        for split in sorted({r.plan.split for r in records})}}


def statistics(records, count_text=None):
    body, lyrics = Counter(), Counter()
    for r in records:
        replies = [m.content for m in r.messages if m.role == "assistant"]
        for i in r.supervised_assistant_indices:
            lyric = r.annotations[i].lyric_text or ""
            text = replies[i].replace(lyric, "") if lyric else replies[i]
            count = count_text or len
            body[r.plan.category] += count(text)
            lyrics[r.plan.category] += count(lyric) if lyric else 0
    total = sum(body.values())
    return {
        "supervision_measure": "token" if count_text else "character_only_not_training_token",
        "token_measure_method": "encode each supervised body/lyric without special tokens; Factory audits full labels separately",
        "supervised_body": dict(body), "lyrics": dict(lyrics),
        "body_distribution": {k: v / total for k, v in body.items()} if total else {},
        "dialogue_turns": dict(Counter(str(r.plan.turns) for r in records)),
        "multi_turn_supervision": supervision_statistics(records),
        "categories": dict(Counter(r.plan.category for r in records)),
        "human_reviewed": sum(any(j.human for j in r.reviews) for r in records),
        "same_source_judges": sum(any(j.same_source_judge for j in r.reviews) for r in records),
    }


def publish(store, recipe, persona_id, output, count_text=None, factory_python=None, model=None, records_path=None):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("Release is immutable; choose a new directory")
    pack = BehaviorPack.model_validate(store.get("behavior", recipe.behavior_id))
    persona = store.get("persona", persona_id)
    human_reviews = store.objects("human_review")
    records = [DialogueRecord.model_validate(r) for r in store.objects("accepted")
               if r["plan"]["id"].startswith(recipe.id + ":")]
    logical = list(records)
    if recipe.production:
        from .character_authorization import verify_production_admission
        raw = [r.model_dump(mode="json") for r in logical]
        verify_production_admission(store, recipe, raw)
    if recipe.pilot:
        if records_path:
            raise ValueError("Pilot segments must come from the accepted logical conversations")
        segments = {s["plan_id"]: s["record_ids"] for s in store.objects("accepted_segments")}
        records = [item for r in logical for item in (
            [DialogueRecord.model_validate(store.get("reviewed", key)) for key in segments[r.plan.id]]
            if r.plan.id in segments else [r])]
    if records_path:
        records = [DialogueRecord.model_validate(r) for r in read_rows(records_path)]
        for record in records:
            reviewed = DialogueRecord.model_validate(store.get("reviewed", record.id))
            if reviewed != record:
                raise ValueError("Imported segment differs from its independently reviewed record")
    if not records:
        raise ValueError("No accepted dialogues to publish")
    for r in {r.id: r for r in ([*logical, *records] if recipe.pilot else records)}.values():
        if any(h["record_id"] == r.id and not h["accepted"] for h in human_reviews):
            raise ValueError("Human review rejected this record; repair it under a new ID: " + r.id)
        if r.persona_sha256 != digest(persona):
            raise ValueError("Dialogue belongs to a different or unbound PersonaSpec: " + r.id)
        if r.plan.behavior_id != pack.id or not r.reviews or not all(j.accepted for j in r.reviews):
            raise ValueError("Unreviewed/rejected/wrong-policy record: " + r.id)
        errors = deterministic_checks(r, pack, store)
        if errors:
            raise ValueError(f"Record {r.id}: {errors}")
    isolation = assert_isolation(records, store)
    if recipe.pilot:
        assert_isolation(logical, store)
    conversations = {}
    for r in records:
        key = r.conversation_id or r.plan.id
        previous = conversations.setdefault(key, r.plan.split)
        if previous != r.plan.split:
            raise ValueError("Conversation segments cross splits")
    counts = dict(Counter(conversations.values()))
    complete = all(counts.get(k, 0) == n for k, n in recipe.targets.items())
    if recipe.pilot and not complete:
        raise ValueError("Pilot logical conversation counts must match every split target")
    lengths = None
    if factory_python and model:
        from .tokenization import record_counts
        text_counts, lengths = record_counts(factory_python, model, records)
        count_text = text_counts.__getitem__
    stats = statistics(records, count_text)
    stats["human_reviewed"] = sum(any(h["record_id"] == r.id for h in human_reviews) for r in records)
    stats["conversation_tokens"] = lengths
    stats["training_segments"] = len(records)
    stats["over_cutoff"] = [key for key, length in (lengths or {}).items() if length > recipe.cutoff_len]
    stats["isolation"] = isolation
    stats["token_target"] = recipe.token_mixture
    stats["turn_target"] = recipe.turn_mixture
    stats["token_deviation"] = ({k: stats["body_distribution"].get(k, 0) - v
                                 for k, v in recipe.token_mixture.items()} if count_text else None)
    stats["gaps"] = {k: max(0, n - counts.get(k, 0)) for k, n in recipe.targets.items()}
    stats["training_ready"] = False
    pilot_report, factory_audit = None, None
    if recipe.pilot:
        from .pilot_release import validate_pilot_release
        from .tokenization import counts as encode_counts
        if not factory_python or not model:
            raise ValueError("Pilot release requires the real Factory encoder and model")
        pilot_report = validate_pilot_release(store, recipe, logical, records, lengths)
        actual_rows = [{**row, "id": row["sample_id"]}
                       for r in records for row in factory_rows(r)]
        factory_audit = encode_counts(factory_python, model, records=actual_rows)
        if (not factory_audit["labels_verified"] or len(factory_audit["records"]) != len(actual_rows)
                or {r["id"] for r in factory_audit["records"]} != {r["id"] for r in actual_rows} or any(
            r["tokens"] > recipe.cutoff_len for r in factory_audit["records"])
        ):
            raise ValueError("Actual Factory label/length audit failed")
        factory_audit.update(no_truncation=True, template="qwen3_5", enable_thinking=False)
        stats["logical_dialogues"] = supervision_statistics(logical)
        stats["pilot"] = pilot_report
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="." + output.name + "-", dir=output.parent))
    try:
        write_rows(stage / "dialogues.jsonl", records)
        if recipe.pilot:
            write_rows(stage / "conversations.jsonl", logical)
            write_json(stage / "factory-labels.json", factory_audit)
            write_json(stage / "run-binding.json", store.get("run_binding", recipe.id))
            write_rows(stage / "turn-reviews.jsonl", [dict(record_id=r.id, **store.get("turn_review", r.id))
                                                     for r in {r.id: r for r in [*logical, *records]}.values()])
            for kind in ("attempt_outcome", "technical_failure", "planning_technical_failure", "plan_rejection"):
                write_rows(stage / (kind + ".jsonl"), [r for r in store.objects(kind) if r["recipe_id"] == recipe.id])
            for kind in ("source_capture", "source_candidate", "source_review", "source_transcript", "natural_evidence"):
                write_rows(stage / (kind + ".jsonl"), store.objects(kind))
            interaction_ids = {i for r in logical for i in r.plan.interaction_ids}
            write_rows(stage / "interactions.jsonl", [store.get("interaction", i) for i in sorted(interaction_ids)])
        rows = [row for r in records for row in factory_rows(r)]
        for row in rows:
            original_id = row["sample_id"].split(":target:")[0]
            labels = [h for h in human_reviews if h["record_id"] == original_id]
            if labels:
                row["human_reviewed"] = True
                row["review"]["human_reviews"] = labels
        write_rows(stage / "records.jsonl", rows)
        for split in recipe.targets:
            write_rows(stage / (split + ".jsonl"), [r for r in rows if r["split"] == split])
        write_json(stage / "behavior.json", pack)
        if recipe.character_id:
            write_json(stage / "character.json", store.get("character", recipe.character_id))
            write_json(stage / "source-coverage.json", json.loads((store.root / "coverage.json").read_text(encoding="utf-8")))
            write_json(stage / "source-splits.json", store.get("character_splits", recipe.character_id))
            write_rows(stage / "character-sources.jsonl", store.objects("character_source"))
            voice = voice_dossier(store, character_for(store, pack, recipe=recipe))
            if voice:
                write_json(stage / "voice-dossier.json", voice)
        write_json(stage / "persona.json", persona)
        write_json(stage / "recipe.json", recipe)
        write_json(stage / "statistics.json", stats)
        write_json(stage / "retired-cases.json", sorted(store.used_evaluations()))
        write_rows(stage / "human-reviews.jsonl", [h for h in human_reviews if h["record_id"] in {r.id for r in records}])
        evidence_ids = sorted({ref for r in records for ref in r.plan.evidence_ids})
        write_rows(stage / "evidence.jsonl", [store.get("evidence", ref) for ref in evidence_ids])
        call_ids = {c for r in records for c in r.generation_call_ids}
        if recipe.pilot:
            plan_audits = [a for a in store.objects("plan_fit") if a["slot_id"].startswith(recipe.id + ":")]
            write_rows(stage / "plan-fit.jsonl", plan_audits)
            call_ids.update(a["call_id"] for a in plan_audits)
            actor_styles = [a for a in store.objects("actor_style") if a["plan_id"].startswith(recipe.id + ":")]
            write_rows(stage / "actor-style.jsonl", actor_styles)
            protocol_failures = [a for a in store.objects("review_protocol_failure")
                                 if a["record_id"].startswith(recipe.id + ":")]
            write_rows(stage / "review-protocol-failures.jsonl", protocol_failures)
            call_ids.update(a["call_id"] for a in [*actor_styles, *protocol_failures])
            candidates = [r for r in store.objects("generated") if r["plan"]["id"].startswith(recipe.id + ":")]
            write_rows(stage / "attempt-candidates.jsonl", candidates)
            call_ids.update(c for r in candidates for c in r["generation_call_ids"])
            if recipe.optimization:
                for kind in ("dialogue_checkpoint", "suffix_repair"):
                    saved = [r for r in store.objects(kind)
                             if (r.get("record_id") or r.get("target_record_id", "")).startswith(recipe.id + ":")]
                    write_rows(stage / (kind.replace("_", "-") + ".jsonl"), saved)
                    call_ids.update(c for r in saved for c in r.get("generation_call_ids", []))
                from .performance import report as performance_report
                write_json(stage / "throughput.json", performance_report(store, recipe))
            attempt_reviews = [dict(record_id=row["id"], **json.loads(row["payload"]))
                               for row in store.connection.execute(
                                   "SELECT id,payload FROM objects WHERE kind='turn_review' ORDER BY id")
                               if row["id"].startswith(recipe.id + ":")]
            write_rows(stage / "attempt-reviews.jsonl", attempt_reviews)
            call_ids.update(a["call_id"] for a in attempt_reviews if a.get("call_id"))
            fingerprint = store.get("run_binding", recipe.id)["id"]
            call_ids.update(row["id"] for row in store.connection.execute(
                "SELECT id,payload FROM objects WHERE kind='teacher_call'") if fingerprint in row["payload"])
            reused = [a for a in store.objects("plan_reuse") if a["recipe_id"] == recipe.id]
            if reused:
                write_rows(stage / "plan-reuse.jsonl", reused)
                call_ids.update(a["source_review"]["call_id"] for a in reused)
            for kind in ("data_reuse_binding", "dialogue_reuse"):
                carried = [r for r in store.objects(kind) if r["recipe_id"] == recipe.id]
                if carried:
                    write_rows(stage / (kind.replace("_", "-") + ".jsonl"), carried)
                    if kind == "dialogue_reuse":
                        call_ids.update(r["source_turn_review"]["call_id"] for r in carried)
                        history, history_bindings = carried_history(store, recipe.id)
                        if history:
                            write_rows(stage / "dialogue-reuse-history.jsonl", history)
                            write_rows(stage / "data-reuse-history-bindings.jsonl", history_bindings)
                            call_ids.update(r["source_turn_review"]["call_id"] for r in history)
                            call_ids.update(c for r in history for c in r["source_record"]["generation_call_ids"])
            recovered = [r for r in store.objects("generated_candidate_recovery")
                         if r["target_plan"]["id"].startswith(recipe.id + ":")]
            if recovered:
                for proof in recovered:
                    checkpoint = proof["source_checkpoint"]
                    if (proof["source_checkpoint_payload_sha256"] != digest(checkpoint)
                            or checkpoint["state_sha256"] != digest({k: v for k, v in checkpoint.items() if k != "state_sha256"})):
                        raise ValueError("Recovered teacher candidate checkpoint changed")
                write_rows(stage / "generated-candidate-recovery.jsonl", recovered)
                write_rows(stage / "recovery-source-checkpoints.jsonl", [r["source_checkpoint"] for r in recovered])
                call_ids.update(c for r in recovered for c in r["source_checkpoint"]["generation_call_ids"])
            source_provenance = source_call_provenance(store)
            call_ids.update(source_provenance['call_ids'])
            for filename, key in (
                ('agent-source-selections.jsonl', 'agent_selections'),
                ('source-authorizations.jsonl', 'authorizations'),
                ('interview-candidates.jsonl', 'interview_candidates'),
                ('interview-parent-evidence.jsonl', 'interview_parent_evidence'),
                ('interview-source-versions.jsonl', 'interview_source_versions'),
            ):
                write_rows(stage / filename, source_provenance[key])
            write_json(stage / 'export-engine-provenance.json', {
                'release_module_sha256': file_hash(Path(__file__)),
                'generation_run_fingerprint': fingerprint,
                'generation_and_review_unchanged': True,
            })
            from .scenario_revision import export_revision_history
            call_ids.update(export_revision_history(store, recipe, stage))
        for r in records:
            for kind, key in (("review_provenance", r.id), ("plan_provenance", r.plan.id)):
                try:
                    call_ids.add(store.get(kind, key)["call_id"])
                except ValueError:
                    # Human/imported records may have no teacher call for that stage.
                    pass
        write_rows(stage / "calls.jsonl", [{"id": ref, **store.get("teacher_call", ref)} for ref in sorted(call_ids)])
        manifest = DatasetRelease(
            id=output.name, behavior_id=pack.id, behavior_sha256=pack.fingerprint,
            persona_sha256=digest(persona), recipe_sha256=digest(recipe.model_dump()),
            files={p.name: file_hash(p) for p in stage.iterdir() if p.is_file()},
            counts=counts, targets=recipe.targets, complete=complete,
            audit_status=("awaiting_agent_calibration" if recipe.production and recipe.production.reviewer == "agent"
                          else "awaiting_human_calibration" if recipe.pilot else "candidate"),
            statistics=stats, created_at=now())
        write_json(stage / "manifest.json", manifest)
        stage.rename(output)
    except Exception:
        shutil.rmtree(stage)
        raise
    return manifest.model_dump(mode="json")


def verify_release(root):
    root = Path(root)
    manifest = DatasetRelease.model_validate_json((root / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest.files.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or file_hash(path) != expected:
            raise ValueError("Release hash mismatch: " + name)
    actual = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()} - {"manifest.json"}
    if actual != set(manifest.files):
        raise ValueError("Unmanifested or missing release files")
    return manifest


def source_call_provenance(store):
    """Keep agent source selections distinct from genuine teacher calls."""
    from .delegated_sources import verify_agent_receipt, verify_interview_candidate
    from .sources import SourceCandidate, verify_candidate

    candidates = {c['id']: c for c in store.objects('source_candidate')}
    interviews = {c['id']: c for c in store.objects('interview_candidate')}
    calls, reviewed, authorizations, selections = set(), {}, {}, []
    for receipt in store.objects('source_review'):
        if receipt.get('reviewer') != 'agent':
            continue
        key = receipt['candidate_id']
        if key in candidates:
            candidate = candidates[key]
            verify_candidate(store, SourceCandidate.model_validate(candidate))
        elif key in interviews:
            candidate = interviews[key]
            verify_interview_candidate(store, candidate)
        else:
            raise ValueError('Agent source review has no original candidate: ' + key)
        authorization = verify_agent_receipt(store, receipt, candidate)
        authorizations[authorization['id']] = authorization
        calls.add(receipt['review_call_id'])
        reviewed[key] = receipt
    for candidate in candidates.values():
        producer = candidate['teacher_call_id']
        if not producer.startswith('agent:'):
            store.get('teacher_call', producer)  # A missing real model call remains an error.
            calls.add(producer)
            continue
        if candidate['id'] not in reviewed:
            raise ValueError('Agent source selection lacks its bound independent audit: ' + candidate['id'])
        receipt = reviewed[candidate['id']]
        selections.append({
            'candidate_id': candidate['id'], 'candidate_sha256': digest(candidate),
            'origin': 'agent_source_selection', 'producer_id': producer,
            'capture_id': candidate['capture_id'], 'capture_sha256': candidate['source_sha256'],
            'source_span_verified': True, 'source_review_id': 'source-review-' + digest(receipt),
            'actual_review_call_id': receipt['review_call_id'], 'authorization_id': receipt['authorization_id'],
            'decision': receipt['label']['decision'], 'teacher_selection_call_claimed': False,
            'human_review_claimed': False, 'audio_verification_claimed': False,
        })
    parents = {c['source_evidence_id']: store.get('evidence', c['source_evidence_id']) for c in interviews.values()}
    versions = {p['version_id']: {'id': p['version_id'], **store.get('source_version', p['version_id'])}
                for p in parents.values()}
    return {'call_ids': calls, 'agent_selections': selections,
            'authorizations': list(authorizations.values()), 'interview_candidates': list(interviews.values()),
            'interview_parent_evidence': list(parents.values()), 'interview_source_versions': list(versions.values())}
