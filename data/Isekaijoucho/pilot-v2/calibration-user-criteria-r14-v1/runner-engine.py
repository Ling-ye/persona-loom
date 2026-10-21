"""Rejudge frozen pairs with full sources, without revealing human selections."""
from __future__ import annotations

import tempfile
from pathlib import Path

from pydantic import ValidationError

from ..models import AdapterError, digest
from . import calibration
from .calibration_feedback import ASSETS, indexed, load_json, wilson_interval
from .contracts import DialogueRecord, Recipe
from .execution import run_workers
from .preference_judging import evaluation_order, judge_with_preferences, preference_examples
from .release import verify_release
from .store import file_hash, read_rows, write_json, write_rows
from .user_style import independent_style_cases, judge_user_style, validate_feedback_profile


def rejudge(store, teacher, bundle, feedback, release, output, *, max_new=None, concurrency=2,
            max_inflight=2, resume=False, strategy="context_v2", style_profile=None):
    bundle, feedback, release, output = (Path(p).resolve() for p in (bundle, feedback, release, output))
    if output.exists():
        raise ValueError("Rejudge output is immutable")
    if any(output.is_relative_to(p) for p in (bundle, feedback, release)):
        raise ValueError("Rejudge output must be outside immutable source artifacts")
    if max_new is not None and max_new < 1:
        raise ValueError("max-new must be positive")
    if strategy not in {"context_v2", "human_preferences_v1", "user_criteria_v1"}:
        raise ValueError("Unknown rejudge strategy")
    if (strategy == "user_criteria_v1") != (style_profile is not None):
        raise ValueError("User criteria strategy requires an explicit style profile only")
    for name, sha in load_json(feedback / "manifest.json")["files"].items():
        path = (feedback / name).resolve()
        if not path.is_relative_to(feedback) or file_hash(path) != sha:
            raise ValueError("Feedback hash mismatch")
    report = load_json(feedback / "report.json")
    binding = load_json(bundle / "binding.json")
    if report["binding"] != binding or not report["selection_complete"]:
        raise ValueError("Feedback belongs to a different calibration bundle")
    for name, field in ASSETS.items():
        if file_hash(bundle / name) != binding[field]:
            raise ValueError("Original calibration bundle changed")
    manifest = verify_release(release)
    if not manifest.complete or file_hash(release / "manifest.json") != binding["release_manifest_sha256"]:
        raise ValueError("Rejudge needs the original complete release")
    recipe = Recipe.model_validate_json((release / "recipe.json").read_text())
    if digest(recipe.model_dump()) != binding["recipe_sha256"] or not recipe.pilot or not recipe.optimization:
        raise ValueError("Rejudge requires the exact pilot recipe with resumable execution")
    recipe.id += {"context_v2": "-pair-review-v2", "human_preferences_v1": "-pair-review-human-preferences-v1",
                  "user_criteria_v1": "-pair-review-user-criteria-v1"}[strategy]
    teacher.prompt_profile = recipe.optimization.prompt_profile
    pairs = indexed(read_rows(bundle / "blind-pairs.jsonl"))
    mapping = indexed(read_rows(bundle / "private-mapping.jsonl"))
    sources = indexed(read_rows(release / "conversations.jsonl"))
    # Human selections stay in this coordinator; only frozen A/B and sources enter judge_pair.
    human = indexed(read_rows(feedback / "cases.jsonl"))
    if set(pairs) != set(human) or set(pairs) != set(mapping):
        raise ValueError("Incomplete feedback or pair mappings")
    profile, original_pair_count = None, len(pairs)
    if strategy == "user_criteria_v1":
        profile = validate_feedback_profile(load_json(Path(style_profile)), file_hash(feedback / "manifest.json"), human)
        selected = independent_style_cases(profile, pairs, mapping, sources)
        pairs = {key: pairs[key] for key in selected}
    records = {key: DialogueRecord.model_validate(sources[mapping[key]["record_id"]]) for key in pairs}
    examples, example_receipts = {}, {}
    order = list(pairs)
    if strategy == "human_preferences_v1":
        order = evaluation_order(pairs, mapping, sources, recipe.seed)
        for key in order:
            examples[key], example_receipts[key] = preference_examples(
                records[key], pairs, mapping, human, sources, seed=recipe.seed)
    by_plan = {record.plan.id: key for key, record in records.items()}
    if len(by_plan) != len(pairs):
        raise ValueError("Duplicate source scenarios")
    inputs = {key: {"pair_sha256": digest(pair), "record_sha256": digest(records[key].model_dump(mode="json")),
        "release_sha256": binding["release_manifest_sha256"], "teacher": teacher.identity,
        "judge_engine_sha256": file_hash(Path(calibration.__file__)),
        "runner_engine_sha256": file_hash(Path(__file__)), "prompt_profile": teacher.prompt_profile,
        "strategy": strategy,
        **({"preference_engine_sha256": file_hash(Path(__file__).with_name("preference_judging.py")),
            "preference_examples_sha256": digest(examples[key]), "example_receipts": example_receipts[key]}
           if strategy == "human_preferences_v1" else {}),
        **({"user_style_engine_sha256": file_hash(Path(__file__).with_name("user_style.py")),
            "user_style_profile_sha256": digest(profile.model_dump(mode="json"))} if profile else {})}
        for key, pair in pairs.items()}

    def completed():
        keys = {row["id"] for row in store.connection.execute(
            "SELECT id FROM objects WHERE kind='calibration_rejudge_checkpoint'")}
        return {key for key, value in inputs.items() if digest(value) in keys}

    def work(proxy, local_teacher, plan, counter):
        key = by_plan[plan.id]
        for retry in range(recipe.pilot.technical_retries + 1):
            local_teacher.runtime.check()
            try:
                def invoke():
                    if strategy == "human_preferences_v1":
                        verdict, call_id, prompt_sha = judge_with_preferences(
                            proxy, local_teacher, records[key], pairs[key], examples[key])
                    elif profile:
                        verdict, call_id, prompt_sha = judge_user_style(proxy, local_teacher, records[key], pairs[key], profile)
                    else:
                        verdict, call_id, prompt_sha = calibration.judge_pair(proxy, local_teacher, records[key], pairs[key])
                    return {"pair_id": key, "winner": verdict.winner, "reason": verdict.reason,
                            "call_id": call_id, "prompt_sha256": prompt_sha, "inputs": inputs[key]}
                result = proxy.stage("calibration_rejudge_context_v2", inputs[key], invoke)
                proxy.put("calibration_rejudge_checkpoint", digest(inputs[key]), result)
                return {"status": "reviewed", "pair_id": key}
            except (AdapterError, ValidationError) as exc:
                local_teacher.runtime.technical_failure(exc)
                proxy.append_event("calibration_rejudge_technical_failure", {
                    "recipe_id": recipe.id, "pair_id": key, "retry": retry,
                    "error_type": type(exc).__name__, "reason": str(exc)[:2000]})
        raise ValueError("Rejudge technical retries exhausted: " + key)

    done = completed()
    pending = [records[key].plan for key in order if key not in done]
    execution = run_workers(store, teacher, recipe, pending[:max_new] if max_new else pending, None, work,
                            concurrency=concurrency, max_inflight=max_inflight, resume=resume)
    done = completed()
    progress = {"complete": False, "prepared": len(done), "target": len(pairs),
                "recipe_id": recipe.id, "strategy": strategy, "execution_id": execution["id"],
                "paused": execution["paused"], "selection_complete": execution["selection_complete"]}
    progress_path = store.root / (recipe.id + "-progress.json")
    write_json(progress_path, progress)
    if len(done) < len(pairs) or not execution["selection_complete"]:
        return progress
    rows = []
    for key in pairs:
        value = store.get("calibration_rejudge_checkpoint", digest(inputs[key]))
        rows.append({**value, "human_winner": human[key]["human_winner"],
                     "old_teacher_winner": human[key]["teacher_winner"],
                     "agreement": value["winner"] == human[key]["human_winner"],
                     "category": human[key]["category"], "split": human[key]["split"]})
    def summary(values):
        n = sum(row["agreement"] for row in values)
        return {"pairs": len(values), "agreed": n, "agreement": n / len(values),
                "agreement_wilson_95": wilson_interval(n, len(values))}
    result = {"complete": True, "feedback_id": report["id"], "binding": binding,
              "human_labels_in_judge_prompt": strategy == "human_preferences_v1",
              "target_human_label_in_judge_prompt": False, "strategy": strategy, "same_source_judge": True,
              "model": teacher.identity, "prompt_profile": teacher.prompt_profile,
              "old_summary": report["summary"], "new_summary": summary(rows),
              "old_matched_summary": summary([{**r, "agreement": r["old_teacher_winner"] == r["human_winner"]}
                                               for r in rows]),
              "by_category": {c: summary([r for r in rows if r["category"] == c])
                              for c in sorted({r["category"] for r in rows})},
              "by_split": {s: summary([r for r in rows if r["split"] == s])
                           for s in sorted({r["split"] for r in rows})},
              "approved_for_expansion": False, "training_ready": False,
              "scope": "Development comparison on the same human-labelled pairs; not independent model evaluation"}
    if examples:
        result["preference_examples"] = {"min": min(map(len, examples.values())),
            "max": max(map(len, examples.values())), "validation_examples": 0,
            "same_source_or_family_examples": 0, "target_examples": 0}
        result["scope"] = "Development leave-source/family-out in-context comparisons; validation choices never used as examples"
    if profile:
        result["user_style"] = {"profile_id": profile.id,
            "profile_sha256": digest(profile.model_dump(mode="json")),
            "total_original_pairs": original_pair_count, "selected_pairs": len(pairs),
            "excluded_shared_source_or_family": original_pair_count - len(pairs),
            "criterion_source_pair_ids": sorted({c.source_pair_id for c in profile.criteria}),
            "criteria_in_prompt": True, "example_votes_in_prompt": False,
            "metric": "agreement_with_user_custom_style_choices"}
        result["scope"] = ("Small development check excluding sources/families of the clarified cases; "
                           "all choices previously inspected, not a new independent model/persona evaluation")
    result["id"] = digest(result)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".rejudge-", dir=output.parent) as temporary:
        stage = Path(temporary)
        write_json(stage / "report.json", result)
        write_rows(stage / "judgments.jsonl", rows)
        write_rows(stage / "calls.jsonl", [{"id": row["call_id"], **store.get("teacher_call", row["call_id"])}
                                            for row in rows])
        (stage / "judge-engine.py").write_bytes(Path(calibration.__file__).read_bytes())
        (stage / "runner-engine.py").write_bytes(Path(__file__).read_bytes())
        if examples:
            (stage / "preference-engine.py").write_bytes(Path(__file__).with_name("preference_judging.py").read_bytes())
        if profile:
            (stage / "user-style-engine.py").write_bytes(Path(__file__).with_name("user_style.py").read_bytes())
            write_json(stage / "user-style-profile.json", profile)
        write_json(stage / "manifest.json", {"id": result["id"], "kind": "calibration_rejudge_diagnostic",
            "feedback_id": report["id"], "files": {p.name: file_hash(p) for p in sorted(stage.iterdir())}})
        stage.rename(output)
    store.put("calibration_rejudge", result["id"], result)
    write_json(progress_path, {**progress, "complete": True, "output": str(output)})
    return {**result, "output": str(output)}
