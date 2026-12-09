"""Add accepted, recording-backed replies to an immutable workbench dataset."""
from pathlib import Path

from persona_data.loom.contracts import AgentContext, DialogueRecord, Review, ScenarioPlan, Transform
from persona_data.loom.store import file_hash, read_rows
from persona_data.models import canonical, digest

from .catalog import load_json
from .dataset_versions import freeze, load_content, public_version, record_receipt, role_cases
from .datasets import checked_paths, put_dataset
from .live_response import live_errors
from .media_pairs import PairReview, TrainingPairReview, cue_origin, readback_context, reply_window, trailing_speech
from .media_review import MediaReview, bind_snapshot
from .media_subtitles import audio_support, normalized
from .media_transcript import Draft, load_cross_draft
from .question_overlap import lexical_duplicate
from .question_quality import opening_errors
from .recording_coverage import recording_coverage
from .source_manifest import load_snapshots, verified_bytes


def source_turns(manifest, use_readback, *, contexts=None, reply_windows=None, transcripts=None):
    turns = {}
    for snap in load_snapshots(manifest):
        if not snap.media:
            raise ValueError("导入原答需要可复核的媒体来源。")
        text = verified_bytes(manifest, snap.text_file, snap.text_sha256).decode("utf-8")
        bound = bind_snapshot(manifest, snap, text)
        review = MediaReview.model_validate(bound["media_review"])
        primary = second = None
        if use_readback and review.cross_transcript:
            primary = Draft.model_validate_json(snap.media.draft.resolve(manifest.parent).read_bytes())
            second = load_cross_draft(review.cross_transcript.resolve(manifest.parent), primary, snap.media.draft.sha256)
        if transcripts is not None:
            draft = primary or Draft.model_validate_json(snap.media.draft.resolve(manifest.parent).read_bytes())
            transcripts[bound["media_audio_sha256"]] = (review.split, draft)
        for turn in review.exchanges:
            key = (snap.media.review.sha256, turn.reply_time.start, turn.reply_time.end, turn.reply)
            origin = cue_origin(turn, primary, second)
            turns[key] = (turn, review, snap.url, bound["media_audio_sha256"], origin)
            if contexts is not None and origin == "host_readback":
                contexts[key] = readback_context(turn, primary, second)
            if reply_windows is not None and origin == "host_readback":
                reply_windows[key] = reply_window(turn, primary, second)
    return turns


def readback_receipts(evidence, sources):
    """Bind spoken cues to reviewed windows while preserving the original audience-text provenance."""
    by_document = {}
    for item in evidence:
        if item.get("source_type") == "reviewed_clip":
            key = (item["speaker"], item["split"], item["time_locator"], item["quote"])
            by_document.setdefault(item["document_id"], {})[key] = item["id"]
    receipts = {}
    for source in sources:
        wanted = by_document.get(source["document"])
        if not wanted:
            continue
        manifest = Path(source["manifest"])
        if file_hash(manifest) != source["manifest_sha256"]:
            raise ValueError("读弹幕来源清单与登记指纹不同。")
        contexts = {}
        for source_key, (turn, review, url, _, origin) in source_turns(manifest, True, contexts=contexts).items():
            if (origin != "host_readback" or canonical(url) != canonical(source["url"])
                    or (source.get("review_sha256") and source["review_sha256"] != source_key[0])):
                continue
            review_hash, start, end, reply = source_key
            key = (review.speaker, review.split, f"{start:.2f}–{end:.2f}s", reply)
            if key in wanted:
                receipts[wanted[key]] = {"heard": turn.cue, "cue_time": turn.cue_time.model_dump(),
                                         "reply_time": turn.reply_time.model_dump(), "review_sha256": review_hash,
                                         "readback_context": contexts[source_key]}
    return receipts


def dialogue(item, source, info, template, reviewer, author):
    turn, review, url, audio, origin = info
    if turn.audience and turn.audience.decision != "confirmed":
        raise ValueError("该来源已标记为推测来意或非观众来话。")
    if "cue_variant" in item:
        if review.split != "train" or type(item["cue_variant"]) is not int or item["cue_variant"] < 1:
            raise ValueError("额外拟写的来话仅能用于训练分区。")
        origin = "simulated"
    messages = item["messages"]
    if (item["cue_time"] != turn.cue_time.model_dump() or item["cue_kind"] != turn.cue_kind
            or item["recorded_cue"] != turn.cue or item["user_origin"] != origin or item["event"] != review.event
            or item["speaker"] != review.speaker or item["source_url"] != url or item["audio_sha256"] != audio
            or item["split"] != review.split or source["split"] != review.split
            or item["reply_origin"] != "verified_recording"
            or [m["role"] for m in messages] != ["user", "assistant"]):
        raise ValueError("配对记录的音轨、角色、时码、来话出处或分区不符。")
    user = messages[0]["content"]
    if (origin == "simulated" and not item["author_receipt"]) or (origin != "simulated" and user != turn.cue):
        raise ValueError("观众来话与其登记出处不符。")
    version = item.get("assessment_version", 1)
    if version == 2:
        result = TrainingPairReview.model_validate(item["assessment"])
        if not result.answers_all_requests or not result.scene_supported:
            raise ValueError("原答配对的任务完整性或现场依据未通过。")
    elif version == 1:
        result = PairReview.model_validate(item["assessment"])
    else:
        raise ValueError("不支持的原答审核版本。")
    finding = result.finding
    if (not item["review_receipt"] or item["issues"] or not result.works_as_standalone_dialogue
            or not result.relevant_to_recorded_cue or finding.format_only
            or live_errors(messages, [0], [finding], {"source_reply": source})):
        raise ValueError("原话配对缺少可核验的独立审核。")
    rid = "media-" + digest([source["id"], messages])[:24]
    plan = ScenarioPlan(id=rid, split=review.split, category="reaction", family=rid, user_goal=user,
                        opening=user, user_background="", emotional_cues="", development=[], ending=turn.reply,
                        turns=1, context=AgentContext(), evidence_ids=[source["id"]], group_ids=source["group_ids"],
                        behavior_id=template.behavior_id, behavior_sha256=template.behavior_sha256, song_ids=[],
                        input_policy="no_identity_v1", student_system_mode="empty", character_id=template.character_id)
    verdict = Review(reviewer="直播原答配对审核", model=reviewer["model"], prompt_sha256=item["review_receipt"],
                     same_source_judge=True, unsupported_claims=[], reasons=[finding.explanation],
                     factual_support=True, reaction_fit=True, body_style=True, continuity=True,
                     customization=True, chinese_naturalness=True, responsive=True)
    lineage = [Transform(operation="original", parent_ids=[source["id"]], actor=review.speaker)]
    if origin == "simulated":
        lineage.append(Transform(operation="simulation", parent_ids=[source["id"]], actor=author["model"],
                                 prompt_hash=item["author_receipt"]))
    row = DialogueRecord(id=rid, plan=plan, messages=messages, supervised_assistant_indices=[0], reviews=[verdict],
                         annotations=[{"assistant_index": 0, "public_claims": [], "lyric_song_id": None, "lyric_text": None,
                                       "traits": [], "distinctive_trait": None, "simulated_reaction": False}],
                         lineage=lineage, generation_call_ids=[item["author_receipt"] or item["review_receipt"]])
    return row, {**finding.model_dump(), "evidence_id": source["id"]}


def extends_readback(old, old_reply, item, *, readings=()):
    """Whether the new recording continues the same independently reviewed spoken exchange."""
    if (item.get("split") != "train" or old.get("user_origin") != "host_readback"
            or item.get("user_origin") != "host_readback" or old.get("reply_origin") != "verified_recording"
            or item.get("reply_origin") != "verified_recording" or not old.get("review_receipt")
            or not item.get("review_receipt")):
        return False
    if any(not old.get(k) or old[k] != item.get(k) for k in ("audio_sha256", "source_url", "cue_time")):
        return False
    prior, current = old.get("reply_time", {}), item["reply_time"]
    if prior.get("start") != current["start"] or prior.get("end", float("inf")) > current["end"]:
        return False
    short, long = normalized(old_reply), normalized(item["messages"][1]["content"])
    if not short or len(long) <= len(short) or not long.startswith(short):
        return False
    if prior["end"] < current["end"]:
        return True
    suffix = long[len(short):]
    tails = trailing_speech(old_reply, readings)
    allowance = max(1, len(suffix) // 8)
    return (old["review_receipt"] != item["review_receipt"] and bool(tails)
            and all(audio_support(suffix, tail[:len(suffix) + allowance]) >= .85 for tail in tails))


def recorded_training_ids(records, research, receipts):
    """Select only one-turn training answers attributed to an admitted, matching recording."""
    from_recording = {"verified_source_pair", "source_reply_simulated_cue"}
    audio = {d["id"] for d in research["documents"] if d.get("media_audio_sha256") and d.get("source_split") == "train"}
    quotes = {e["id"]: e["quote"] for e in research["evidence"] if e["document_id"] in audio
              and e.get("source_type") == "reviewed_clip" and e["split"] == "train" and e["status"] == "eligible"}
    selected = []
    for row in records:
        key = row["sample_id"]
        if row["split"] != "train" or receipts[key].get("classification", {}).get("origin") not in from_recording:
            continue
        messages = row["messages"]
        if ([m["role"] for m in messages] != ["user", "assistant"]
                or not any(ref in quotes and quotes[ref] == messages[1]["content"] for ref in row["evidence_ids"])):
            raise ValueError(f"训练录音目标与已审核原答不符 {key}")
        selected.append(key)
    return selected


def recorded_followup_targets(parent, receipt, binding, messages, research):
    """Validate a recorded context and supervise only the separately authored follow-up."""
    key = parent["id"]
    original = parent["messages"]
    if (binding["id"] != key or binding["digest"] != receipt["digest"] or digest(parent) != receipt["digest"]
            or receipt.get("classification", {}).get("origin") != "verified_source_pair"
            or parent["plan"]["split"] != "train" or parent["supervised_assistant_indices"] != [0]
            or [m["role"] for m in original] != ["user", "assistant"]):
        raise ValueError("追问上文需要一条已审核的训练区原始互动。")
    if (len(messages) != 4 or [m["role"] for m in messages] != ["user", "assistant"] * 2
            or messages[:2] != original or any(not m["content"].strip() for m in messages[2:])
            or messages[-1]["content"] == original[-1]["content"]):
        raise ValueError("追问样本需要保留录音原始来回，并给出独立的新追问和回答。")
    eid = binding["evidence_id"]
    if eid not in parent["plan"]["evidence_ids"]:
        raise ValueError("追问上文引用与原始互动不符。")
    recorded_training_ids([{"sample_id": key, "split": "train", "evidence_ids": [eid],
                            "messages": original}], research, {key: receipt})
    return [1]


def inspect_recordings(work, role, version, *, balance=False):
    """Preview recording coverage or freeze a balanced child without editing the parent."""
    parent = work.catalog.dataset(role, version)
    with checked_paths(parent) as paths:
        rows, research, ledger = load_content(paths)
        groups = load_json(paths["splits"])
        cases = {key: read_rows(paths[key]) for key in ("development", "heldout")}
    report = recording_coverage(rows, research, ledger)
    if not balance or not report["redundant_simulated_pairs"]:
        return {"dataset": public_version(parent), "coverage": report, "removed": 0}
    removed = {rid for group in report["balance_decisions"] for rid in group["removed"]}
    kept = [r for r in rows if r.id not in removed]
    # A later observed cue can confirm the exact words of a reconstructed question.
    ledger["balanced_simulated_ids"] = sorted(set(ledger.get("balanced_simulated_ids", [])) | removed)
    ledger["samples"] = {rid: entry for rid, entry in ledger["samples"].items() if rid not in removed}
    approval = digest(["recording-balance/1", version, sorted(removed)])
    changes = {"recording_balance": report["balance_decisions"]}
    child = freeze(work.catalog, role, version, approval, kept, research, groups,
                   cases, ledger, parent["character_ids"], changes)
    with work.store.db() as db:
        put_dataset(db, child)
    return {"dataset": public_version(work.catalog.dataset(role, child["id"])), "removed": len(removed),
            "coverage": recording_coverage(kept, research, ledger)}


def import_pairs(work, role, version, manifest, pairs):
    manifest, pairs = Path(manifest), Path(pairs)
    packet = load_json(pairs)
    if (packet.get("format") != "reviewed-media-pairs/1" or packet["manifest_sha256"] != file_hash(manifest)
            or pairs.name != "reviewed-pairs-" + digest(packet)[:24] + ".json"):
        raise ValueError("配对文件的指纹或来源清单不符。")
    reply_windows = {}
    turns = source_turns(manifest, packet.get("use_readback", False), reply_windows=reply_windows)
    parent = work.catalog.dataset(role, version)
    with checked_paths(parent) as paths:
        rows, research, ledger = load_content(paths)
        groups = load_json(paths["splits"])
        partitions = {key: read_rows(paths[key]) for key in ("development", "heldout")}
    plans_by_role = {row.plan.character_id: row.plan for row in rows}
    plans_by_source = {eid: row.plan for row in rows for eid in row.plan.evidence_ids}
    docs = {d["id"]: d for d in research["documents"]}
    evidence = {}
    for e in research["evidence"]:
        if e.get("source_type") == "reviewed_clip" and e.get("status") == "eligible":
            doc = docs[e["document_id"]]
            evidence[(doc["media_files"]["review"]["sha256"], e["time_locator"], e["quote"])] = e
    protected = [q for c in [*role_cases(work.catalog, role), *ledger.get("protected_cases", []),
                             *partitions["development"], *partitions["heldout"]]
                 for q in c["users"]]
    protected += [m.content for row in rows for m in row.messages if m.role == "user"]
    protected += ledger.get("removed_openings", [])
    actor = work.catalog.role(role)
    aliases = [actor["name"], *actor.get("aliases", []), *packet.get("aliases", [])]
    accepted = duplicates = 0
    replacements = {}
    confirmed = {}
    variants = packet.get("cue_variants", 0)
    balanced = set(ledger.get("balanced_simulated_ids", []))
    if type(variants) is not int or variants < 0:
        raise ValueError("额外拟写的来话数须为非负整数。")
    for item in packet["rows"]:
        if "cue_variant" in item and (type(item["cue_variant"]) is not int or not 1 <= item["cue_variant"] <= variants):
            raise ValueError("拟写来话编号与原始配对回执不符。")
        if not item["accepted"]:
            continue
        stamp = item["reply_time"]
        start, end = stamp["start"], stamp["end"]
        reply = item["messages"][1]["content"]
        key = (item["review_sha256"], start, end, reply)
        info = turns.get(key)
        source = evidence.get((key[0], f"{start:.2f}–{end:.2f}s", reply))
        if not info or not source:
            raise ValueError("所选数据集须先采集本清单的已核验原话，才能关联来源证据。")
        template = plans_by_source.get(source["id"]) or plans_by_role.get((source.get("canon") or {}).get("character_id"))
        if template is None:
            if len(plans_by_role) != 1:
                raise ValueError("数据集中有多个角色标识，无法确定原答所属角色。")
            template = next(iter(plans_by_role.values()))
        row, finding = dialogue(item, source, info, template, packet["reviewer"], packet["author"])
        if item["user_origin"] == "simulated" and row.id in balanced:
            duplicates += 1
            continue
        if source["speaker"].casefold() not in {n.casefold() for n in [actor["name"], *actor.get("aliases", [])]}:
            raise ValueError("原答说话人与数据集角色不符。")
        if opening_errors(row.plan.opening, aliases, []):
            raise ValueError("来话不符合当前角色的去身份化输入要求。")
        matches = [r for r in rows if r.plan.split == "train" and len(r.messages) == 2
                   and r.messages[0].content == row.plan.opening]
        previous = None
        confirmed_cue = False
        if len(matches) == 1 and protected.count(row.plan.opening) == 1:
            old = matches[0]
            old_pair = ledger["samples"][old.id].get("media_pair", {})
            confirmed_cue = (old_pair.get("user_origin") == "simulated"
                             and item["user_origin"] in {"host_readback", "screen_chat"}
                             and old_pair.get("audio_sha256") == item["audio_sha256"]
                             and old_pair.get("reply_time") == item["reply_time"]
                             and old.messages == row.messages)
            if (old.plan.character_id == row.plan.character_id and
                    (confirmed_cue or extends_readback(old_pair, old.messages[1].content, item,
                                                       readings=reply_windows.get(key, ())))):
                previous = old
        if any(lexical_duplicate(row.plan.opening, q) for q in protected if previous is None or q != row.plan.opening):
            duplicates += 1
            continue
        source_meta = {k: item[k] for k in ("cue_time", "reply_time", "user_origin", "reply_origin", "source_url",
                                            "audio_sha256", "review_sha256", "author_receipt", "review_receipt")}
        if item.get("cue_variant"):
            source_meta["cue_variant"] = item["cue_variant"]
        origin = "source_reply_simulated_cue" if item["user_origin"] == "simulated" else "verified_source_pair"
        ledger["samples"][row.id] = record_receipt(row, "ai", media_pair=source_meta, live_findings=[finding],
            classification={"type": "situated_reaction", "group": "reaction", "origin": origin})
        if previous is None:
            protected.append(row.plan.opening)
            rows.append(row)
        else:
            rows[rows.index(previous)] = row
            if previous.id != row.id:
                del ledger["samples"][previous.id]
            if confirmed_cue:
                confirmed[previous.id] = row.id
            else:
                replacements[previous.id] = row.id
        accepted += 1
    if not accepted:
        return {"dataset": public_version(parent), "added": 0, "duplicates": duplicates}
    approval = digest(["reviewed-media-import/1", version, file_hash(pairs), [r.id for r in rows]])
    changes = {"media_pairs": accepted, "duplicates": duplicates, "manifest_sha256": packet["manifest_sha256"],
               "pair_receipt_sha256": file_hash(pairs)}
    if replacements:
        changes["extended_readbacks"] = replacements
    if confirmed:
        changes["confirmed_cues"] = confirmed
    child = freeze(work.catalog, role, version, approval, rows, research, groups,
                   partitions, ledger, parent["character_ids"], changes)
    with work.store.db() as db:
        put_dataset(db, child)
    replaced = len(confirmed) + len(replacements)
    return {"dataset": public_version(work.catalog.dataset(role, child["id"])), "added": accepted - replaced,
            "duplicates": duplicates, **({"replaced": replaced} if replaced else {})}
