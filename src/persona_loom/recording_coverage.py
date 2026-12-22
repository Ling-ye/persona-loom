"""Measure recorded supervision and identify redundant authored cues in a frozen dataset."""

from collections import Counter, defaultdict
from typing import NamedTuple


class Recording(NamedTuple):
    character: str
    audio: str
    time: str
    reply: str


def recording_coverage(rows, research, ledger):
    """Count only supervised assistant turns. Limit balancing to known one-turn media pairs."""
    documents = {d["id"]: d for d in research.get("documents", []) if d.get("media_audio_sha256")}
    clips = {e["id"]: e for e in research.get("evidence", [])
             if e.get("source_type") == "reviewed_clip" and e.get("status") == "eligible"
             and e.get("time_locator") and e["document_id"] in documents}
    recordings = {e["id"]: e for e in research.get("evidence", [])
                  if e.get("source_type") == "recording" and e.get("status") == "eligible"}
    splits = {}
    groups = defaultdict(dict)
    for split in ("train", "validation"):
        counts = Counter(conversations=0, supervised_turns=0, verbatim_turns=0, ambiguous_turns=0)
        sources = set()
        conversations = set()
        origins = Counter()
        cues = Counter()
        available = {(documents[c["document_id"]]["media_audio_sha256"], c["time_locator"], c["quote"])
                     for c in clips.values() if c["split"] == split}
        for row in rows:
            if row.plan.split != split:
                continue
            receipt = ledger["samples"][row.id]
            sealed = receipt.get("kind") == "sealed_recording"
            conversations.add((row.conversation_id or row.id) if sealed else row.id)
            origin = "sealed_recording" if sealed else receipt.get("classification", {}).get("origin", "unclassified")
            origins[origin] += 1
            replies = [m.content for m in row.messages if m.role == "assistant"]
            for i in row.supervised_assistant_indices:
                counts["supervised_turns"] += 1
                matches = set()
                if sealed:
                    clip = recordings[row.plan.evidence_ids[i]]
                    if clip["split"] != split or clip["quote"] != replies[i]:
                        raise ValueError(f"封存实录与训练目标不符 {row.id}")
                    available.add((clip["source_sha256"], clip["time_locator"], clip["quote"]))
                    matches.add(Recording(row.plan.character_id, clip["source_sha256"],
                                          clip["time_locator"], clip["quote"]))
                for eid in row.plan.evidence_ids:
                    clip = clips.get(eid)
                    if not clip or clip["quote"] != replies[i]:
                        continue
                    doc = documents[clip["document_id"]]
                    if clip["split"] != split or doc.get("source_split") not in (None, split):
                        raise ValueError(f"录音原答与训练样本分区不一致：{row.id}")
                    matches.add(Recording(row.plan.character_id, doc["media_audio_sha256"],
                                          clip["time_locator"], clip["quote"]))
                if not matches:
                    continue
                counts["verbatim_turns"] += 1
                if len(matches) != 1:
                    counts["ambiguous_turns"] += 1
                    continue
                recording, = matches
                sources.add((recording.audio, recording.time, recording.reply))
                if origin in {"verified_source_pair", "source_reply_simulated_cue"}:
                    fallback = "simulated" if origin == "source_reply_simulated_cue" else "observed_unspecified"
                    cues[receipt.get("media_pair", {}).get("user_origin", fallback)] += 1
                if (split == "train" and len(row.messages) == 2 and i == 0
                        and origin in {"verified_source_pair", "source_reply_simulated_cue"}):
                    groups[recording][row.id] = origin
        counts["conversations"] = len(conversations)
        splits[split] = {**counts, "available_recorded_replies": len(available),
                         "distinct_recorded_replies": len(sources), "unused_recorded_replies": len(available - sources),
                         "audio_tracks": len({audio for audio, _, _ in sources}), "origins": dict(origins),
                         "recorded_pair_cue_origins": dict(cues)}
    decisions = []
    for recording, members in sorted(groups.items()):
        observed = {rid for rid, origin in members.items() if origin == "verified_source_pair"}
        keep = observed or {min(members)}
        removed = sorted(members.keys() - keep)
        if removed:
            decisions.append({**recording._asdict(), "kept": sorted(keep), "removed": removed})
    return {"splits": splits, "redundant_simulated_pairs": sum(len(d["removed"]) for d in decisions),
            "balance_decisions": decisions}
