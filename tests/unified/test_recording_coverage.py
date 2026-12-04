from types import SimpleNamespace

from persona_loom.recording_coverage import recording_coverage


def test_balance_counts_supervised_turns_and_prefers_observed_cues():
    documents = [{"id": split, "media_audio_sha256": "audio-" + split, "source_split": split}
                 for split in ("train", "validation")]
    clips = [dict(id=key, split=split, source_type="reviewed_clip", status="eligible",
                  time_locator=time, document_id=split, quote="好啊") for key, split, time in
             [("a", "train", "1–2s"), ("b", "train", "4–5s"), ("c", "validation", "1–2s")]]
    rows = []
    receipts = {}

    def add(key, ids, origin, replies=("好啊",), supervised=(0,), split="train"):
        messages = [SimpleNamespace(role=role, content=text) for reply in replies
                    for role, text in (("user", key), ("assistant", reply))]
        plan = SimpleNamespace(character_id="host", split=split, evidence_ids=ids)
        rows.append(SimpleNamespace(id=key, plan=plan, supervised_assistant_indices=supervised, messages=messages))
        receipts[key] = {"classification": {"origin": origin}}

    observed, simulated = "verified_source_pair", "source_reply_simulated_cue"
    add("real", ["a"], observed)
    add("another-real", ["a"], observed)
    add("synth", ["a"], simulated)
    add("b2", ["b"], simulated)
    add("b1", ["b"], simulated)
    add("ambiguous", ["a", "b"], simulated)
    add("follow-up", ["a"], "transfer", ("好啊", "稍等一下"), (1,))
    add("validation", ["c"], simulated, split="validation")
    research = {"documents": documents, "evidence": clips}
    report = recording_coverage(rows, research, {"samples": receipts})
    train = report["splits"]["train"]
    assert (train["supervised_turns"], train["verbatim_turns"], train["ambiguous_turns"]) == (7, 6, 1)
    assert (train["distinct_recorded_replies"], train["audio_tracks"], train["unused_recorded_replies"]) == (2, 1, 0)
    assert [(d["kept"], d["removed"]) for d in report["balance_decisions"]] == [
        (["another-real", "real"], ["synth"]), (["b1"], ["b2"])]
    assert report["splits"]["validation"]["distinct_recorded_replies"] == 1
    assert recording_coverage(list(reversed(rows)), research, {"samples": receipts}) == report
