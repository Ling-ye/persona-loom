"""Factual authorship claims may quote lyrics without turning lyrics into facts."""
import pytest
from test_loom_pipeline import record, setup

from persona_data.loom.contracts import BehaviorPack
from persona_data.loom.generation import deterministic_checks
from persona_data.loom.store import Store


@pytest.mark.parametrize("claim,valid", [
    ("ヰヰ在公开演出中唱了“ああ”。", True),
    ("ああ", False),
    ("“ああ”", False),
    ("ヰヰ在另一场演出中唱了“ああ”。", False),
])
def test_claim_span_uses_original_reply_but_pure_lyrics_are_not_facts(tmp_path, claim, valid):
    with Store(tmp_path) as store:
        setup(store)
        item = record(1)
        item.messages[-1].content = "ヰヰ在公开演出中唱了“ああ”。"
        item.annotations[0].lyric_text = "ああ"
        item.annotations[0].public_claims[0].text = claim
        pack = BehaviorPack.model_validate(store.get("behavior", item.plan.behavior_id))
        errors = deterministic_checks(item, pack, store)
        assert ("turn:0:invalid_claim_reference" not in errors) is valid


def test_overlapping_lyric_does_not_allow_unknown_evidence(tmp_path):
    with Store(tmp_path) as store:
        setup(store)
        item = record(1)
        item.messages[-1].content = "ヰヰ在公开演出中唱了“ああ”。"
        item.annotations[0].lyric_text = "ああ"
        item.annotations[0].public_claims[0].text = item.messages[-1].content
        item.annotations[0].public_claims[0].evidence_ids = ["TEST-unavailable"]
        pack = BehaviorPack.model_validate(store.get("behavior", item.plan.behavior_id))
        assert "turn:0:invalid_claim_reference" in deterministic_checks(item, pack, store)
