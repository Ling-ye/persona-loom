from copy import deepcopy
import hashlib
import json

import pytest

from persona_data.experience import ExperiencePolicy, reclassify_public_statement, verify_cards, turn_errors
from persona_data.curriculum import CurriculumTurn, load_sources, make_plan
from persona_data.recipe import Recipe
from persona_data.persona_policy import persona_errors, review_errors


def fixture():
    quote = "歌も絵もつくります。"
    snapshot = {"allowed_training_evidence_ids": ["ev"],
                "sources": {"site": {"enabled": True, "usages": ["facts"]}},
                "versions": {"v": {"document": {"text": quote},
                                     "text_sha256": hashlib.sha256(quote.encode()).hexdigest()}},
                "evidence": {"ev": {"character": "demo", "kind": "facts", "attribution": "first_person",
                    "source_ids": ["site"], "version_id": "v", "quote": quote, "offset": 0,
                    "end": len(quote), "url": "https://example.org/record", "auto_captions": False}}}
    card = {"experience_id": "exp", "character_id": "demo", "category": "creation",
            "statement_zh": "公开谈过歌唱与绘画。", "evidence_ids": ["ev"],
            "allowed_claims": ["公开谈过歌唱与绘画。"], "forbidden_details": ["私人记忆"]}
    return card, snapshot


def test_binding_and_ownership():
    card, snapshot = fixture()
    result = verify_cards([card], snapshot, "demo")[0]
    assert result["source_witnesses"][0]["quote"] == snapshot["evidence"]["ev"]["quote"]
    assert result["semantic_entailment"] == "requires separate review"
    bad = deepcopy(card); bad["character_id"] = "other"
    with pytest.raises(ValueError, match="Foreign"):
        verify_cards([bad], snapshot, "demo")


@pytest.mark.parametrize("mutation", ["disabled", "quote", "version", "caption", "heldout", "speaker"])
def test_refuse_unbound_or_ineligible_evidence(mutation):
    card, snapshot = fixture()
    if mutation == "disabled": snapshot["sources"]["site"]["enabled"] = False
    if mutation == "quote": snapshot["evidence"]["ev"]["end"] -= 1
    if mutation == "version": snapshot["versions"]["v"]["document"]["text"] += "changed"
    if mutation == "caption": snapshot["evidence"]["ev"]["auto_captions"] = True
    if mutation == "heldout": snapshot["allowed_training_evidence_ids"] = []
    if mutation == "speaker": snapshot["evidence"]["ev"]["attribution"] = "unknown"
    with pytest.raises(ValueError): verify_cards([card], snapshot, "demo")


def test_turn_claims_cannot_cite_other_card():
    card, snapshot = fixture(); cards = {"exp": verify_cards([card], snapshot, "demo")[0]}
    turn = CurriculumTurn(user="画画吗？", body="以前画过。", lyric_id="line", evidence_ids=["exp"],
                          style_ids=[], experience_ids=["exp"], claim_evidence_ids=["ev"])
    assert not turn_errors(turn, {}, cards)
    turn.claim_evidence_ids = ["foreign"]
    assert "claim_evidence_annotation_mismatch" in turn_errors(turn, {}, cards)


def test_contextual_persona_without_decorative_nickname():
    recipe = Recipe(persona={"enabled": True, "self_reference": "小情绪",
                            "self_reference_mode": "contextual", "min_extra_markers_per_reply": 0})
    annotations = [{"assistant_turn": 0, "self_reference_text": "", "markers": []}]
    assert not persona_errors([{"role": "assistant", "content": "你想先画什么呀？"}],
                              annotations, [], recipe.persona, [])
    review = {"persona_compliance": [{"assistant_turn": 0, "self_reference": False,
               "marker_supported": True, "context_appropriate": True}]}
    assert not review_errors(review, 1, True, self_reference_mode="contextual")
    assert review_errors(review, 1, True)  # old recipes retain their requirement


def test_contextual_annotation_still_needs_actual_text():
    recipe = Recipe(persona={"enabled": True, "self_reference": "小情绪", "self_reference_mode": "contextual"})
    errors = persona_errors([{"role": "assistant", "content": "好呀。"}],
        [{"assistant_turn": 0, "self_reference_text": "小情绪", "markers": []}], [], recipe.persona, [])
    assert "invalid_self_reference_annotation" in errors


def test_curriculum_snapshot_quota_and_single_turn_experiences(tmp_path):
    card, snapshot = fixture()
    (tmp_path / 'experiences.jsonl').write_text(json.dumps(card) + '\n')
    (tmp_path / 'snapshot.json').write_text(json.dumps(snapshot))
    (tmp_path / 'cards.jsonl').write_text('')
    (tmp_path / 'bank.json').write_text(json.dumps({'character': 'demo', 'lines': [
        {'id': str(i), 'text': f'Original fixture line {i}'} for i in range(4)]}))
    recipe = {
        'character': {'id': 'demo'}, 'seed': 42,
        'sources': {'experience_cards': str(tmp_path / 'experiences.jsonl'),
                    'experience_snapshot': str(tmp_path / 'snapshot.json'),
                    'evidence_cards': str(tmp_path / 'cards.jsonl'),
                    'lyric_bank': str(tmp_path / 'bank.json')},
        'quality': {'ah_opening_max_rate': 0},
        'experience': ExperiencePolicy(enabled=True, daily_recall_ratio=2/3, min_turns=1).model_dump(),
        'splits': {'train': [{'topic': 'daily', 'conversations': 6, 'turns': 1,
                             'scenario_family': 'drawing', 'scenario_brief': 'Original scene',
                             'evidence_ids': ['exp']}], 'validation': []},
    }
    sources = load_sources(recipe)
    plan = make_plan(recipe, sources)
    assert plan == make_plan(recipe, sources)
    assert sum(s['require_experience'] for s in plan['slots']) == 4
    assert all(s['turns'] == 1 for s in plan['slots'])
    assert all(not s['evidence_ids'] for s in plan['slots'] if not s['allow_experience'])
    snapshot['sources']['site']['enabled'] = False
    (tmp_path / 'snapshot.json').write_text(json.dumps(snapshot))
    with pytest.raises(ValueError, match='enabled source'):
        load_sources(recipe)


def test_unrequested_experience_cannot_be_annotated_as_a_valid_claim():
    card, snapshot = fixture()
    cards = {'exp': verify_cards([card], snapshot, 'demo')[0]}
    turn = CurriculumTurn(user='Original question', body='Original reply', lyric_id='line',
                          evidence_ids=['exp'], style_ids=[], experience_ids=['exp'], claim_evidence_ids=['ev'])
    assert 'experience_not_allowed_in_slot' in turn_errors(turn, {'allow_experience': False}, cards)


def test_reclassified_fact_keeps_original_kind_and_train_span():
    card, snapshot = fixture()
    parent = snapshot['evidence']['ev']
    parent.update(id='ev', kind='style')
    fact = reclassify_public_statement(parent, card['statement_zh'], 'test curator')
    assert parent['kind'] == 'style'
    snapshot['evidence'][fact['id']] = fact
    snapshot['allowed_training_evidence_ids'].append(fact['id'])
    card['evidence_ids'] = [fact['id']]
    witness = verify_cards([card], snapshot, 'demo')[0]['source_witnesses'][0]
    assert witness['derived_from_evidence_id'] == 'ev'
    snapshot['allowed_training_evidence_ids'].remove('ev')
    with pytest.raises(ValueError, match='original training excerpt'):
        verify_cards([card], snapshot, 'demo')
    with pytest.raises(ValueError, match='reviewed first-person'):
        reclassify_public_statement(parent, card['statement_zh'], '')
