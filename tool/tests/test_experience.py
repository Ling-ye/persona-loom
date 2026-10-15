from copy import deepcopy
import hashlib
import json

import pytest

from persona_data.experience import (ExperienceClaim, ExperiencePolicy, annotation_errors,
                                     attach_experience_slots, reclassify_public_statement,
                                     verify_cards, turn_errors)
from persona_data.curriculum import (CurriculumBatch, CurriculumCandidate, CurriculumReviews,
                                    CurriculumTurn, load_sources, make_plan, process_batch,
                                    validate_candidate)
from persona_data.role_review import ExpressionReviews, FactReviews
from persona_data.recipe import Recipe
from persona_data.models import AdapterError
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


def test_each_reply_requires_enabled_policy_and_defaults_to_legacy():
    assert not ExperiencePolicy(enabled=True).require_each_reply
    with pytest.raises(ValueError, match='requires enabled'):
        ExperiencePolicy(require_each_reply=True)


def test_each_reply_legacy_slots_include_identity_and_protective_turns():
    slots = [dict(slot_id=str(i), split='train', topic=topic, turns=1)
             for i, topic in enumerate(('daily', 'facts', 'identity', 'uncertainty'))]
    cards = [dict(experience_id='exp', split='train', category='creation')]
    policy = ExperiencePolicy(enabled=True, require_each_reply=True, min_turns=1, daily_recall_ratio=0)
    attach_experience_slots(slots, cards, policy, 42)
    assert all(s['require_each_reply'] and s['experience_ids'] == ['exp'] for s in slots)
    assert all(s['experience_mode'] != 'none' for s in slots)
    with pytest.raises(AdapterError, match='No public experiences'):
        attach_experience_slots([dict(slot_id='unknown', split='validation', topic='identity', turns=1)],
                                cards, policy, 42)
    slot = dict(experience_mode='knowledge', require_each_reply=True, experience_ids=['exp'], turns=3)
    annotations = [dict(assistant_turn=0, experience_ids=['exp'], claim_evidence_ids=['ev'])]
    assert 'missing_required_experience_turn' in annotation_errors(
        annotations, slot, {'exp': {'evidence_ids': ['ev']}}, ['ev'])


def _required_curriculum(tmp_path):
    card, snapshot = fixture()
    for filename, text in [('cards.jsonl', ''), ('experiences.jsonl', json.dumps(card)+'\n'),
                           ('snapshot.json', json.dumps(snapshot)), ('bank.json', json.dumps({
                               'character': 'demo', 'lines': [
                                   {'id': str(i), 'text': f'Original fixture line {i}'} for i in range(4)]}))]:
        (tmp_path/filename).write_text(text)
    return dict(character={'id': 'demo'}, seed=42,
        sources={name: str(tmp_path/file) for name, file in dict(evidence_cards='cards.jsonl',
            experience_cards='experiences.jsonl', experience_snapshot='snapshot.json', lyric_bank='bank.json').items()},
        experience=ExperiencePolicy(enabled=True, require_each_reply=True, min_turns=1,
                                    daily_recall_ratio=0).model_dump(),
        quality=dict(ah_opening_max_rate=0, min_body_chars=5, max_body_chars=240),
        splits={'train': [dict(topic=t, conversations=1, turns=3 if t == 'daily' else 1,
            scenario_family=t, scenario_brief='Original scene', evidence_ids=['exp'])
            for t in ('daily', 'facts', 'identity', 'uncertainty')], 'validation': []})


def test_required_curriculum_has_no_exempt_topics_or_missing_cards(tmp_path):
    recipe = _required_curriculum(tmp_path)
    sources = load_sources(recipe)
    slots = make_plan(recipe, sources)['slots']
    assert [s['turns'] for s in slots] == [3, 1, 1, 1]
    assert all(s['require_each_reply'] and s['require_experience'] and s['allow_experience'] for s in slots)
    recipe['splits']['train'][0]['experience_recall'] = False
    with pytest.raises(ValueError, match='conflicts'):
        make_plan(recipe, sources)
    del recipe['splits']['train'][0]['experience_recall']
    recipe['splits']['train'][-1]['evidence_ids'] = []
    with pytest.raises(ValueError, match='Every-reply experience'):
        make_plan(recipe, sources)


def test_each_reply_rejects_partial_dialogue_and_claim_source_mismatch(tmp_path):
    recipe = _required_curriculum(tmp_path)
    sources = load_sources(recipe)
    slot = make_plan(recipe, sources)['slots'][0]
    turns = [CurriculumTurn(user=f'Original question {i}', body=f'回应{i}。之前我谈过歌唱与绘画。',
        lyric_id=lid, evidence_ids=['exp'], style_ids=[], experience_ids=['exp'], claim_evidence_ids=['ev'],
        experience_claims=[ExperienceClaim(claim_text='之前我谈过歌唱与绘画。', experience_id='exp',
                                          claim_evidence_ids=['ev'])]) for i, lid in enumerate(slot['lyric_ids'])]
    candidate = CurriculumCandidate(slot_id=slot['slot_id'], scenario_summary='Original scene', turns=turns)
    assert not validate_candidate(candidate, slot, recipe, sources)
    candidate.turns[1].evidence_ids = candidate.turns[1].experience_ids = candidate.turns[1].claim_evidence_ids = []
    candidate.turns[1].experience_claims = []
    errors = validate_candidate(candidate, slot, recipe, sources)
    assert 'missing_required_experience_turn' in errors and 'missing_experience_claim_span' in errors
    turn = turns[0]
    turn.experience_claims[0].claim_text = '不存在正文中的句子'
    assert 'experience_claim_span_mismatch' in turn_errors(turn, slot, sources['cards'])
    turn.experience_claims[0].claim_text = '之前我谈过歌唱与绘画。'
    turn.experience_claims[0].claim_evidence_ids = ['foreign']
    assert 'experience_claim_source_mismatch' in turn_errors(turn, slot, sources['cards'])
    sources['cards']['exp']['source_witnesses'] = []
    assert 'unbound_experience_source' in turn_errors(turn, slot, sources['cards'])


@pytest.mark.parametrize('semantic_present', [False, True])
def test_decorative_annotation_or_wrong_judged_claim_does_not_pass_generation(tmp_path, semantic_present):
    recipe = _required_curriculum(tmp_path)
    recipe['character']['system_prompt'] = '你在扮演原创人物。'
    recipe['generation'] = {'review_min_score': 4}
    sources = load_sources(recipe)
    slot = make_plan(recipe, sources)['slots'][1]
    # A source-bound ID and exact body span cannot turn a mere song reference
    # into a source-supported personal experience.
    body = '小情绪喜欢这首歌。'
    candidate = CurriculumCandidate(slot_id=slot['slot_id'], scenario_summary='An original scene',
        turns=[CurriculumTurn(user='今天要听什么？', body=body, lyric_id=slot['lyric_ids'][0],
            evidence_ids=['exp'], style_ids=[], experience_ids=['exp'], claim_evidence_ids=['ev'],
            experience_claims=[ExperienceClaim(claim_text=body, experience_id='exp', claim_evidence_ids=['ev'])])])
    assert not validate_candidate(candidate, slot, recipe, sources)

    class Judge:
        def generate(self, prompt, schema):
            if schema is CurriculumBatch:
                return schema(samples=[candidate])
            if schema is CurriculumReviews:
                return schema(reviews=[dict(slot_id=slot['slot_id'], accepted=True, grounding=5,
                    naturalness=5, persona_fit=5, continuity=5, lyric_fit=5, unsupported_claims=[], reason='Review')])
            if schema is FactReviews:
                return schema(reviews=[dict(slot_id=slot['slot_id'], accepted=True, accuracy=5, reason='Review',
                    turns=[dict(assistant_turn=0, correct=True, unsupported_claims=[], reason='Review',
                        public_experience_present=semantic_present,
                        supported_experience_claims=['An unannotated body span'] if semantic_present else [])])])
            assert schema is ExpressionReviews
            return schema(reviews=[dict(slot_id=slot['slot_id'], accepted=True, naturalness=5, style=5,
                continuity=5, issues=[], reason='Review', turns=[dict(assistant_turn=0, in_character=True,
                naturalness=5, style=5, continuity=5, reason='Review')])])

    item = process_batch(Judge(), [slot], recipe, sources, {}, [])['items'][slot['slot_id']]
    assert item['errors'] and not item['review']['role_review']['accepted']
    assert 'facts_experience_claim_span_mismatch' in item['errors']
