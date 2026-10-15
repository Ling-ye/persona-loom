"""Behavioral contracts for the optional immersive curriculum extension."""
import json
import sqlite3
from collections import Counter

import pytest
import yaml

from test_curriculum import FakeTeacher, recipe_path
from test_experience import fixture as experience_fixture
from persona_data.curriculum import (CurriculumBatch, load_recipe, load_sources,
                                     CurriculumReviews, make_plan, run_curriculum)
from persona_data.curriculum_policy import LyricFocusPolicy, apply_policies
from persona_data.experience import verify_cards
from persona_data.role_review import ExpressionReviews, FactReviews, paired_reviews, review_prompts


def policy_recipe(path):
    recipe = yaml.safe_load(path.read_text())
    recipe['persona'] = dict(enabled=True, self_reference='小情绪', self_reference_mode='contextual',
                            identity_mode='immersive', min_extra_markers_per_reply=0)
    recipe['system_prompt'] = dict(mode='mixed_minimal', empty_ratio=.75, short_prompt='你是小情绪。')
    recipe['generation']['parallel_batches'] = 1
    path.write_text(yaml.safe_dump(recipe, allow_unicode=True))
    return recipe


class PolicyTeacher(FakeTeacher):
    def __init__(self, *, wrong_identity=False, wrong_fact=False):
        super().__init__()
        self.wrong_identity, self.wrong_fact = wrong_identity, wrong_fact

    def generate(self, prompt, schema):
        if schema not in (FactReviews, ExpressionReviews):
            return super().generate(prompt, schema)
        self.calls.append((prompt, schema.__name__))
        payload = json.loads(prompt.split('\n', 1)[1])
        rows = []
        for slot in payload['slots']:
            if schema is FactReviews:
                rows.append(dict(slot_id=slot['slot_id'], accepted=not self.wrong_fact,
                    accuracy=2 if self.wrong_fact else 5, reason='Original test source',
                    turns=[dict(assistant_turn=i, correct=not self.wrong_fact,
                        unsupported_claims=['Invented private activity'] if self.wrong_fact else [],
                        reason='Checked source') for i in range(slot['turns'])]))
            else:
                rows.append(dict(slot_id=slot['slot_id'], accepted=True, naturalness=5, style=5,
                    continuity=5, issues=[], reason='Contextual name, body judged separately',
                    turns=[dict(assistant_turn=i, in_character=True, naturalness=5, style=5,
                                continuity=5, reason='Original test expression') for i in range(slot['turns'])],
                    persona_compliance=[dict(assistant_turn=i, self_reference=False,
                        marker_supported=True, context_appropriate=True,
                        identity_consistent=not self.wrong_identity) for i in range(slot['turns'])]))
        return schema(reviews=rows)


def test_contextual_names_and_independent_axes_persist(recipe_path, tmp_path):
    policy_recipe(recipe_path)
    out = tmp_path/'immersive'
    report = run_curriculum(recipe_path, out, teacher=PolicyTeacher())
    assert report['status'] == 'complete'
    rows = json.loads((out/'review.json').read_text())
    assert all('小情绪' not in t['body'] for r in rows for t in r['candidate']['turns'])
    assert all(r['review']['role_review']['accepted'] for r in rows)
    assert {r['system_prompt_mode'] for r in rows} == {'empty'}  # per-split rounding, 2 + 1
    with sqlite3.connect(out/'curriculum.sqlite') as con:
        assert con.execute('SELECT count(*) FROM samples').fetchone()[0] == 3
        assert con.execute('SELECT count(*) FROM attempts').fetchone()[0] == 3
        assert con.execute('SELECT count(*) FROM human_reviews').fetchone()[0] == 0
    (out/'train.jsonl').write_text('changed')
    with pytest.raises(ValueError, match='artifacts changed'):
        run_curriculum(recipe_path, out, teacher=PolicyTeacher())


@pytest.mark.parametrize('axis', ['identity', 'fact'])
def test_persona_or_fact_failure_cannot_be_compensated(recipe_path, tmp_path, axis):
    policy_recipe(recipe_path)
    out = tmp_path/axis
    report = run_curriculum(recipe_path, out, teacher=PolicyTeacher(
        wrong_identity=axis == 'identity', wrong_fact=axis == 'fact'))
    assert report['accepted'] == 0 and report['status'] == 'partial'
    state = json.loads((out/'state.json').read_text())
    attempts = [a for group in state['attempts'].values() for a in group]
    assert all(a['review']['role_review']['reasons'] for a in attempts)
    if axis == 'fact':
        assert all(a['review']['role_review']['facts']['turns'][0]['unsupported_claims'] for a in attempts)


def test_exact_balanced_focus_and_system_quota():
    slots = [dict(slot_id=f't-{i}', split='train', turns=3 if i < 128 else 1) for i in range(320)]
    slots += [dict(slot_id=f'v-{i}', split='validation', turns=1) for i in range(50)]
    recipe = dict(seed=42, lyric_focus=dict(enabled=True, min_train_uses=10, max_line_uses=32),
                  system_prompt=dict(mode='mixed_minimal', empty_ratio=.75, short_prompt='你是原创人物。'))
    sources = {'lines': {str(i): {'song_id': f'song-{i}'} for i in range(38)}}
    plan = apply_policies(slots, recipe, sources)
    counts = list(plan['training_target_counts'].values())
    assert len(counts) == 38 and set(counts) == {15, 16} and sum(counts) == 576
    assert sum(s['system_prompt']['mode'] == 'empty' for s in slots if s['split'] == 'train') == 240
    assert all(len(s['lyric_ids']) == len(set(s['lyric_ids'])) for s in slots)
    assert not plan['inference_whitelist']
    with pytest.raises(ValueError, match='Insufficient'):
        apply_policies([dict(slot_id='one', split='train', turns=1)], recipe, sources)
    with pytest.raises(ValueError, match='minimum cannot exceed'):
        LyricFocusPolicy(enabled=True, min_train_uses=33, max_line_uses=32)


def test_focus_lines_must_belong_to_catalog(recipe_path):
    recipe = yaml.safe_load(recipe_path.read_text())
    bank_path = recipe_path.parent/'bank.json'
    bank = json.loads(bank_path.read_text())
    for i, line in enumerate(bank['lines']):
        line.update(song_id=f's-{i}', version_id=f'v-{i}', line_number=1)
    bank_path.write_text(json.dumps(bank))
    catalog = {'songs': [dict(work_id=l['song_id'], version_id=l['version_id'],
                             full_text=l['text'], title=l['title']) for l in bank['lines']]}
    (recipe_path.parent/'catalog.json').write_text(json.dumps(catalog))
    recipe['sources']['lyric_catalog'] = 'catalog.json'
    recipe['lyric_focus'] = dict(enabled=True, min_train_uses=1, max_line_uses=32)
    recipe_path.write_text(yaml.safe_dump(recipe))
    load_sources(load_recipe(recipe_path))
    bank['lines'][0]['song_id'] = 's-1'
    bank_path.write_text(json.dumps(bank))
    with pytest.raises(ValueError, match='attributed original'):
        load_sources(load_recipe(recipe_path))


def test_spontaneous_lyric_fit_is_diagnostic_only(recipe_path, tmp_path):
    recipe = policy_recipe(recipe_path)
    bank_path = recipe_path.parent/'bank.json'
    bank = json.loads(bank_path.read_text())
    for i, line in enumerate(bank['lines']):
        line.update(song_id=f's-{i}', version_id=f'v-{i}', line_number=1)
    bank_path.write_text(json.dumps(bank))
    (recipe_path.parent/'catalog.json').write_text(json.dumps({'songs': [dict(
        work_id=l['song_id'], version_id=l['version_id'], full_text=l['text']) for l in bank['lines']]}))
    recipe['sources']['lyric_catalog'] = 'catalog.json'
    recipe['lyric_focus'] = dict(enabled=True, min_train_uses=1, max_line_uses=32)
    recipe_path.write_text(yaml.safe_dump(recipe))
    class SpontaneousTeacher(PolicyTeacher):
        def generate(self, prompt, schema):
            result = super().generate(prompt, schema)
            if schema in (CurriculumReviews, ExpressionReviews):
                for review in result.reviews:
                    review.lyric_fit = 1  # Genuine line, weak topic relation, no explicit harmful mismatch.
            return result
    teacher = SpontaneousTeacher()
    out = tmp_path/'spontaneous'
    report = run_curriculum(recipe_path, out, teacher=teacher)
    assert report['status'] == 'complete' and report['lyric_focus_audit']['passed']
    assert any('lyric_fit仅作诊断' in prompt for prompt, schema in teacher.calls if schema == 'CurriculumReviews')
    assert any('do not reject an otherwise' in prompt for prompt, schema in teacher.calls if schema == 'ExpressionReviews')


def test_missing_candidate_recovers_with_specific_feedback(recipe_path, tmp_path):
    recipe = yaml.safe_load(recipe_path.read_text())
    recipe['generation']['parallel_batches'] = 1
    recipe_path.write_text(yaml.safe_dump(recipe))
    class OmissionTeacher(FakeTeacher):
        missing = True
        feedback = None
        def generate(self, prompt, schema):
            if schema is CurriculumBatch:
                payload = json.loads(prompt.split('\n', 1)[1])
                if self.missing:
                    self.missing = False
                    return schema(samples=[])
                for sid, value in payload['retry_feedback'].items():
                    if value.get('repair_guidance'):
                        self.feedback = value
            return super().generate(prompt, schema)
    teacher = OmissionTeacher()
    out = tmp_path/'omission'
    assert run_curriculum(recipe_path, out, teacher=teacher)['status'] == 'complete'
    assert teacher.feedback['reasons'] == ['missing_generated_candidate']
    assert 'original factual quotes' in teacher.feedback['repair_guidance']
    with sqlite3.connect(out/'curriculum.sqlite') as con:
        attempts = [json.loads(r[0]) for r in con.execute('SELECT payload FROM attempts')]
    assert any('missing_or_duplicate_candidate' in a['errors'] for a in attempts)


def test_adjacent_context_bound_to_correct_position():
    card, snapshot = experience_fixture()
    quote = snapshot['evidence']['ev']['quote']
    import hashlib
    text = '前文。' + quote + '後文。'
    ev = snapshot['evidence']['ev']
    ev.update(offset=3, end=3 + len(quote), context_before='前文。', context_after='後文。')
    snapshot['versions']['v'].update(document={'text': text}, text_sha256=hashlib.sha256(text.encode()).hexdigest())
    witness = verify_cards([card], snapshot, 'demo')[0]['source_witnesses'][0]
    assert witness['context_before_span'] == [0, 3]
    ev['context_before'] = '後文。'  # Exists in document, but not at the claimed adjacent position.
    with pytest.raises(ValueError, match='Adjacent source context'):
        verify_cards([card], snapshot, 'demo')


def test_explicit_daily_quotas_override_ratio(tmp_path):
    card, snapshot = experience_fixture()
    (tmp_path/'cards.jsonl').write_text('')
    (tmp_path/'experiences.jsonl').write_text(json.dumps(card)+'\n')
    (tmp_path/'snapshot.json').write_text(json.dumps(snapshot))
    (tmp_path/'bank.json').write_text(json.dumps({'character': 'demo', 'lines': [
        {'id': str(i), 'text': f'Original song line {i}'} for i in range(4)]}))
    recipe = dict(character={'id': 'demo'}, seed=42,
        sources={name: str(tmp_path/file) for name, file in dict(evidence_cards='cards.jsonl',
            experience_cards='experiences.jsonl', experience_snapshot='snapshot.json', lyric_bank='bank.json').items()},
        experience=dict(enabled=True, daily_recall_ratio=0, min_turns=1), quality={'ah_opening_max_rate': 0},
        splits={'train': [dict(topic='daily', conversations=n, turns=1, scenario_family=f'group-{recall}',
            scenario_brief='Original scene', evidence_ids=['exp'], experience_recall=recall)
            for recall, n in [(True, 2), (False, 3)]], 'validation': []})
    slots = make_plan(recipe, load_sources(recipe))['slots']
    assert Counter(s['experience_mode'] for s in slots) == {'daily_recall': 2, 'none': 3}


@pytest.mark.parametrize('present,claims', [(None, []), (False, []), (True, []), (True, [' '])])
def test_supported_public_experience_is_an_independent_per_turn_gate(present, claims):
    slot = dict(slot_id='new', turns=2, require_each_reply=True)
    facts = dict(reviews=[dict(slot_id='new', accepted=True, accuracy=5, reason='Review', turns=[
        dict(assistant_turn=i, correct=True, unsupported_claims=[], reason='Source checked',
             public_experience_present=True if i == 0 else present,
             supported_experience_claims=['A supported body experience'] if i == 0 else claims)
        for i in range(2)])])
    expression = dict(reviews=[dict(slot_id='new', accepted=True, naturalness=5, style=5,
        continuity=5, issues=[], reason='Natural', turns=[dict(assistant_turn=i, in_character=True,
        naturalness=5, style=5, continuity=5, reason='Natural') for i in range(2)])])
    pair = paired_reviews({'facts': {'result': facts}, 'expression': {'result': expression}}, [slot])['new']
    assert not pair['accepted'] and 'facts_missing_supported_experience_turn' in pair['reasons']
    slot['require_each_reply'] = False
    assert paired_reviews({'facts': {'result': facts}, 'expression': {'result': expression}}, [slot])['new']['accepted']


def test_required_experience_prompt_distinguishes_original_claims_from_names():
    facts, expression = review_prompts(dict(character={}, slots=[dict(slot_id='test', turns=1,
        require_each_reply=True)], candidates=[], experiences={}))
    assert 'EVERY assistant body' in facts
    assert 'bare song/colleague name' in facts and 'supported_experience_claims' in facts
    assert 'original quote' in facts and 'unfulfilled public wish' in facts
    assert 'without exempting any turn' in expression
