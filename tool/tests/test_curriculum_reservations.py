"""Confirmed reservations bridge into actual curriculum generation, never training."""
import json
from collections import Counter

import pytest
import yaml

from test_experiment_quota import approval, bank, preview, replay
from test_experience import fixture as experience_fixture
from persona_data.curriculum import (CurriculumBatch, CurriculumReviews, load_recipe,
                                     load_sources, make_plan, run_curriculum)
from persona_data.experiment_quota import SHORT_SYSTEM, make_quota_plan
from persona_data.models import digest
from persona_data.role_review import ExpressionReviews, FactReviews


def write_bundle(path, bundle):
    for key in ('quota_plan', 'preview', 'replay_candidates'):
        bundle[key + '_sha256'] = digest(bundle[key])
    path.write_text(json.dumps(bundle, ensure_ascii=False))


def reserved_recipe(tmp_path, bank, replay_count=0):
    lines, catalog = bank
    rows, old = preview(lines), [replay(lines, i) for i in range(replay_count)]
    quota = make_quota_plan(rows, old, lines, catalog, approval=approval(rows))
    bundle = dict(schema_version=1, character_id='demo', quota_plan=quota, preview=rows, replay_candidates=old)
    write_bundle(tmp_path/'reservations.json', bundle)
    card, snapshot = experience_fixture()
    (tmp_path/'experiences.jsonl').write_text(json.dumps(card)+'\n')
    (tmp_path/'snapshot.json').write_text(json.dumps(snapshot))
    (tmp_path/'cards.jsonl').write_text('')
    (tmp_path/'bank.json').write_text(json.dumps({'character_id': 'demo', 'lines': lines}))
    (tmp_path/'catalog.json').write_text(json.dumps({'songs': [dict(work_id=line['song_id'],
        full_text=line['text']+'\n原創共通の副歌', version_id=f'version-{i:02d}') for i, line in enumerate(lines)]}))
    counts = Counter((s['origin'], s['category'], s['turns']) for s in quota['slots']
                     if s['origin'] in {'new_base', 'new_replay_gap'})
    groups = [dict(topic={'daily': 'daily', 'works': 'facts', 'boundary': 'uncertainty'}[category],
        conversations=n, turns=turns, scenario_family=f'{origin}-{category}-{turns}',
        scenario_brief='An original separate scene', evidence_ids=['exp'],
        reservation_origin=origin, reservation_category=category)
        for (origin, category, turns), n in counts.items()]
    recipe = dict(schema_version=1, character={'id': 'demo', 'name': '原创角色',
        'system_prompt': SHORT_SYSTEM}, seed=42,
        sources=dict(evidence_cards='cards.jsonl', lyric_bank='bank.json', lyric_catalog='catalog.json',
                     experience_cards='experiences.jsonl', experience_snapshot='snapshot.json'),
        reservations='reservations.json', experience=dict(enabled=True, require_each_reply=True, min_turns=1),
        persona=dict(enabled=True, self_reference='ヰヰ', self_reference_mode='required',
                     min_extra_markers_per_reply=0, identity_mode='immersive'),
        system_prompt=dict(mode='mixed_minimal', empty_ratio=.75, short_prompt=SHORT_SYSTEM),
        lyric_focus=dict(enabled=True, min_train_uses=15, max_line_uses=32),
        teacher={'model': 'fake'}, generation=dict(batch_size=4, parallel_batches=1, max_retries_per_slot=0),
        quality={'ah_opening_max_rate': 0, 'max_body_chars': 240},
        splits={'train': groups, 'validation': [dict(topic='facts', conversations=50, turns=1,
            scenario_family='new-validation', scenario_brief='Distinct validation scenes', evidence_ids=['exp'])]})
    path = tmp_path/'recipe.yaml'
    path.write_text(yaml.safe_dump(recipe, allow_unicode=True))
    return path, bundle


@pytest.mark.parametrize('replay_count', [0, 7, 80])
def test_confirmed_plan_preserves_assignments_and_never_regenerates_reserved_content(tmp_path, bank, replay_count):
    path, bundle = reserved_recipe(tmp_path, bank, replay_count)
    recipe = load_recipe(path)
    sources = load_sources(recipe)
    plan = make_plan(recipe, sources)
    assert plan == make_plan(recipe, sources)
    expected = {s['slot_id']: s for s in bundle['quota_plan']['slots']
                if s['origin'] in {'new_base', 'new_replay_gap'}}
    train = [s for s in plan['slots'] if s['split'] == 'train']
    assert len(train) == 380 - replay_count and len(plan['slots']) == 430 - replay_count
    assert {s['slot_id'] for s in train} == set(expected)
    for slot in train:
        reserved = expected[slot['slot_id']]
        assert slot['lyric_ids'] == reserved['lyric_ids']
        assert slot['lyric_options'] == [[key] for key in reserved['lyric_ids']]
        assert slot['system_prompt']['content'] == reserved['system_prompt']
        assert slot['require_each_reply']
    assert sources['input_hashes']['reservations']['sha256'] == digest((tmp_path/'reservations.json').read_bytes())
    assert plan['reservations']['global_merge_audit_required']
    assert not plan['reservations']['full_dataset_complete']
    assert plan['lyric_focus']['global_minimum_deferred_to_merge']


@pytest.mark.parametrize('mutation,expected', [
    ('unapproved', 'style-confirmed'), ('plan', 'differs'), ('preview', 'different preview'),
    ('hash', 'hash changed'), ('character', 'character'),
])
def test_bundle_cannot_replace_confirmation_with_a_boolean_or_changed_input(tmp_path, bank, mutation, expected):
    path, bundle = reserved_recipe(tmp_path, bank)
    if mutation == 'unapproved':
        bundle['quota_plan']['preview_approval']['human_style_confirmed'] = False
    if mutation == 'plan':
        bundle['quota_plan']['slots'][20]['lyric_ids'][0] = 'line-00'
        if bundle['quota_plan']['slots'][20]['lyric_ids'][0] == make_quota_plan(
                bundle['preview'], [], *bank, approval=approval(bundle['preview']))['slots'][20]['lyric_ids'][0]:
            bundle['quota_plan']['slots'][20]['lyric_ids'][0] = 'line-01'
    if mutation == 'preview':
        bundle['preview'][0]['messages'][1]['content'] += ' another user question'
    if mutation == 'character':
        bundle['character_id'] = 'other'
    write_bundle(tmp_path/'reservations.json', bundle)
    if mutation == 'hash':
        bundle['preview_sha256'] = 'changed'
        (tmp_path/'reservations.json').write_text(json.dumps(bundle))
    with pytest.raises(ValueError, match=expected):
        load_sources(load_recipe(path))


@pytest.mark.parametrize('change,expected', [('old_preview', 'must declare'), ('count', 'exactly cover'),
                                         ('val_count', 'exactly 50')])
def test_recipe_must_cover_pending_portion_exactly(tmp_path, bank, change, expected):
    path, bundle = reserved_recipe(tmp_path, bank)
    value = yaml.safe_load(path.read_text())
    if change == 'old_preview': value['splits']['train'][0]['reservation_origin'] = 'approved_preview'
    if change == 'count': value['splits']['train'][0]['conversations'] += 20
    if change == 'val_count': value['splits']['validation'][0]['conversations'] = 49
    path.write_text(yaml.safe_dump(value, allow_unicode=True))
    with pytest.raises(ValueError, match=expected):
        recipe = load_recipe(path)
        make_plan(recipe, load_sources(recipe))


class ReservationTeacher:
    def __init__(self):
        self.generated_ids = []

    def generate(self, prompt, schema):
        payload = json.loads(prompt.split('\n', 1)[1])
        if schema is CurriculumBatch:
            samples = []
            for slot in payload['slots']:
                self.generated_ids.append(slot['slot_id'])
                samples.append(dict(slot_id=slot['slot_id'], scenario_summary=digest(slot['slot_id']), turns=[dict(
                    user='An original question '+digest([slot['slot_id'], i]),
                    body='ヰヰ之前谈过歌唱与绘画。这里的新想法是'+digest([slot['slot_id'], i])[:16]+'。',
                    lyric_id=slot['lyric_ids'][i], evidence_ids=['exp'], style_ids=[], experience_ids=['exp'],
                    claim_evidence_ids=['ev'], experience_claims=[dict(claim_text='ヰヰ之前谈过歌唱与绘画。',
                        experience_id='exp', claim_evidence_ids=['ev'])], self_reference_text='ヰヰ')
                    for i in range(slot['turns'])]))
            return schema(samples=samples)
        if schema is CurriculumReviews:
            return schema(reviews=[dict(slot_id=c['slot_id'], accepted=True, grounding=5, naturalness=5,
                persona_fit=5, continuity=5, lyric_fit=5, unsupported_claims=[], reason='Original test review')
                for c in payload['candidates']])
        if schema is FactReviews:
            return schema(reviews=[dict(slot_id=s['slot_id'], accepted=True, accuracy=5, reason='Original test review',
                turns=[dict(assistant_turn=i, correct=True, unsupported_claims=[], reason='Original test review',
                    public_experience_present=True, supported_experience_claims=['ヰヰ之前谈过歌唱与绘画。'])
                    for i in range(s['turns'])]) for s in payload['slots']])
        assert schema is ExpressionReviews
        return schema(reviews=[dict(slot_id=s['slot_id'], accepted=True, naturalness=5, style=5,
            continuity=5, issues=[], reason='Original test review',
            turns=[dict(assistant_turn=i, in_character=True, naturalness=5, style=5, continuity=5,
                        reason='Original test review') for i in range(s['turns'])],
            persona_compliance=[dict(assistant_turn=i, self_reference=True, marker_supported=True,
                context_appropriate=True, identity_consistent=True) for i in range(s['turns'])]) for s in payload['slots']])


def test_actual_generator_only_requests_new_slots_and_reports_merge_gate(tmp_path, bank):
    path, bundle = reserved_recipe(tmp_path, bank, replay_count=7)
    teacher = ReservationTeacher()
    report = run_curriculum(path, tmp_path/'build', teacher=teacher, max_new=1)
    assert len(teacher.generated_ids) == 1 and report['accepted'] == 1
    assert teacher.generated_ids[0].startswith('base-')
    assert report['target'] == 423 and not report['training_ready']
    assert report['reservations']['generated_portion_only']
    assert report['lyric_focus_audit']['global_minimum_deferred_to_merge']
    assert not report['lyric_focus_audit']['minimum_enforced']
    assert 'audit_merged' in report['training_ready_reason']
