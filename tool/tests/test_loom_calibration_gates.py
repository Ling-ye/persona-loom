"""Style calibration keeps hard gates and does not turn alternatives into SFT."""
from copy import deepcopy

import pytest
from test_loom_pipeline import approved, record, setup

from persona_data.loom import calibration
from persona_data.loom.contracts import Recipe
from persona_data.loom.store import Store, read_rows


class Teacher:
    identity = {'model': 'TEST'}

    def call(self, purpose, instruction, data, schema):
        self.history = deepcopy(data['history'])
        note = record(1).annotations[0].model_dump(exclude={'assistant_index', 'simulated_reaction'})
        return schema(content='TEST alternative ヰヰ参加公开演出。ああ', **note), str(data['attempt']), 'TEST'


@pytest.mark.parametrize('failure', [None, 'factual_support', 'customization', 'continuity',
                                    'reaction_fit', 'chinese_naturalness', 'responsive', 'unsupported_claims'])
def test_style_difference_can_be_calibrated_but_hard_failures_are_rejected(tmp_path, monkeypatch, failure):
    with Store(tmp_path) as store:
        setup(store)
        source = record(2)
        source.plan.run_fingerprint = 'TEST pilot'
        def review(store, teacher, candidate):
            verdict = approved()
            verdict.body_style = False
            if failure == 'unsupported_claims':
                verdict.unsupported_claims = ['TEST unsupported claim']
            elif failure:
                setattr(verdict, failure, False)
            candidate.reviews = [verdict]
            return candidate
        monkeypatch.setattr(calibration, 'review_dialogue', review)
        teacher = Teacher()
        if failure:
            with pytest.raises(ValueError, match='No independently eligible alternative'):
                calibration.reviewed_alternative(store, teacher, source, 'TEST release')
            assert len(store.objects('calibration_candidate')) == 3
            assert all(not r['eligible'] for r in store.objects('calibration_candidate'))
        else:
            result, _ = calibration.reviewed_alternative(store, teacher, source, 'TEST release')
            assert not result.reviews[-1].accepted
            assert result.supervised_assistant_indices == [1]
            assert teacher.history == [m.model_dump() for m in source.messages[:-1]]
            assert len(store.objects('calibration_candidate')) == 1
            assert store.objects('calibration_candidate')[0]['eligible']
        assert not store.objects('accepted') and not store.objects('human_review')


def test_legacy_alternative_keeps_all_dimension_requirement():
    candidate = record(1)
    candidate.reviews = [approved()]
    candidate.reviews[-1].body_style = False
    assert not calibration.alternative_eligible(candidate)


def test_private_audit_assets_are_bound_and_hidden_from_blind_page(tmp_path, monkeypatch):
    class BlindTeacher(Teacher):
        identity = {'model': 'TEST SECRET MODEL'}

        def call(self, purpose, instruction, data, schema):
            if schema is calibration.PairJudgment:
                return schema(winner='A', reason='TEST SECRET JUDGE REASON'), 'judge', 'TEST'
            return super().call(purpose, instruction, data, schema)

    with Store(tmp_path / 'store') as store:
        setup(store)
        source = record(2)
        source.plan.id = 'TEST:train:0000'
        store.put('accepted', source.plan.id, source)
        monkeypatch.setattr(calibration, 'review_dialogue', lambda s, t, r: r.model_copy(update={'reviews': [approved()]}))
        recipe = Recipe(id='TEST', targets={'train': 1}, calibration_pairs=1, calibration_dialogues=1)
        bundle = tmp_path / 'bundle'
        calibration.prepare_calibration(store, BlindTeacher(), recipe, bundle)
        html = (bundle / 'review.html').read_text()
        assert 'TEST SECRET MODEL' not in html and 'TEST SECRET JUDGE REASON' not in html
        assert 'teacher_winner' not in html and 'alternative_review' not in html
        assert read_rows(bundle / 'private-mapping.jsonl')[0]['teacher']['model'] == 'TEST SECRET MODEL'
        assert len(read_rows(bundle / 'private-alternatives.jsonl')) == 1
        (bundle / 'private-alternatives.jsonl').write_text('TEST changed')
        with pytest.raises(ValueError, match='Original calibration bundle changed'):
            calibration.import_calibration(store, bundle, tmp_path / 'labels-not-read', tmp_path / 'multi-not-read')
