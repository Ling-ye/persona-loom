import json
import pytest
import yaml

from persona_data.curriculum import CurriculumReviews, run_curriculum
from persona_data.curriculum_recovery import recover
from test_curriculum import FakeTeacher, recipe_path as recipe_path


def repair_recipe(path):
    value=yaml.safe_load(path.read_text())
    value['generation']['retry_budget_epoch']=1
    output=path.with_name('repair.yaml')
    output.write_text(yaml.safe_dump(value,allow_unicode=True))
    return output


def test_one_explicit_epoch_preserves_accepted_records_and_failures(recipe_path,tmp_path):
    class Partial(FakeTeacher):
        def generate(self,prompt,schema):
            result=super().generate(prompt,schema)
            if schema is CurriculumReviews:
                for item in result.reviews:
                    if item.slot_id!='train-01-0001':
                        item.accepted=False
                        item.grounding=2
                        item.unsupported_claims=['original fixture failure']
            return result
    original=tmp_path/'old'
    run_curriculum(recipe_path,original,teacher=Partial())
    before=json.loads((original/'state.json').read_text())
    assert len(before['accepted'])==1
    repair=repair_recipe(recipe_path)
    target=tmp_path/'retry'
    report=recover(original,repair,target)
    assert report['accepted_preserved']==1
    after=json.loads((target/'state.json').read_text())
    assert before['accepted']==after['accepted'] and before['attempts']==after['attempts']
    assert run_curriculum(repair,target,teacher=FakeTeacher())['status']=='complete'
    done=json.loads((target/'state.json').read_text())
    for key,value in before['accepted'].items():
        assert done['accepted'][key]==value
    assert done['recovery']['review_thresholds_unchanged']


def test_recovery_cannot_lower_the_quality_bar(recipe_path,tmp_path):
    original=tmp_path/'old'
    run_curriculum(recipe_path,original,teacher=FakeTeacher(reject=True))
    repair=repair_recipe(recipe_path)
    value=yaml.safe_load(repair.read_text())
    value['quality']['max_body_chars']=150
    repair.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError,match='quality rules'):
        recover(original,repair,tmp_path/'retry')


def test_original_retry_budget_must_be_exhausted_first(recipe_path,tmp_path):
    original=tmp_path/'old'
    run_curriculum(recipe_path,original,teacher=FakeTeacher(),max_new=1)
    with pytest.raises(ValueError,match='Resume the original'):
        recover(original,repair_recipe(recipe_path),tmp_path/'retry')
