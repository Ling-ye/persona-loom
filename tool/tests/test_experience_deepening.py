import json
import pytest
import yaml
from persona_data.curriculum import run_curriculum,retry_budget_used
from persona_data.curriculum_migration import migrate_deepening
from persona_data.role_review import review_prompts
from test_curriculum import FakeTeacher,recipe_path as recipe_path


def test_old_expression_prompt_unchanged_and_new_policy_rejects_rote_repetition():
    payload={'character':{},'slots':[],'candidates':[]}
    old_facts,old_expression=review_prompts(payload)
    facts,expression=review_prompts(dict(payload,allow_same_experience_deepening=True))
    assert facts==old_facts
    assert 'not repeat the same event' in old_expression
    assert 'not repeat the same event' not in expression
    assert 'Deepening the SAME public event is allowed' in expression
    assert 'Reject rote restatement that ignores the new message' in expression


def test_explicit_migration_preserves_accepted_and_old_rejections(recipe_path,tmp_path):
    old=tmp_path/'old'
    run_curriculum(recipe_path,old,teacher=FakeTeacher(),max_new=1)
    before=json.loads((old/'state.json').read_text())
    recipe=yaml.safe_load(recipe_path.read_text())
    recipe['generation']['allow_same_experience_deepening']=True
    new_recipe=recipe_path.with_name('new.yaml')
    new_recipe.write_text(yaml.safe_dump(recipe))
    target=tmp_path/'new'
    migrate_deepening(old,new_recipe,target)
    after=json.loads((target/'state.json').read_text())
    assert after['accepted']==before['accepted']
    for sid,attempts in before['attempts'].items():
        assert after['attempts'][sid]==[dict(a,inherited_from_build=before['build_hash']) for a in attempts]
        assert retry_budget_used(after['attempts'][sid])==0
    assert run_curriculum(new_recipe,target,teacher=FakeTeacher())['status']=='complete'
    assert json.loads((old/'state.json').read_text())==before


def test_migration_cannot_silently_change_quality_threshold(recipe_path,tmp_path):
    old=tmp_path/'old'
    run_curriculum(recipe_path,old,teacher=FakeTeacher(),max_new=1)
    recipe=yaml.safe_load(recipe_path.read_text())
    recipe['generation'].update(allow_same_experience_deepening=True,review_min_score=2)
    other=recipe_path.with_name('bad.yaml')
    other.write_text(yaml.safe_dump(recipe))
    with pytest.raises(ValueError,match='Only same-experience'):
        migrate_deepening(old,other,tmp_path/'new')


def test_plan_only_persists_interruption_status_for_clean_migration(recipe_path,tmp_path):
    root=tmp_path/'build'
    run_curriculum(recipe_path,root,plan_only=True)
    path=root/'state.json'
    state=json.loads(path.read_text())
    state['attempts']['train-01-0001']=[{'number':1,'status':'running'}]
    path.write_text(json.dumps(state))
    run_curriculum(recipe_path,root,plan_only=True)
    assert json.loads(path.read_text())['attempts']['train-01-0001'][0]['status']=='interrupted'
