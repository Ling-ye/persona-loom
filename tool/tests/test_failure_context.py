import json

import pytest
import yaml

from persona_data.curriculum import CurriculumBatch, CurriculumCandidate, CurriculumTurn, _duplicate, run_curriculum
from persona_data.curriculum_migration import migrate_repair_context
from test_curriculum import FakeTeacher, recipe_path  # noqa: F401


def candidate(body='我刚才记错了，你说的是蓝色。'):
    return CurriculumCandidate(slot_id='repair', scenario_summary='修正颜色记录',
        turns=[CurriculumTurn(user='请纠正刚才的记录。',body=body,lyric_id='original',
            evidence_ids=[],style_ids=[])])


def frozen(answer):
    return {'case_id':answer,'history':[{'role':'user','content':'我选蓝色。'},
            {'role':'assistant','content':answer}], 'user':'请纠正刚才的记录。'}


def accepted(case,split='train'):
    return {'candidate':candidate().model_dump(),'failure_case':case,'split':split}


def test_different_real_failure_histories_can_share_a_train_scene():
    slot={'topic':'repair','split':'train','frozen_case':frozen('你选红色。')}
    assert _duplicate(candidate(),[accepted(frozen('你选黄色。'))],.85,slot) is None


def test_case_id_does_not_make_identical_history_new():
    case=frozen('你选红色。')
    other=dict(case,case_id='another model run')
    assert _duplicate(candidate('我重新确认，是蓝色。'),[accepted(other)],.85,
                      {'topic':'repair','split':'train','frozen_case':case})=='duplicate_input_context'


def test_related_repairs_never_cross_splits():
    assert _duplicate(candidate(),[accepted(frozen('你选黄色。'),'validation')],.85,
                      {'topic':'repair','split':'train','frozen_case':frozen('你选红色。')})=='cross_split_near_input'


def test_an_unrelated_question_still_uses_normal_duplicate_checks():
    old={'candidate':candidate().model_dump(),'split':'train'}
    assert _duplicate(candidate(),[old],.85,{'topic':'daily','split':'train'})=='duplicate_conversation'


def add_frozen_case(path):
    recipe=yaml.safe_load(path.read_text())
    case=dict(frozen('你选红色。'),model_id='fixture',model_sha256='a'*64,
        source_file_sha256='b'*64,generation={'seed':42},response='仍是红色。',
        failure_reason='History contradiction',evidence_ids=['fact1'])
    (path.parent/'cases.jsonl').write_text(json.dumps(case)+'\n')
    recipe['sources']['response_cases']='cases.jsonl'
    recipe['splits']['train'].append({'topic':'repair','conversations':1,'turns':1,
        'scenario_family':'repair','scenario_brief':'Repair the actual history',
        'response_case_ids':[case['case_id']]})
    path.write_text(yaml.safe_dump(recipe))


def test_context_migration_preserves_samples_rejections_and_boundaries(recipe_path,tmp_path):
    add_frozen_case(recipe_path)
    old,new=tmp_path/'old',tmp_path/'new'
    run_curriculum(recipe_path,old,teacher=FakeTeacher())
    before=json.loads((old/'state.json').read_text())
    assert before['accepted']
    assert any(a['status']=='rejected' for aa in before['attempts'].values() for a in aa)
    report=migrate_repair_context(old,recipe_path,new)
    after=json.loads((new/'state.json').read_text())
    assert before['accepted']==after['accepted']
    assert report['accepted_preserved']==len(before['accepted'])
    for sid,attempts in before['attempts'].items():
        for original,migrated in zip(attempts,after['attempts'][sid],strict=True):
            assert {k:v for k,v in migrated.items() if k!='inherited_from_build'}==original
    assert after['migration']['old_rejections_not_relabelled']
    with pytest.raises(ValueError,match='only be applied once'):
        migrate_repair_context(new,recipe_path,tmp_path/'again')

    class Repair(FakeTeacher):
        def generate(self,prompt,schema):
            result=super().generate(prompt,schema)
            if schema is CurriculumBatch:
                payload=json.loads(prompt.split('\n',1)[1])
                slots={s['slot_id']:s for s in payload['slots']}
                for sample in result.samples:
                    if slots[sample.slot_id].get('frozen_case'):
                        sample.turns[0].user=slots[sample.slot_id]['frozen_case']['user']
            return result
    assert run_curriculum(recipe_path,new,teacher=Repair())['status']=='complete'


def test_context_migration_cannot_change_quality_or_quotas(recipe_path,tmp_path):
    add_frozen_case(recipe_path)
    old=tmp_path/'old'
    run_curriculum(recipe_path,old,teacher=FakeTeacher())
    recipe=yaml.safe_load(recipe_path.read_text())
    recipe['generation']['review_min_score']=1
    recipe_path.write_text(yaml.safe_dump(recipe))
    with pytest.raises(ValueError,match='cannot change recipe'):
        migrate_repair_context(old,recipe_path,tmp_path/'new')
