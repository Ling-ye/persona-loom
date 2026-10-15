import json

import pytest

from persona_data import scenario_sets as mod
from persona_data.models import digest


def record(split='train',supervision='all_assistant'):
    return {'sample_id':'training-example','split':split,'category':'facts','supervision':supervision,
        'messages':[{'role':'system','content':''},{'role':'user','content':'说说创作'},
                    {'role':'assistant','content':'原创人物画过蓝色封面。'},
                    {'role':'user','content':'再说明一下'},
                    {'role':'assistant','content':'原创人物后来设计过一件演出衣装。'}],
        'experience_claims':[
            {'experience_id':'cover','message_index':2,'claim_text':'原创人物画过蓝色封面。'},
            {'experience_id':'costume','message_index':4,'claim_text':'原创人物后来设计过一件演出衣装。'}]}


def cards():
    return {name:{'kind':'experience','card_id':name,'source_binding_verified':True,
                  'source_witnesses':[{'quote':'原创测试原文'}]} for name in ('cover','costume')}


def test_only_actual_supervised_training_facts_are_anchors():
    anchors=mod.training_anchors([record('validation'),record(supervision='last_assistant')],cards())
    assert set(anchors)=={'costume'}
    assert anchors['costume']['message_index']==4
    bad=record()
    bad['experience_claims'][0]['claim_text']='正文中没有的说法'
    with pytest.raises(ValueError,match='Invalid supervised'):
        mod.training_anchors([bad],cards())


class Teacher:
    def __init__(self,reject=False): self.calls=[];self.reject=reject
    def generate(self,prompt,schema):
        self.calls.append(schema)
        data=json.loads(prompt.split('\n',1)[1])
        if schema is mod.Scenarios:
            return schema(cases=[{'slot_id':s['slot_id'],
                'users':['原创情境'+digest([s['slot_id'],i]) for i in range(s['turns'])],
                'evidence_ids':['cover','costume'],'purpose':'原创结构测试',
                'training_fact_ids':[s['training_fact_id']] if s.get('training_fact_id') else []}
                for s in data['slots']])
        assert schema is mod.CoverageChecks
        return schema(checks=[{'slot_id':c['slot_id'],'only_target_facts':not self.reject,
            'answerable_from_target':True,'self_contained':True,'grounded_in_original_source':True,
            'reason':'Test-only reviewer finding'} for c in data['cases']])


def setup(tmp_path,monkeypatch,teacher):
    monkeypatch.setattr(mod,'load_recipe',lambda p:{'seed':42,'teacher':{}})
    monkeypatch.setattr(mod,'load_sources',lambda recipe:{'cards':cards(),'input_hashes':{'fixture':'source-hash'}})
    monkeypatch.setattr(mod,'CodexCLI',lambda *a:teacher)
    avoid=tmp_path/'avoid.json';avoid.write_text('[]')
    train=tmp_path/'records.jsonl';train.write_text(json.dumps(record())+'\n')
    return avoid,train


def test_transfer_questions_bind_training_and_pass_separate_review(tmp_path,monkeypatch):
    teacher=Teacher()
    avoid,train=setup(tmp_path,monkeypatch,teacher)
    out=tmp_path/'questions'
    result=mod.freeze('recipe',avoid,out,training_records=train)
    assert result['complete'] and result['count']==60
    facts=[c for c in json.loads((out/'cases.json').read_text()) if c['category']=='facts']
    assert len(facts)==20 and all(c['training_fact_ids'] for c in facts)
    assert all(c['knowledge_coverage']=='fact_explicitly_present_in_supervised_train_new_scenario' for c in facts)
    assert teacher.calls.count(mod.CoverageChecks)==4
    before=len(teacher.calls)
    mod.freeze('recipe',avoid,out,training_records=train)
    assert len(teacher.calls)==before


def test_unsupported_question_scope_rejected_without_resetting_retry_budget(tmp_path,monkeypatch):
    teacher=Teacher(reject=True)
    avoid,train=setup(tmp_path,monkeypatch,teacher)
    out=tmp_path/'questions'
    result=mod.freeze('recipe',avoid,out,training_records=train)
    assert not result['complete'] and len(result['gaps'])==20
    state=json.loads((out/'state.json').read_text())
    assert all(len(state['attempts'][sid])==4 for sid in result['gaps'])
    assert all(a['error']=='factual_transfer_coverage_rejected' for sid in result['gaps'] for a in state['attempts'][sid])
    before=len(teacher.calls)
    mod.freeze('recipe',avoid,out,training_records=train)
    assert len(teacher.calls)==before


def test_legacy_questions_do_not_claim_training_exposure(tmp_path,monkeypatch):
    teacher=Teacher()
    avoid,_=setup(tmp_path,monkeypatch,teacher)
    out=tmp_path/'legacy'
    mod.freeze('recipe',avoid,out)
    cases=json.loads((out/'cases.json').read_text())
    assert all(c['knowledge_coverage']=='evidence_available_training_exposure_not_established'
               for c in cases if c['category']=='facts')
    assert mod.CoverageChecks not in teacher.calls


def test_factual_seed_cannot_bypass_coverage_review(tmp_path,monkeypatch):
    avoid,train=setup(tmp_path,monkeypatch,Teacher())
    seed=tmp_path/'seed.json'
    seed.write_text(json.dumps([{'slot_id':'heldout-facts-01','users':['原题'],
        'purpose':'尝试跳过审核','evidence_ids':['cover']}]))
    with pytest.raises(ValueError,match='non-factual'):
        mod.freeze('recipe',avoid,tmp_path/'new',training_records=train,seed_scenarios=seed)
