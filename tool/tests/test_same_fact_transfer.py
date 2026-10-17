import json
import copy
import yaml
from persona_data.curriculum import (CurriculumBatch,CurriculumReviews,CurriculumCandidate,
    _generation_prompt,_duplicate,load_recipe,load_sources,make_plan,run_curriculum)
from test_curriculum import recipe_path as recipe_path,FakeTeacher

def test_transfer_option_default_keeps_legacy_prompt(recipe_path):
    recipe=load_recipe(recipe_path);sources=load_sources(recipe);slots=make_plan(recipe,sources)['slots']
    original=_generation_prompt(slots,recipe,sources,{},[])
    recipe['generation']['allow_same_fact_new_context']=False
    assert _generation_prompt(slots,recipe,sources,{},[])==original

def test_transfer_changes_duplicate_rubric_not_score_or_grounding_gate(recipe_path,tmp_path):
    value=yaml.safe_load(recipe_path.read_text());value['generation']['allow_same_fact_new_context']=True
    recipe_path.write_text(yaml.safe_dump(value,allow_unicode=True))
    class Teacher(FakeTeacher):
        def __init__(self):super().__init__();self.original_prompts=[]
        def generate(self,prompt,schema):
            self.original_prompts.append((prompt,schema))
            data=json.loads(prompt[prompt.index('{"character"'):]) if schema is CurriculumBatch else json.loads(prompt.split('\n',1)[1])
            return super().generate('instruction\n'+json.dumps(data),schema)
    teacher=Teacher();out=tmp_path/'result';report=run_curriculum(recipe_path,out,teacher=teacher)
    assert report['status']=='complete'
    primary=next(p for p,s in teacher.original_prompts if s is CurriculumReviews)
    assert '不能仅因底层知识点、核对目的或答案相同而拒绝' in primary
    assert '有效用户上下文及互动行为实质相同，仍应拒绝' in primary
    assert '每项至少review_min_score' in primary
    assert '不存在的私人经历' in primary
    assert '纯粹换字而提问目的相同仍应拒绝' not in primary
    state=json.loads((out/'state.json').read_text());row=next(iter(state['accepted'].values()))
    candidate=CurriculumCandidate.model_validate(row['candidate'])
    slot={'split':row['split'],'topic':row['topic']}
    assert _duplicate(candidate,[row],.78,slot)=='duplicate_conversation'
    near=copy.deepcopy(candidate);near.turns[0].user+='不同'
    assert _duplicate(near,[row],.78,{'split':'other','topic':row['topic']})=='cross_split_near_input'
