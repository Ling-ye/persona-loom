import json
import yaml
from persona_data.curriculum import _generation_prompt,run_curriculum,CurriculumBatch,CurriculumReviews
from test_curriculum import recipe_path as recipe_path,FakeTeacher

def setup(enabled=False):
    return {'character':{'id':'demo','name':'演示'},'generation':{'preserve_retry_context':enabled},
        'quality':{'max_body_chars':120}}, {'cards':{},'lines':{},'profile':{}}

def payload(text):return json.loads(text[text.index('{"character"'):])

def test_disabled_context_keeps_legacy_feedback_shape():
    recipe,sources=setup(False)
    slots=[{'slot_id':'a','evidence_ids':[],'style_ids':[],'lyric_ids':[]}]
    data=payload(_generation_prompt(slots,recipe,sources,{'a':{},'b':{'errors':['x']}},[]))
    assert 'b' in data['retry_feedback']
    assert 'previous_candidate是' not in _generation_prompt(slots,recipe,sources,{},[])

def test_retry_draft_is_slot_scoped_and_never_source_evidence():
    recipe,sources=setup(True)
    slots=[{'slot_id':'a','evidence_ids':[],'style_ids':[],'lyric_ids':[]}]
    draft={'slot_id':'a','turns':[{'user':'具体情境','body':'需要修正的草稿'}]}
    text=_generation_prompt(slots,recipe,sources,{'a':{'previous_candidate':draft},'b':{'previous_candidate':{'other':True}}},[])
    data=payload(text)
    assert set(data['retry_feedback'])=={'a'}
    assert data['retry_feedback']['a']['previous_candidate']==draft
    assert data['cards']==[]
    assert '不是原文证据' in text and '所有回合都重新审核' in text

def test_real_retry_loop_supplies_stored_candidate_and_preserves_good_context(recipe_path,tmp_path):
    value=yaml.safe_load(recipe_path.read_text())
    value['generation'].update(batch_size=1,parallel_batches=1,preserve_retry_context=True)
    recipe_path.write_text(yaml.safe_dump(value,allow_unicode=True))
    class RejectFirst(FakeTeacher):
        def __init__(self):
            super().__init__();self.rejected=False;self.payloads=[]
        def generate(self,prompt,schema):
            data=payload(prompt) if schema is CurriculumBatch else json.loads(prompt.split('\n',1)[1])
            if schema is CurriculumBatch:self.payloads.append(data)
            result=super().generate('instruction\n'+json.dumps(data),schema)
            if schema is CurriculumReviews and not self.rejected:
                self.rejected=True
                result.reviews[0].accepted=False
                result.reviews[0].naturalness=3
                result.reviews[0].reason='需要修正当前回应的衔接'
            return result
    teacher=RejectFirst();report=run_curriculum(recipe_path,tmp_path/'built',teacher=teacher)
    assert report['status']=='complete'
    repaired=[p for p in teacher.payloads if any('previous_candidate' in f for f in p['retry_feedback'].values())]
    assert repaired
    feedback=next(f for f in repaired[0]['retry_feedback'].values() if 'previous_candidate' in f)
    assert feedback['errors']==['semantic_review_rejected']
    assert feedback['previous_candidate']['turns'][0]['user'].startswith('原创情境')
    state=json.loads((tmp_path/'built/state.json').read_text())
    retried=next(attempts for attempts in state['attempts'].values() if len(attempts)==2)
    assert retried[0]['candidate']['turns'][0]['user']==retried[1]['candidate']['turns'][0]['user']
