import json
import subprocess
from pathlib import Path
import pytest
from pydantic import BaseModel
from persona_data.generator import CodexCLI
from persona_data.models import AdapterError, Generation
from persona_data.curriculum import retry_budget_used

class Result(BaseModel):
    answer: str

def teacher(tmp_path, retries):
    return CodexCLI(Generation(command='codex',reasoning_effort='high',capacity_retries=retries,
        capacity_retry_delay_seconds=0),tmp_path/'cache')

def test_capacity_retry_keeps_exact_request_and_caches_only_success(tmp_path,monkeypatch):
    calls=[]
    def run(command,**kwargs):
        calls.append((command,kwargs['input']))
        if len(calls)==1:
            return subprocess.CompletedProcess(command,1,stdout='Selected model is at capacity. Please try a different model.',stderr='')
        Path(command[command.index('-o')+1]).write_text(json.dumps({'answer':'Reviewed actual draft'}),encoding='utf-8')
        return subprocess.CompletedProcess(command,0,stdout='',stderr='')
    monkeypatch.setattr('persona_data.generator.subprocess.run',run)
    monkeypatch.setattr('persona_data.generator.time.sleep',lambda _:None)
    t=teacher(tmp_path,2);assert t.generate('same evidence',Result).answer=='Reviewed actual draft'
    assert len(calls)==2 and calls[0]==calls[1]
    assert t.generate('same evidence',Result).answer=='Reviewed actual draft' and len(calls)==2
    assert len(list((t.workspace/'teacher').glob('*.json')))==1
    assert len((t.workspace/'teacher_retries.jsonl').read_text().splitlines())==1

@pytest.mark.parametrize('retries,message,expected',[(0,'Selected model is at capacity.',1),
    (2,'Selected model is at capacity.',3),(2,'Authentication failed',1)])
def test_bounded_retry_never_falls_back_or_retries_auth(tmp_path,monkeypatch,retries,message,expected):
    calls=[]
    def run(command,**kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command,1,stdout=message,stderr='')
    monkeypatch.setattr('persona_data.generator.subprocess.run',run)
    monkeypatch.setattr('persona_data.generator.time.sleep',lambda _:None)
    t=teacher(tmp_path,retries)
    with pytest.raises(AdapterError):t.generate('source',Result)
    assert len(calls)==expected and all(c[c.index('-m')+1]=='gpt-6.1-sol' for c in calls)
    assert not list(t.workspace.glob('teacher/*.json'))

def test_explicit_repair_budget_preserves_actual_past_rejections():
    history=[{'status':'rejected','number':n} for n in range(1,7)]
    assert retry_budget_used(history)==6 and retry_budget_used(history,1)==0
    history.append({'status':'rejected','number':7,'budget_epoch':1})
    history.append({'status':'interrupted','number':8,'budget_epoch':1})
    assert retry_budget_used(history,1)==1
    assert all(a['status']=='rejected' for a in history[:6])
