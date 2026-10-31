"""Formal Amiya SFT and frozen A/B/C queue. Never uses preflight weights."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse, datetime, json, os, subprocess, sys, threading, traceback, hashlib
import yaml
from lf_tools import native
from lf_tools.config import Bundle
from lf_tools.evaluation import evaluate
from lf_tools.artifacts import verify
from persona_data.loom.store import Store, write_json, file_hash
from persona_data.loom.pilot_diagnostic import verify_bundle
from persona_data.loom.contracts import Recipe
from persona_data.loom.cli import teacher_at
from persona_data.loom.efficiency import configure
from persona_data.loom.character_scoring import score_run
from persona_data.loom.character_comparison import compare_groups, prepare_model_review

W=Path('/home/lingye/projects/llm-training/persona-loom/workspace')
ROOT=W/'amiya-v14-r6-sft-eval-20261031-r2'
FACTORY=W/'amiya-ep08-prod-v14-r6-engine/llama-factory'
DELIVERY=W/'amiya-ep08-prod-v14-r6-delivery-v5'
PLAN=json.loads((ROOT/'plan.json').read_text())
RUN=Path(PLAN['training_run'])
STORE=ROOT/'scoring-store'
TEACHER=W/'amiya-ep08-prod-v14-r6-engine/persona-loom/tool/configs/amiya-ep08-prod-v14-r6.teacher.yaml'
RAW_RECIPE=yaml.safe_load((W/'amiya-ep08-prod-v14-r6-engine/persona-loom/tool/configs/amiya-ep08-prod-v14-r6.recipe.yaml').read_text())
RAW_RECIPE['id']='amiya-ep08-v14-r6-model-evaluation-v1'
RECIPE=Recipe.model_validate(RAW_RECIPE)
LOCK=threading.RLock()
STATE=json.loads((ROOT/'status.json').read_text())
ENV={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def status(**fields):
    with LOCK:
        fields.setdefault('runner_pid',os.getpid())
        STATE.update(fields,updated_at=now())
        write_json(ROOT/'status.json',STATE)
        print(json.dumps({'at':STATE['updated_at'],**fields},ensure_ascii=False),flush=True)
def control():
    p=ROOT/'control.json'
    if p.exists() and json.loads(p.read_text()).get('stop_requested'):
        raise RuntimeError('User stop requested; resume retains completed artifacts')
def verify_inputs():
    m=json.loads((ROOT/'protocol-manifest.json').read_text())
    assert all(file_hash(ROOT/name)==v for name,v in m['files'].items())
    upload=json.loads((ROOT/'upload-before-training.json').read_text())
    assert upload['verified'] and upload['private_repository'] and upload['commit']
    ready=json.loads((DELIVERY/'ready/receipt.json').read_text())
    assert ready['status']=='ready_for_training'
    for rel,value in ready['artifacts'].items():
        assert file_hash(DELIVERY/rel/'manifest.json')==value
    assert not json.loads((DELIVERY/'factory-prepare-01/request.json').read_text())['config'].get('adapter_name_or_path')
def prepare_scoring_store():
    if (ROOT/'scoring-store-binding.json').exists():
        return
    assert not STORE.exists()
    with Store(W/'amiya-ep08-prod-v14-r6-store',read_only=True) as source,Store(STORE) as target:
        source.connection.backup(target.connection)
    write_json(ROOT/'scoring-store-binding.json',{'kind':'isolated_model_evaluation_store','source_generation':'amiya-ep08-prod-v14-r6','recipe_sha256':hashlib.sha256(json.dumps(RECIPE.model_dump(mode='json'),sort_keys=True).encode()).hexdigest(),'fresh_physical_request_ledger':True,'source_production_store_unchanged':True,'total_call_cap':1500,'total_input_token_cap':25000000,'max_teacher_concurrency':3,'model_human_review_authorized':False})
def train(resume):
    if (RUN/'manifest.json').exists():
        assert verify(RUN)['kind']=='training'
        status(training_started=True,training_complete=True)
        return
    control()
    bundle=Bundle(DELIVERY/'experiments/sft.yaml')
    args=[str(FACTORY/'.venv/bin/python'),str(FACTORY/'.venv/bin/llamafactory-cli'),'train',str(DELIVERY/'factory-prepare-01/train.yaml')]
    if RUN.exists():
        if not resume: raise RuntimeError('Training directory already exists; inspect before explicit resume')
        checkpoints=sorted((RUN/'adapter').glob('checkpoint-*'),key=lambda p:int(p.name.split('-')[-1]))
        if not checkpoints: raise RuntimeError('No complete checkpoint; refusing silent restart')
        native.check_resume(RUN,checkpoints[-1])
        args.append('resume_from_checkpoint='+str(checkpoints[-1]))
    with native.gpu_lock(bundle.runtime.gpu_lock):
        if not RUN.exists():
            actual=native.start_receipt(DELIVERY/'factory-prepare-01',DELIVERY/'factory-preflight-01')
            assert Path(actual)==RUN
        status(stage='formal_training',training_started=True,training_complete=False,training_run=str(RUN))
        with (ROOT/'formal-training.log').open('a') as log:
            child=subprocess.Popen(args,cwd=FACTORY,env=ENV,stdout=log,stderr=subprocess.STDOUT)
            status(training_pid=child.pid)
            rc=child.wait()
        status(training_pid=None,training_exit_code=rc)
        if rc: raise RuntimeError('Formal training failed; original output preserved')
        native.finish_receipt(RUN)
    state=json.loads((RUN/'adapter/trainer_state.json').read_text())
    assert state['global_step']>1 and float(state['epoch'])==2.0
    status(training_complete=True,training_steps=state['global_step'],training_manifest_sha256=file_hash(RUN/'manifest.json'))
def grade(job):
    output=ROOT/'scores'/job['id']
    if (output/'manifest.json').exists():
        verify_bundle(output)
        return {'id':job['id'],'status':'complete'}
    with Store(STORE) as store:
        teacher=teacher_at(store,TEACHER)
        teacher.prompt_profile=RECIPE.optimization.prompt_profile
        configure(teacher,RECIPE,phase='expansion')
        score_run(store,teacher,job['suite'],job['output'],output,section=job['section'],group=job['group'])
    return {'id':job['id'],'status':'complete'}
def report_futures(futures,wait=False):
    for key,f in list(futures.items()):
        if key in STATE.get('graded_evaluations',[]) or key in STATE.get('grading_failures',{}): continue
        if not wait and not f.done():continue
        try:
            result=f.result()
            status(graded_evaluations=STATE.get('graded_evaluations',[])+[key])
        except Exception as exc:
            failed=dict(STATE.get('grading_failures',{}));failed[key]={'type':type(exc).__name__,'message':str(exc)}
            status(grading_failures=failed)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    verify_inputs();prepare_scoring_store()
    (ROOT/'evaluations').mkdir(exist_ok=True);(ROOT/'scores').mkdir(exist_ok=True);(ROOT/'comparisons').mkdir(exist_ok=True);(ROOT/'human-review').mkdir(exist_ok=True)
    status(stage='starting',training_authorized=True,remote_upload_verified=True)
    train(args.resume)
    futures={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for job in PLAN['jobs']:
            control();report_futures(futures)
            out=Path(job['output'])
            if (out/'manifest.json').exists():
                verify(out)
            else:
                status(stage='evaluation',active_evaluation=job['id'],expected_cases=job['cases'],expected_turns=job['turns'])
                evaluate(Bundle(job['config']),job['protocol'],out,adapter=RUN/'adapter' if job['group']=='C' else None,resume=out.exists())
            complete=list(STATE.get('completed_evaluations',[]))
            if job['id'] not in complete:complete.append(job['id'])
            status(completed_evaluations=complete,active_evaluation=None)
            futures[job['id']]=pool.submit(grade,job)
            if job['group']=='B' and job['section']=='primary':
                output=ROOT/'human-review'/job['purpose']
                if not output.exists():
                    prepare_model_review(job['suite'],ROOT/'evaluations'/('C-'+job['purpose']+'-primary'),out,output)
        status(stage='semantic_scoring',active_evaluation=None)
        report_futures(futures,wait=True)
    for purpose in ['development','heldout']:
        score_paths=[ROOT/'scores'/f'{g}-{purpose}-{s}' for g in ['A','B','C'] for s in ['primary','boundary','regression']]
        if all((p/'manifest.json').exists() for p in score_paths):
            output=ROOT/'comparisons'/purpose
            if not output.exists():compare_groups(score_paths,output)
    failures=STATE.get('grading_failures',{})
    status(stage='automatic_evaluation_complete' if not failures else 'evaluation_complete_with_grading_failures',human_review_pending=True,model_accepted=False,runner_pid=None,finished_at=now())
if __name__=='__main__':
    try:main()
    except BaseException as exc:
        status(stage='stopped_with_error',error={'type':type(exc).__name__,'message':str(exc)},runner_pid=None)
        traceback.print_exc()
        raise
