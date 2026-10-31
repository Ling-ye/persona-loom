from pathlib import Path
import json,copy,datetime,hashlib,yaml
from lf_tools.config import Bundle
from lf_tools.evaluation import freeze
from lf_tools.artifacts import verify
from persona_data.loom.identity_evaluation import verify_suite
from persona_data.loom.store import file_hash,write_json,write_rows,read_rows
w=Path('/home/lingye/projects/llm-training/persona-loom/workspace');delivery=w/'amiya-ep08-prod-v14-r6-delivery-v5';original=w/'amiya-ep08-prod-v14-r6/evaluation';root=w/'amiya-v14-r6-sft-eval-20261031-r2'
assert not root.exists();root.mkdir();(root/'protocols').mkdir();(root/'suites').mkdir();(root/'configs').mkdir()
training=read_rows(delivery/'factory-import-01/records.jsonl');trained={e for r in training if r['split']=='train' for e in r.get('evidence_ids',[])}
records=read_rows(w/'amiya-prod-v14-r6-generation-result/dialogues.jsonl');asserted={e for r in records if r['plan']['split']=='train' for a in r['annotations'] for claim in a['public_claims'] for e in claim['evidence_ids']}
changes=[]
for side in ['development','heldout']:
 src=original/side;verify_suite(src);out=root/'suites'/side;out.mkdir();manifest=json.loads((src/'manifest.json').read_text())
 for name in manifest['files']:
  target=out/name;target.parent.mkdir(parents=True,exist_ok=True)
  if name in ['cases.jsonl','boundary-cases.jsonl','regression.jsonl','context-cases.jsonl']:
   rows=read_rows(src/name);new=copy.deepcopy(rows)
   for row in new:
    refs=set(row.get('evidence_ids',[]));old=row.get('knowledge_status')
    if refs and row.get('sessions') and old in ['known_fact_new_context','unseen_fact']:
     fresh='known_fact_new_context' if refs<=asserted else 'unseen_fact' if not refs&trained else 'unverified_exposure'
     if fresh!=old:changes.append({'purpose':side,'id':row['id'],'file':name,'from':old,'to':fresh,'training_evidence_matches':sorted(refs&trained),'training_asserted_matches':sorted(refs&asserted)});row['knowledge_status']=fresh
   for a,b in zip(rows,new):assert {k:v for k,v in a.items() if k!='knowledge_status'}=={k:v for k,v in b.items() if k!='knowledge_status'}
   write_rows(target,new)
  else:target.write_bytes((src/name).read_bytes())
 manifest.update(exposure_revision='actual-training-claims-v1',parent_suite_manifest_sha256=file_hash(src/'manifest.json'),training_release_manifest_sha256=file_hash(delivery/'release/manifest.json'),exposure_bound_before_formal_training=True,questions_and_checks_unchanged=True)
 if side=='heldout':manifest.update(counterpart=str(root/'suites/development'),counterpart_sha256=file_hash(root/'suites/development/manifest.json'))
 manifest['files']={str(p.relative_to(out)):file_hash(p) for p in out.rglob('*') if p.is_file()};write_json(out/'manifest.json',manifest);verify_suite(out)
proof={'kind':'evaluation_exposure_binding_v1','changed_metadata_only':True,'unchanged_fields':'All fields except knowledge_status; no question/check/prompt/evidence/session change','training_record_evidence_count':len(trained),'training_public_claim_evidence_count':len(asserted),'changes':changes,'release_manifest_sha256':file_hash(delivery/'release/manifest.json'),'records_sha256':file_hash(w/'amiya-prod-v14-r6-generation-result/dialogues.jsonl'),'note':'Evidence supplied to teacher alone is not proof student saw the fact. Unverified exposure stays outside learned/unseen fact accuracy denominators.'};write_json(root/'exposure-binding.json',proof)
jobs=[]
for purpose in ['development','heldout']:
 for group in ['C','A','B']:
  for section,file in [('primary','cases.jsonl'),('boundary','boundary-cases.jsonl'),('regression','regression.jsonl')]:
   key=f'{group}-{purpose}-{section}';config=root/'configs'/(key+'.yaml');ev=yaml.safe_load((delivery/'experiments'/(key+'.evaluation.yaml')).read_text());ev['cases']=str(root/'suites'/purpose/file);evpath=root/'configs'/(key+'.evaluation.yaml');evpath.write_text(yaml.safe_dump(ev,allow_unicode=True,sort_keys=False))
   b=yaml.safe_load((delivery/'experiments'/(key+'.yaml')).read_text())
   for k in ['runtime','data','training','character']:b[k]=str(delivery/'experiments'/b[k])
   b['evaluation']=str(evpath);config.write_text(yaml.safe_dump(b,allow_unicode=True,sort_keys=False));out=root/'protocols'/key;freeze(Bundle(config),out,delivery/'factory-import-01');verify(out)
   cases=read_rows(out/'cases.jsonl');protocol=json.loads((out/'protocol.json').read_text());assert bool(protocol['system'])==(group=='B')
   jobs.append({'id':key,'group':group,'purpose':purpose,'section':section,'config':str(config),'protocol':str(out),'suite':str(root/'suites'/purpose),'output':str(root/'evaluations'/key),'cases':len(cases),'turns':sum(len(c['users']) for c in cases),'system_mode':ev['system_mode']})
plan={'kind':'amiya_sft_abc_execution_v1','authorized_by':'先将现有成果上传远端，然后开始正式训练及空提示对照评测','created_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'delivery':str(delivery),'training_run':'/home/lingye/projects/llm-training/llm-training-assets/artifacts/runs/amiya-ep08-prod-v14-r6','training_prepared':str(delivery/'factory-prepare-01'),'preflight':str(delivery/'factory-preflight-01'),'base':'Qwen3.5-4B','epochs':2,'checkpoint_policy':'Final adapter after exactly2epochs; no heldout checkpoint selection','groups':{'A':'clean base,empty system','B':'same clean base,full Amiya card','C':'Amiya LoRA,empty system'},'jobs':jobs,'total_cases':sum(x['cases'] for x in jobs),'total_turns':sum(x['turns'] for x in jobs),'human_blind_review':'Prepare40pairs and8long dialogues; no agent substitution for human acceptance','remote_before_training_required':True};write_json(root/'plan.json',plan);write_json(root/'status.json',{'stage':'protocols_frozen','training_started':False,'completed_evaluations':[]})
write_json(root/'protocol-manifest.json',{'kind':'amiya_execution_protocols_v1','files':{str(p.relative_to(root)):file_hash(p) for p in root.rglob('*') if p.is_file() and p.name!='status.json'}})
write_json(w/'amiya-v14-r6-sft-eval-20261031/status.json',{'stage':'superseded_before_training','error':'Original exposure tags assumed source pool equaled actual training exposure','replacement':str(root),'training_started':False})
print(json.dumps({'root':str(root),'protocols':len(jobs),'cases':plan['total_cases'],'turns':plan['total_turns'],'metadata_changes':len(changes),'training_started':False},ensure_ascii=False))
