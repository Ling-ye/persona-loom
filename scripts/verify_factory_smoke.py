"""Real local Factory smoke. Synthetic engineering fixtures are NOT persona quality evidence."""
import json
import sys
from pathlib import Path

from persona_data.loom.contracts import AgentContext
from persona_data.loom.store import write_json, write_rows
from persona_loom.contracts import RunSpec, project_root
from persona_loom.training import prepare, train
from lf_tools.config import Bundle
from lf_tools.evaluation import freeze, evaluate

root = Path(sys.argv[1]).resolve()
root.mkdir(parents=True, exist_ok=True)
spec = RunSpec(character="工程烟测", world="验证用虚构场景", model=str(project_root().parent / "llm-training-assets/models/Qwen3.5-4B"),
    teacher_model="not-used-offline-smoke", search_model="not-used-offline-smoke", sources=[str(root)],
    supplement_web=False, train_count=2, validation_count=1, pilot_count=1, cutoff_len=256, epochs=1,
    eval_cases_per_split=2)
write_json(root / "spec.json",spec)
examples = [("train","青铜盒子里放了三颗蓝色石头。记住这些。","记住了，青铜盒子里有三颗蓝色石头。"),
            ("train","替我给森林图书馆写一句开门公告。","森林图书馆开门了，欢迎来寻找今天的新故事。"),
            ("validation","我今天学会了做橘子果酱。","听起来很开心，你最喜欢哪一步呢？")]
records = [{"id":f"fixture-{i}","split":split,"messages":[{"role":"user","content":u},{"role":"assistant","content":a}],
    "group_id":f"fixture-{i}","review":{"accepted":True,"reason":"Engineering fixture only"},
    "input_policy":"no_identity_v1","student_system_mode":"empty","student_context":AgentContext().model_dump(mode="json")}
    for i,(split,u,a) in enumerate(examples)]
write_rows(root/"records.jsonl",records)
cases = [{"id":"test-1","users":["如果有四只鸟飞来，又离开一只，还剩几只？"],"category":"general","input_policy":"no_identity_v1"},
         {"id":"test-2","users":["给一只爱打盹的猫起个名字。"],"category":"general","input_policy":"no_identity_v1"}]
write_rows(root/"evaluation/heldout.jsonl",cases)
prep = prepare(root,spec)
print(json.dumps({"preflight":prep["method"]}),flush=True)
selection = train(root,spec)
print(json.dumps({"trained":selection["global_step"],"adapter":selection["adapter"]}),flush=True)
bundle = Bundle(prep["bundle"])
protocol = root/"protocol-heldout"
output = root/"evaluation-result"
if not (output/"manifest.json").exists():
    evaluate(bundle,protocol,output,adapter=selection["adapter"],resume=output.exists())
write_json(root/"verification.json",{"real_factory":True,"real_gpu":True,"base":"Qwen3.5-4B",
    "native_sft":True,"reload":True,"inference":True,"semantic_persona_validation":False,
    "openai_api_used":False,"fixture":"three synthetic engineering dialogues"})
print("Factory train/reload/inference smoke completed; no persona quality claim.",flush=True)
