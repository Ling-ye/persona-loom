import json
from pathlib import Path
from types import SimpleNamespace

from persona_loom import training
from persona_loom.contracts import RunSpec


def test_native_training_config_and_separate_assets(tmp_path,monkeypatch):
    monkeypatch.setattr(training.subprocess,"check_output",lambda *a,**k:"a"*40)
    monkeypatch.setattr(training,"assets_root",lambda:tmp_path/"assets")
    spec = RunSpec(character="A",model="base",teacher_model="teacher",search_model="search")
    model = {"path":str(tmp_path/"model"),"template":"qwen3_5","model_type":"qwen3_5"}
    bundle = training.bundle_configs(tmp_path/"run",spec,model,tmp_path/"factory",tmp_path/"python",{"bf16":True})
    assert bundle.native["stage"] == "sft"
    assert bundle.native["eval_dataset"] == "validation"
    assert bundle.native["load_best_model_at_end"]
    assert bundle.native["metric_for_best_model"] == "eval_loss"
    assert bundle.native["save_strategy"] == bundle.native["eval_strategy"] == "epoch"
    assert bundle.native["cutoff_len"] == 4096
    assert bundle.runtime.gpu_lock == tmp_path/"assets/artifacts/gpu.lock"
    assert bundle.data.input_policy == "no_identity_v1"
    q = training.bundle_configs(tmp_path/"run",spec,model,tmp_path/"factory",tmp_path/"python",{"bf16":True},True)
    assert q.native["quantization_bit"] == 4
    assert "adapter_name_or_path" not in q.native


def test_gpu_environment_drops_cloud_secrets(tmp_path,monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY","secret")
    monkeypatch.setenv("HF_TOKEN","hf-secret")
    env = training.environment(tmp_path)
    assert "OPENAI_API_KEY" not in env and "HF_TOKEN" not in env
    assert env["HF_HUB_OFFLINE"] == "1"
