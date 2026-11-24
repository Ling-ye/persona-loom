"""Native LLaMA-Factory adapter. No custom optimizer or training loop."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import yaml
from lf_tools import artifacts, data, native
from lf_tools.config import Bundle
from lf_tools.models import identify
from persona_data.loom.store import write_json

from .contracts import assets_root, project_root

FACTORY_COMMIT = "100e9a42c6c09f8f7849b70d60f3da445fb2024b"
TEMPLATES = {"qwen3_5": "qwen3_5", "qwen3_5_text": "qwen3_5", "qwen3": "qwen3", "qwen2": "qwen"}


def resolve_factory(spec):
    root = Path(spec.factory_root or os.environ.get("LLAMA_FACTORY_ROOT", str(project_root().parent / "llama-factory"))).expanduser().resolve()
    # Resolving the venv symlink would select /usr/bin/python and lose its packages.
    python = Path(spec.training_python or root / ".venv/bin/python").expanduser().absolute()
    if not python.is_file() or not (root / "src/llamafactory").is_dir():
        raise ValueError("缺少 LLaMA-Factory 训练环境，请运行 scripts/install.sh --training 或在高级设置指定路径。")
    # An existing fork may add project helpers. Its actual engine must equal the pinned upstream tree.
    subprocess.run(["git", "-C", str(root), "diff", "--quiet", FACTORY_COMMIT, "--", "src/llamafactory"], check=True)
    untracked = subprocess.check_output(["git", "-C", str(root), "ls-files", "--others", "--exclude-standard", "src/llamafactory"], text=True)
    if untracked.strip():
        raise ValueError("Factory 引擎包含未登记代码，请使用固定依赖版本。")
    return root, python


def environment(factory):
    env = os.environ.copy()
    for key in ("OPENAI_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        env.pop(key, None)
    env["PYTHONPATH"] = os.pathsep.join([str(project_root() / "src"), str(project_root() / "tool/src"), str(factory / "src")])
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               WANDB_DISABLED="true", PERSONA_LOOM_PROCESS_GROUP="1")
    return env


def local_origin(identity):
    """Identify Hub provenance only if the recorded snapshot lists the exact local weight hashes."""
    from lf_tools.artifacts import file_hash
    manifest = Path(identity["path"]) / "download-manifest.json"
    if not manifest.is_file() or file_hash(manifest)!=identity["files"].get(manifest.name):
        return None,None
    receipt = json.loads(manifest.read_text())
    pinned = receipt.get("revision","")
    weights = {r["rfilename"]:r["lfs"]["sha256"] for r in receipt.get("files",[])
               if r.get("lfs") and r["rfilename"].endswith((".safetensors",".bin"))}
    actual = {k:v for k,v in identity["files"].items() if k.endswith((".safetensors",".bin"))}
    if receipt.get("status")=="complete" and len(pinned)==40 and weights and weights==actual:
        return receipt.get("repo_id"),pinned
    return None,None


def resolve_model(root, spec):
    destination = root / "model.json"
    if destination.exists():
        return json.loads(destination.read_text())
    local = Path(spec.model).expanduser()
    repo_id, revision = None, None
    if local.is_dir():
        path = local.resolve()
    else:
        from huggingface_hub import HfApi, snapshot_download
        repo_id = spec.model
        info = HfApi().model_info(repo_id, revision=spec.revision)
        revision = info.sha
        path = Path(snapshot_download(repo_id=repo_id, revision=revision,
            cache_dir=str(assets_root() / "models/hub")))
    identity = identify(path)
    if repo_id is None:
        repo_id, revision = local_origin(identity)
    config = json.loads((path / "config.json").read_text())
    template = spec.template or TEMPLATES.get(config.get("model_type"), "")
    if not template:
        raise ValueError("无法确定聊天模板，请在高级设置填写兼容的 Factory template。")
    # Local snapshots often carry the exact Hub revision in their directory name.
    if not revision and path.parent.name == "snapshots" and len(path.name) == 40:
        revision = path.name
    result = {**identity, "repo_id": repo_id, "revision": revision, "template": template,
              "local_origin": local.is_dir(), "model_type": config.get("model_type")}
    write_json(destination, result)
    return result


def hardware(root, python, factory):
    code = ("import json,torch,shutil,os; print(json.dumps({'cuda':torch.cuda.is_available(),"
        "'gpus':[{'name':torch.cuda.get_device_name(i),'total':torch.cuda.get_device_properties(i).total_memory,"
        "'free':torch.cuda.mem_get_info(i)[0]} for i in range(torch.cuda.device_count())],"
        "'bf16':torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False,"
        "'ram_available':os.sysconf('SC_AVPHYS_PAGES')*os.sysconf('SC_PAGE_SIZE'),"
        "'disk_free':shutil.disk_usage('.').free}))")
    result = subprocess.run([str(python), "-c", code], cwd=root, env=environment(factory), capture_output=True, text=True, check=True)
    value = json.loads(result.stdout.strip().splitlines()[-1])
    write_json(root / "hardware.json", value)
    if not value["cuda"]:
        raise ValueError("没有可用 NVIDIA CUDA 设备。")
    return value


def write_yaml(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, allow_unicode=True, sort_keys=False), encoding="utf-8")


def bundle_configs(root, spec, model, factory, python, gpu, quantized=False):
    folder = root / ("config-qlora" if quantized else "config-lora")
    folder.mkdir(parents=True, exist_ok=True)
    write_yaml(folder / "runtime.yaml", {"factory_root": str(factory), "training_python": str(python),
        "factory_commit": subprocess.check_output(["git", "-C", str(factory), "rev-parse", "HEAD"], text=True).strip(),
        "gpu_lock": str(assets_root() / "artifacts/gpu.lock"), "tracking": "none"})
    write_yaml(folder / "data.yaml", {"name": root.name, "stage": "sft", "input_policy": "no_identity_v1",
        "targets": {"train": spec.train_count, "validation": spec.validation_count},
        "sources": [{"path": str(root / "records.jsonl"), "format": "messages", "kind": "synthetic"}]})
    write_yaml(folder / "evaluation.yaml", {"name": root.name, "cases": str(root / "evaluation/heldout.jsonl"),
        "purpose": "heldout", "system_mode": "empty", "temperature": 0, "max_new_tokens": 384,
        "expected_cases": spec.eval_cases_per_split})
    cfg = {"model_name_or_path": model["path"], "template": model["template"], "stage": "sft",
        "do_train": True, "do_eval": True, "finetuning_type": "lora", "lora_rank": spec.lora_rank, "lora_alpha": spec.lora_alpha,
        "lora_dropout": 0.05, "lora_target": "all", "enable_thinking": False, "cutoff_len": spec.cutoff_len,
        "dataset": "train", "eval_dataset": "validation", "train_on_prompt": False, "packing": False,
        "bf16": gpu["bf16"], "fp16": not gpu["bf16"], "flash_attn": "sdpa", "gradient_checkpointing": True,
        "per_device_train_batch_size": 1, "per_device_eval_batch_size": 1, "gradient_accumulation_steps": spec.effective_batch,
        "learning_rate": spec.learning_rate, "num_train_epochs": spec.epochs, "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.05, "optim": "adamw_torch", "seed": spec.seed, "data_seed": spec.seed,
        "logging_steps": 1, "logging_nan_inf_filter": False, "report_to": "none", "save_strategy": "epoch",
        "eval_strategy": "epoch", "save_total_limit": 2, "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss", "greater_is_better": False,
        "output_dir": str(root / "training/adapter"), "dataloader_num_workers": 0,
        "preprocessing_num_workers": 1, "plot_loss": False}
    ticket = root / "branch-intent.json"
    if ticket.is_file() and (parent := json.loads(ticket.read_text()).get("parent")):
        adapter = Path(parent["adapter"])
        from .catalog import adapter_files
        if adapter_files(adapter) != parent["files"]:
            raise ValueError("父 LoRA 内容已改变。")
        inherited = json.loads((adapter/"adapter_config.json").read_text())
        cfg.update(adapter_name_or_path=str(adapter),create_new_adapter=False,
                   lora_rank=inherited["r"],lora_alpha=inherited["lora_alpha"])
    if model["model_type"] in {"qwen3_5", "qwen3_5_text"}:
        cfg.update(freeze_vision_tower=True, freeze_multi_modal_projector=True)
    if quantized:
        cfg.update(quantization_bit=4, quantization_method="bnb")
    write_yaml(folder / "native.yaml", cfg)
    write_yaml(folder / "experiment.yaml", {"name": root.name, "workspace": str(root),
        "runtime": "runtime.yaml", "data": "data.yaml", "training": "native.yaml", "evaluation": "evaluation.yaml"})
    return Bundle(folder / "experiment.yaml")


def prepare(root, spec):
    selection = root / "preparation.json"
    if selection.exists():
        value = json.loads(selection.read_text())
        artifacts.verify(value["prepared"])
        artifacts.verify(value["checked"])
        return value
    factory, python = resolve_factory(spec)
    model = resolve_model(root, spec)
    if identify(model["path"])["sha256"] != model["sha256"]:
        raise ValueError("模型内容已变化，请新建运行。")
    gpu = hardware(root, python, factory)
    attempts = []
    for quantized in (False, True):
        name = "qlora" if quantized else "lora"
        if not quantized:
            weights = sum((Path(model["path"]) / f).stat().st_size for f in model["files"]
                          if f.endswith((".safetensors",".bin")))
            if weights > gpu["gpus"][0]["total"]:
                attempts.append({"method":name,"passed":False,"reason":"base_weights_exceed_physical_vram",
                                 "weights_bytes":weights,"vram_bytes":gpu["gpus"][0]["total"]})
                continue
        bundle = bundle_configs(root, spec, model, factory, python, gpu, quantized)
        dataset = root / "dataset"
        if not dataset.exists():
            data.build(bundle, dataset)
        else:
            artifacts.verify(dataset)
        # Freeze Factory protocol receipts before any training receipt is created.
        from lf_tools.config import Evaluation
        from lf_tools.evaluation import freeze
        for split in ("development", "heldout"):
            cases = root / "evaluation" / f"{split}.jsonl"
            protocol = root / f"protocol-{split}"
            if not cases.exists():
                continue
            if protocol.exists():
                artifacts.verify(protocol)
                continue
            bundle.evaluation = Evaluation(name=root.name + "-" + split, cases=cases,
                purpose=split, system_mode="empty", max_new_tokens=384, temperature=0,
                expected_cases=sum(1 for line in cases.read_text().splitlines() if line.strip()), seed=spec.seed)
            freeze(bundle, protocol, dataset=dataset)
        # Keep failed attempts; choose a fresh directory when retrying interrupted preparation.
        index = len(list(root.glob(f"prepared-{name}-*")))
        prepared = root / f"prepared-{name}-{index}"
        checked = root / f"preflight-{name}-{index}"
        native.prepare(bundle, dataset, prepared)
        try:
            native.preflight(bundle, prepared, checked)
        except Exception:
            log = (checked / "preflight.log").read_text(errors="replace") if (checked / "preflight.log").exists() else ""
            memory_error = "out of memory" in log.lower() or "physical VRAM" in log or "MemoryError" in log
            attempts.append({"method": name, "passed": False, "log": str(checked / "preflight.log")})
            write_json(root / "preflight-attempts.json", attempts)
            if memory_error and not quantized:
                continue
            raise
        measured = artifacts.read_json(checked / "preflight-result.json")
        # Also reserve room for the host/other processes, instead of comparing allocated memory only.
        budget = min(gpu["gpus"][0]["total"] * .90, gpu["gpus"][0]["free"] * .95)
        if measured["peak_memory_reserved_bytes"] > budget:
            attempts.append({"method": name, "passed": False, "reason": "insufficient_free_memory_headroom"})
            if not quantized:
                continue
            raise ValueError("预检显存余量不足，请关闭占用显卡的程序后恢复；不会截断样本。")
        value = {"method": name, "prepared": str(prepared), "checked": str(checked),
            "bundle": str(bundle.path), "hardware": gpu, "measurements": measured, "attempts": attempts,
            "native_yaml": str(prepared / "train.yaml")}
        write_json(selection, value)
        return value
    raise ValueError("LoRA 与 QLoRA 均未通过预检。")


def train(root, spec, *, prepared_root=None):
    selection = json.loads(((prepared_root or root) / "preparation.json").read_text())
    bundle = Bundle(selection["bundle"])
    prepared, checked, run = Path(selection["prepared"]), Path(selection["checked"]), root / "training"
    artifacts.verify(prepared)
    artifacts.verify(checked)
    if (root / "selected-model.json").exists():
        artifacts.verify(run)
        return json.loads((root / "selected-model.json").read_text())
    resume_override = None
    if not run.exists():
        native.start_receipt(prepared, checked, output=run)
    elif not (run / "manifest.json").exists():
        checkpoints = sorted((run / "adapter").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]), reverse=True)
        complete = [p for p in checkpoints if all((p / n).exists() for n in ("trainer_state.json", "optimizer.pt", "scheduler.pt"))
                    and list(p.glob("rng_state*.pth"))]
        if not complete:
            raise ValueError("未找到完整断点。请从此配置创建新运行重新训练；不会覆盖已有产物。")
        resume_override = native.check_resume(run, complete[0])["native_override"]
    if not (run / "manifest.json").exists():
        command = [str(bundle.runtime.training_python.parent / "llamafactory-cli"), "train", str(prepared / "train.yaml")]
        recorded_output = artifacts.read_json(prepared / "request.json")["config"]["output_dir"]
        if Path(recorded_output) != run / "adapter":
            command.append("output_dir=" + str(run / "adapter"))
        if resume_override:
            command.append(resume_override)
        with artifacts.gpu_lock(bundle.runtime.gpu_lock), (root / "training.log").open("a") as log:
            process = subprocess.Popen(command, cwd=bundle.runtime.factory_root,
                env=environment(bundle.runtime.factory_root), stdout=log, stderr=subprocess.STDOUT,
                pass_fds=(artifacts._GPU_LOCK_FD,))
            try:
                if process.wait():
                    raise RuntimeError("Factory 训练失败，详见 training.log；可从完整断点恢复。")
            except BaseException:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise
        native.finish_receipt(run)
    state = artifacts.read_json(run / "adapter/trainer_state.json")
    best = state.get("best_model_checkpoint")
    if not best:
        raise ValueError("训练没有提供按验证损失选择的检查点。")
    best = Path(best).resolve()
    if not best.is_relative_to(run / "adapter") or not best.is_dir():
        raise ValueError("最佳检查点不在本次运行中。")
    reload_path = root / "reload"
    if not (reload_path / "manifest.json").exists():
        # Interrupted reload attempts remain available for diagnosis.
        if reload_path.exists():
            reload_path.rename(root / f"reload-interrupted-{len(list(root.glob('reload-interrupted-*')))}")
        native.verify_reload(bundle, reload_path, adapter=best)
    else:
        artifacts.verify(reload_path)
    value = {"adapter": str(best), "best_eval_loss": state.get("best_metric"),
        "global_step": state["global_step"], "selection": "minimum_validation_loss",
        "base": json.loads(((prepared_root or root) / "model.json").read_text()), "execution_completed": True,
        "quality_passed": None, "user_accepted": False}
    write_json(root / "selected-model.json", value)
    return value
