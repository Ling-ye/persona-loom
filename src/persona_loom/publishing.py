"""Explicit LoRA-only publication with versioned branches and remote verification."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from lf_tools.artifacts import file_hash, seal, verify
from persona_data.loom.store import write_json

TOKENIZER_FILES = {"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json",
                   "merges.txt", "tokenizer.model", "added_tokens.json", "chat_template.jinja"}


def package(root, *, prepared_root=None, trained_root=None, selected=None, report=None, acceptance=None, native=None, spec=None):
    selected = selected or json.loads(((trained_root or root) / "selected-model.json").read_text())
    report = report or json.loads((root / "evaluation-report.json").read_text())
    if acceptance is None:
        acceptance = json.loads((root / "user-acceptance.json").read_text()) if (root / "user-acceptance.json").exists() else {"accepted": None}
    destination = root / "release"
    if destination.exists():
        return verify(destination)
    adapter = Path(selected["adapter"])
    stage = root / "release-staging"
    stage.mkdir(exist_ok=True)
    weights = adapter / "adapter_model.safetensors"
    if not weights.is_file():
        raise ValueError("发布要求 safetensors 格式的 LoRA 权重。")
    shutil.copyfile(weights, stage / weights.name)
    config = json.loads((adapter / "adapter_config.json").read_text())
    base = selected["base"]
    config["base_model_name_or_path"] = base["repo_id"] or "LOCAL_BASE_MODEL"
    config["revision"] = base["revision"]
    write_json(stage / "adapter_config.json", config)
    for name in TOKENIZER_FILES:
        src = adapter / name
        if not src.exists():
            src = Path(base["path"]) / name
        if src.is_file():
            if name.endswith(".json"):
                value = json.loads(src.read_text())
                if isinstance(value, dict):
                    value.pop("name_or_path", None)
                    value.pop("_name_or_path", None)
                write_json(stage / name, value)
            else:
                shutil.copyfile(src, stage / name)
    binding = {k: base.get(k) for k in ("repo_id", "revision", "sha256", "files", "template", "model_type")}
    write_json(stage / "base-model.json", binding)
    write_json(stage / "posttrain-binding.json", {"base_sha256": base["sha256"], "base_revision": base["revision"]})
    write_json(stage / "evaluation-summary.json", {"quality_passed": report["quality_passed"],
        "user_accepted": acceptance["accepted"], "gate": report["gate"],
        "results": {s: {"turns": d["deterministic"]["turns"], "empty": d["deterministic"]["empty"],
            "truncated": d["deterministic"]["truncated"], "repeated": d["deterministic"]["repeated"],
            "semantic_passed": d["semantic"]["passed"], "cases": d["semantic"]["cases"]} for s,d in report["results"].items()}})
    spec = spec or json.loads((root / "spec.json").read_text())
    write_json(stage / "training-summary.json", {k:spec[k] for k in ("character","world","language","cutoff_len","epochs","seed","train_count","validation_count","version","parent","dataset") if k in spec})
    if native is None:
        preparation = json.loads(((prepared_root or root) / "preparation.json").read_text())
        import yaml
        native = yaml.safe_load(Path(preparation["native_yaml"]).read_text())
    write_json(stage / "recipe-summary.json", {k: native.get(k) for k in (
        "stage", "finetuning_type", "lora_rank", "lora_alpha", "lora_target", "learning_rate",
        "num_train_epochs", "per_device_train_batch_size", "gradient_accumulation_steps",
        "cutoff_len", "template", "enable_thinking", "quantization_bit", "seed")})
    base_display = base["repo_id"] or "与 base-model.json 中 SHA-256 一致的本地底座目录"
    frontmatter = "---\nlibrary_name: peft\npipeline_tag: text-generation\ntags:\n- lora\n- roleplay\n- persona-loom\n"
    if base["repo_id"]:
        frontmatter += "base_model: " + json.dumps(base["repo_id"]) + "\n"
    card = frontmatter + "---\n\n# " + spec["character"] + " · PersonaLoom LoRA\n\n"
    card += f"底座：{base_display}。版本：{base['revision'] or '本地字节指纹，未验证 Hub revision'}。\n\n"
    card += "本仓库只包含 LoRA。使用空 system、无预设历史；训练由 LLaMA-Factory 执行。\n\n"
    quality_label = {True:"通过",False:"未通过",None:"尚无完整评测"}[report["quality_passed"]]
    acceptance_label = {True:"接受",False:"未接受",None:"尚未记录"}[acceptance["accepted"]]
    card += f"自动质量门槛：{quality_label}。自动评测不等于人工确认人物相似度。\n\n"
    card += f"用户试用接受：{acceptance_label}。\n\n"
    card += "使用 LLaMA-Factory 的 `llamafactory-cli chat chat.yaml` 加载。将 MODEL 替换为上述底座，ADAPTER 替换为此仓库的本地快照目录：\n\n"
    card += f"```yaml\nmodel_name_or_path: MODEL\nadapter_name_or_path: ADAPTER\ntemplate: {base['template']}\nfinetuning_type: lora\nenable_thinking: false\ndefault_system: ''\n```\n\n"
    card += "来源与许可：工具代码许可证不覆盖原作资料或底座模型。本 LoRA 的使用须同时遵守底座及相关资料的条件。原始资料、密钥、优化器和底座权重未包含在发布包中。\n"
    (stage / "README.md").write_text(card, encoding="utf-8")
    metadata = seal(stage, {"kind": "persona_lora_release", "run_id": root.name,
        "base_sha256": base["sha256"], "quality_passed": report["quality_passed"]})
    stage.rename(destination)
    return metadata


def upload(root, specification, *, token=None, api=None):
    from huggingface_hub import HfApi, hf_hub_download
    folder = root / "release"
    manifest = verify(folder)
    api = api or HfApi(token=token)
    receipt_path = root / "publication.json"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if receipt["specification"] != specification.model_dump() or receipt["content_sha256"] != manifest["content_sha256"]:
            raise ValueError("发布回执与当前文件或目标不一致。")
        return receipt
    api.create_repo(specification.repo_id, private=specification.private, repo_type="model", exist_ok=True)
    info = api.model_info(specification.repo_id)
    if info.private != specification.private:
        raise ValueError("目标仓库可见性与确认内容不一致，请更改目标或发布选项。")
    branch = "release-" + specification.version
    branches = {b.name for b in api.list_repo_refs(specification.repo_id).branches}
    intent = root / "publication-intent.json"
    payload = {"specification": specification.model_dump(), "branch": branch, "content_sha256": manifest["content_sha256"]}
    prior = json.loads(intent.read_text()) if intent.exists() else None
    if prior and any(prior.get(k) != v for k, v in payload.items()):
        raise ValueError("已有不同的发布尝试，请使用新的运行版本。")
    if branch in branches and not intent.exists():
        raise ValueError("该发布版本已存在，不会覆盖。")
    if not prior:
        prior = {**payload, "base_revision": info.sha}
        write_json(intent, prior)
    if branch not in branches:
        api.create_branch(specification.repo_id, branch=branch, revision=prior["base_revision"])
    # If a response was lost after upload, accept only the exact same immutable manifest.
    existing = api.list_repo_files(specification.repo_id, revision=branch)
    head = api.model_info(specification.repo_id, revision=branch).sha
    commit = None
    if "manifest.json" in existing:
        remote = hf_hub_download(specification.repo_id, "manifest.json", revision=branch, token=token, force_download=True)
        remote_manifest = json.loads(Path(remote).read_text())
        if remote_manifest != manifest and head != prior["base_revision"]:
            raise ValueError("远端版本已有不同文件；禁止覆盖。")
        if remote_manifest == manifest:
            commit = head
    if commit is None:
        if head != prior["base_revision"]:
            raise ValueError("远端分支在本次发布期间发生变化；禁止覆盖。")
        expected = set(manifest["files"]) | {"manifest.json"}
        result = api.upload_folder(repo_id=specification.repo_id, folder_path=str(folder), revision=branch,
            allow_patterns=sorted(expected), parent_commit=head,
            delete_patterns=sorted(set(existing) - expected - {".gitattributes"}),
            commit_message="Publish PersonaLoom LoRA " + specification.version)
        commit = result.oid
    actual = set(api.list_repo_files(specification.repo_id, revision=commit))
    expected = set(manifest["files"]) | {"manifest.json"}
    if actual - expected - {".gitattributes"} or not expected <= actual:
        raise ValueError("远端文件清单与发布包不一致。")
    for filename in expected:
        remote = hf_hub_download(specification.repo_id, filename, revision=commit, token=token)
        if file_hash(remote) != file_hash(folder / filename):
            raise ValueError("远端文件校验失败：" + filename)
    receipt = {**payload, "commit_sha": commit, "verified": True,
               "url": f"https://huggingface.co/{specification.repo_id}/tree/{commit}"}
    write_json(receipt_path, receipt)
    return receipt
