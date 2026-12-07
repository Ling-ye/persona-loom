"""Archive a registered LoRA and both training splits in separate private Hub repositories."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from lf_tools import artifacts
from persona_data.loom.store import file_hash, write_json

from .catalog import Catalog
from .contracts import default_home
from .datasets import checked_paths
from .download_rate import download_bytes
from .publishing import TOKENIZER_FILES
from .state import RunStore
from .worker_network import windows_worker_proxy


def prepare_dataset(run, version, dataset, out):
    out.mkdir()
    data = run / "dataset"
    factory = artifacts.verify(data)
    with checked_paths(dataset) as paths:
        for split in ("train", "validation"):
            name = split + ".jsonl"
            if file_hash(run / name) != dataset["hashes"][split]:
                raise ValueError(f"Training run does not match its reviewed {split} split")
            (out / "reviewed").mkdir(exist_ok=True)
            shutil.copyfile(paths[split], out / "reviewed" / name)
            shutil.copyfile(data / name, out / name)
    shutil.copyfile(data / "dataset_info.json", out / "dataset_info.json")
    if artifacts.read_json(run / "dataset-origin.json")["id"] != dataset["id"]:
        raise ValueError("Training run references a different dataset")
    info = {"dataset_id": dataset["id"], "parent_dataset_id": dataset.get("parent"),
            "model_version": version["id"], "reviewed_counts": dataset["counts"],
            "factory_counts": factory["counts"], "factory_manifest_sha256": factory["content_sha256"]}
    write_json(out / "dataset-version.json", info)
    (out / "README.md").write_text(
        "---\nconfigs:\n- config_name: default\n  data_files:\n  - split: train\n    path: train.jsonl\n"
        "  - split: validation\n    path: validation.jsonl\n---\n\n# " + version["name"] +
        "\n\nThe root JSONL files and dataset_info.json are the LLaMA-Factory inputs used by this run. "
        "The reviewed/ directory contains the approved PersonaLoom records.\n", encoding="utf-8")
    return info


def prepare_model(catalog, version, dataset_ref, out):
    import yaml

    out.mkdir()
    base = version["base"]
    if not base.get("repo_id") or not base.get("revision"):
        raise ValueError("An identifiable base repository and revision are required")
    adapter = Path(version["adapter"])
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        if file_hash(adapter / name) != version["files"][name]:
            raise ValueError(f"Registered adapter changed: {name}")
    shutil.copyfile(adapter / "adapter_model.safetensors", out / "adapter_model.safetensors")
    config = artifacts.read_json(adapter / "adapter_config.json")
    config.update(base_model_name_or_path=base["repo_id"], revision=base["revision"])
    write_json(out / "adapter_config.json", config)
    for name in sorted(TOKENIZER_FILES):
        src = adapter / name
        if not src.is_file():
            src = Path(base["path"]) / name
        if src.is_file():
            if name.endswith(".json"):
                value = json.loads(src.read_text(encoding="utf-8"))
                if isinstance(value, dict):
                    value.pop("name_or_path", None)
                    value.pop("_name_or_path", None)
                write_json(out / name, value)
            else:
                shutil.copyfile(src, out / name)
    recipe = yaml.safe_load(Path(version["recipe"]).read_text())
    fields = ("stage", "finetuning_type", "template", "cutoff_len", "learning_rate", "num_train_epochs",
              "lora_rank", "lora_alpha", "lora_target", "quantization_bit", "per_device_train_batch_size",
              "gradient_accumulation_steps", "seed", "bf16", "enable_thinking")
    with catalog.store.db() as db:
        scores = [json.loads(r[0]) for r in db.execute(
            "SELECT payload FROM assessments WHERE version=? ORDER BY id", (version["id"],))]
    info = {"version": version["id"], "parent": version.get("parent"), "method": version["method"],
            "base": {k: base[k] for k in ("repo_id", "revision", "sha256")},
            "dataset": dataset_ref, "recorded_loss": version.get("loss"),
            "recipe": {k: recipe[k] for k in fields if k in recipe},
            "assessments": [{k: a.get(k) for k in ("id", "quality_passed", "user_accepted", "report_sha256")}
                            for a in scores]}
    write_json(out / "model-version.json", info)
    (out / "README.md").write_text(
        f"---\nbase_model: {base['repo_id']}\nlibrary_name: peft\npipeline_tag: text-generation\n---\n\n"
        f"# {version['name']}\n\nLoad the base at commit `{base['revision']}`, then load this adapter. "
        "model-version.json identifies the training data, parent checkpoint, recipe and recorded assessments.\n",
        encoding="utf-8")
    return info


def verify_download(repo, kind, commit, files, destination, token):
    import httpx
    from huggingface_hub import hf_hub_url

    destination.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=90) as client:
        for name, checksum in sorted(files.items()):
            target = destination / name
            if target.is_file() and file_hash(target) == checksum:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            url = hf_hub_url(repo, name, repo_type=kind, revision=commit)
            # Keep bearer credentials on the Hub origin. httpx strips them on cross-origin redirects.
            with TemporaryDirectory(dir=target.parent) as tmp:
                partial = Path(tmp) / "download"
                with client.stream("GET", url, headers={"Authorization": "Bearer " + token}) as response:
                    if response.status_code != 200:
                        raise RuntimeError(f"Download failed for {repo}/{name}: HTTP {response.status_code}")
                    with partial.open("wb") as stream:
                        for chunk in download_bytes(response):
                            stream.write(chunk)
                if file_hash(partial) != checksum:
                    raise ValueError(f"Remote hash mismatch: {repo}/{name}")
                partial.replace(target)


def publish_private(api, token, repo, kind, tag, source, cache):
    from huggingface_hub import CommitOperationAdd

    manifest = artifacts.seal(source, {"format": "personaloom-hub-archive-v1", "tag": tag})
    files = {**manifest["files"], "manifest.json": file_hash(source / "manifest.json")}
    api.create_repo(repo, repo_type=kind, private=True, exist_ok=True)
    head = api.repo_info(repo, repo_type=kind)
    if head.private is not True:
        raise ValueError(f"Expected a private repository: {repo}")
    tags = {r.name: r.target_commit for r in api.list_repo_refs(repo, repo_type=kind).tags}
    commit = tags.get(tag)
    if commit is None:
        prior_files = set(api.list_repo_files(repo, repo_type=kind, revision=head.sha))
        unexpected = prior_files - set(files) - {".gitattributes"}
        if unexpected or (prior_files - {".gitattributes"} and "manifest.json" not in prior_files):
            raise ValueError(f"Target contains unrelated files: {repo}")
        if "manifest.json" in prior_files:
            from huggingface_hub import hf_hub_download
            prior = artifacts.read_json(hf_hub_download(repo, "manifest.json", repo_type=kind,
                                                        revision=head.sha, token=token))
            if prior.get("format") != manifest["format"]:
                raise ValueError(f"Unrecognized existing release in {repo}")
            if prior.get("tag") == tag:
                if prior != manifest:
                    raise ValueError(f"Conflicting existing release {repo}@{tag}")
                commit = head.sha
        if commit is None:
            ops = [CommitOperationAdd(path_in_repo=n, path_or_fileobj=source / n) for n in sorted(files)]
            commit = api.create_commit(repo, repo_type=kind, operations=ops, parent_commit=head.sha,
                                       commit_message=f"Archive {tag}").oid
    if set(api.list_repo_files(repo, repo_type=kind, revision=commit)) - {".gitattributes"} != set(files):
        raise ValueError(f"Remote file list differs for {repo}@{commit}")
    destination = cache / kind / repo.split("/")[1] / commit
    verify_download(repo, kind, commit, files, destination, token)
    if tag not in tags:
        api.create_tag(repo, tag=tag, repo_type=kind, revision=commit, exist_ok=True)
    ref = api.repo_info(repo, repo_type=kind, revision=tag)
    if ref.sha != commit or ref.private is not True:
        raise ValueError(f"Tag or visibility differs for {repo}@{tag}")
    return {"repo": repo, "type": kind, "tag": tag, "commit": commit,
            "content_sha256": manifest["content_sha256"], "files": files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=default_home())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    actions = parser.add_subparsers(dest="action", required=True)
    pair = actions.add_parser("version")
    for key in ("role", "version", "dataset-repo", "model-repo"):
        pair.add_argument("--" + key, required=True)
    backup = actions.add_parser("backup")
    backup.add_argument("--repo", required=True)
    backup.add_argument("--encrypted", type=Path, required=True)
    args = parser.parse_args()
    from huggingface_hub import HfApi, get_token

    from .local_settings import LocalSettings

    token = LocalSettings(args.home).effective()["hf_token"] or get_token()
    if not token:
        raise ValueError("Log in to Hugging Face with write access first")
    cache = args.output / "verified"
    with windows_worker_proxy(), TemporaryDirectory() as tmp:
        api = HfApi(token=token)
        owner = api.whoami()["name"]
        targets = [args.repo] if args.action == "backup" else [args.model_repo, args.dataset_repo]
        if any(r.split("/")[0] != owner or r.count("/") != 1 for r in targets):
            raise ValueError(f"Expected repositories in authenticated namespace {owner}")
        root = Path(tmp)
        if args.action == "backup":
            if args.encrypted.suffix != ".gpg":
                raise ValueError("Supply an encrypted workbench archive")
            shutil.copyfile(args.encrypted, root / "workbench.tar.gpg")
            receipt = publish_private(api, token, args.repo, "dataset", args.tag, root, cache)
        else:
            catalog = Catalog(RunStore(args.home))
            version = catalog.version(args.role, args.version, verify=True)
            dataset = catalog.dataset(args.role, version["dataset"])
            info = prepare_dataset(catalog.store.directory(version["run_id"]), version, dataset, root / "data")
            data = publish_private(api, token, args.dataset_repo, "dataset", args.tag, root / "data", cache)
            binding = {"repo": data["repo"], "commit": data["commit"], **info}
            model_info = prepare_model(catalog, version, binding, root / "model")
            model = publish_private(api, token, args.model_repo, "model", args.tag, root / "model", cache)
            receipt = {"model": model, "dataset": data, "version": model_info}
        write_json(args.output / (args.tag + ".json"), receipt)
        print("Verified private release", args.tag, flush=True)


if __name__ == "__main__":
    main()
