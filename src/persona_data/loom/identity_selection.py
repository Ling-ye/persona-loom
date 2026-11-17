"""Select from measured development runs, never from heldout or supplied losses."""
import json
import math
from pathlib import Path

import yaml

from .identity_comparison import load_scores
from .identity_scoring import checkpoint_rank
from .pilot_diagnostic import artifact_stage, verify_bundle
from .store import file_hash, write_json


def select_checkpoint(experiments, candidates, output):
    """Candidates is a JSON list of {route, primary, context} score directories."""
    from lf_tools.config import Data, read_config
    from lf_tools.models import identify_adapter

    experiments, candidates, output = map(Path, (experiments, candidates, output))
    if output.exists():
        raise ValueError("Checkpoint selections are immutable")
    if verify_bundle(experiments).get("kind") != "no_identity_experiments_v1":
        raise ValueError("Selection requires the matched experiment configurations")
    expected = json.loads((experiments / "binding.json").read_text(encoding="utf-8"))
    expected_data = read_config(experiments / "data.yaml", Data).model_dump(mode="json")
    entries = json.loads(candidates.read_text(encoding="utf-8"))
    if not entries or {e.get("route") for e in entries} != {"fresh-base", "continue-v9"}:
        raise ValueError("Compare measured candidates from both SFT routes")
    ranked, seen, common_data, common_base = [], set(), set(), set()
    for entry in entries:
        primary, context = [load_scores(candidates.parent / entry[key], key)
                            for key in ("primary", "context")]
        if any(primary["model_binding"][k] != context["model_binding"][k] for k in ("base", "adapter")):
            raise ValueError("Development scores describe different checkpoints")
        if (any(r["binding"]["suite_sha256"] != expected["suite_manifest_sha256"] for r in (primary, context))
                or any(r["protocol"].get("legacy_baseline_adapter_sha256") for r in (primary, context))):
            raise ValueError("Checkpoint selection used another suite or a historical baseline")
        adapter = primary["model_binding"].get("adapter")
        if not adapter or adapter["sha256"] in seen:
            raise ValueError("Missing or duplicate candidate adapter")
        seen.add(adapter["sha256"])
        path = Path(adapter["path"]).resolve()
        if identify_adapter(path, primary["model_binding"]["base"]) != adapter:
            raise ValueError("Candidate adapter changed after development evaluation")
        run = path.parent.parent if path.name.startswith("checkpoint-") else path.parent
        if verify_bundle(run).get("kind") != "training":
            raise ValueError("Checkpoint selection requires completed training receipts")
        training = json.loads((run / "binding.json").read_text(encoding="utf-8"))
        native = yaml.safe_load((experiments / (entry["route"] + ".native.yaml")).read_text(encoding="utf-8"))
        if (training["configuration"]["training"] != native
                or training["configuration"]["data"] != expected_data
                or training["base"] != primary["model_binding"]["base"]
                or (training["parent"]["sha256"] if training["parent"] else None)
                != (expected["parent_adapter_sha256"] if entry["route"] == "continue-v9" else None)):
            raise ValueError("Candidate training differs from the matched SFT experiment")
        common_data.add(training["dataset_manifest"])
        common_base.add(training["base"]["sha256"])
        state_path = path / "trainer_state.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        losses = [r["eval_loss"] for r in state.get("log_history", [])
                  if r.get("step") == state["global_step"] and "eval_loss" in r]
        if len(losses) != 1 or not math.isfinite(losses[0]) or losses[0] < 0:
            raise ValueError("Require one finite validation loss measured at this checkpoint's step")
        rank = checkpoint_rank(primary, context, losses[0], entry["route"])
        ranked.append({"route": entry["route"], "adapter": adapter, "validation_loss": losses[0],
                       "rank": list(rank), "training_manifest_sha256": file_hash(run / "manifest.json"),
                       "trainer_state_sha256": file_hash(state_path),
                       "primary_score_sha256": file_hash((candidates.parent / entry["primary"]) / "manifest.json"),
                       "context_score_sha256": file_hash((candidates.parent / entry["context"]) / "manifest.json")})
    if len(common_data) != 1 or len(common_base) != 1:
        raise ValueError("Both routes must use identical training data and the same base model")
    ranked.sort(key=lambda r: (r["rank"], r["adapter"]["sha256"]))
    result = {"kind": "no_identity_checkpoint_selection_v1", "purpose": "development",
              "experiments_sha256": file_hash(experiments / "manifest.json"),
              "candidates_sha256": file_hash(candidates), "selected": ranked[0], "ranking": ranked,
              "model_accepted": False, "promotion_performed": False,
              "next": "Run the selected adapter on the pre-frozen heldout protocols and collect human blind labels."}
    chat = {"model_name_or_path": primary["model_binding"]["base"]["path"],
            "adapter_name_or_path": ranked[0]["adapter"]["path"], "finetuning_type": "lora",
            "template": native["template"], "enable_thinking": False, "default_system": "",
            "infer_backend": "huggingface", "infer_dtype": "bfloat16", "flash_attn": "sdpa",
            "max_new_tokens": 512, "do_sample": False}
    with artifact_stage(output) as stage:
        write_json(stage / "selection.json", result)
        (stage / "chat.yaml").write_text(yaml.safe_dump(chat, allow_unicode=True, sort_keys=False), encoding="utf-8")
        write_json(stage / "manifest.json", {"kind": "no_identity_checkpoint_selection_v1",
                                             "files": {p.name: file_hash(p) for p in stage.iterdir()}})
    return result
