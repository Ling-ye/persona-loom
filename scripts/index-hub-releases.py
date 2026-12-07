"""Write a shareable version index using verified Hub publication receipts."""

import argparse

from lf_tools.artifacts import read_json, write_json


def reference(item):
    return {k: item[k] for k in ("repo", "type", "tag", "commit", "content_sha256")}


def entry(receipt):
    if "model" not in receipt:
        return {"backup": reference(receipt), "ciphertext_sha256": receipt["files"]["workbench.tar.gpg"]}
    model = receipt["version"]
    data = receipt["dataset"]
    if (model["dataset"]["repo"], model["dataset"]["commit"]) != (data["repo"], data["commit"]):
        raise ValueError("Model receipt points to a different dataset release")
    return {
        "model_version": model["version"], "parent_version": model["parent"],
        "base": {k: model["base"][k] for k in ("repo_id", "revision", "sha256")},
        "model": reference(receipt["model"]), "weights_sha256": receipt["model"]["files"]["adapter_model.safetensors"],
        "dataset": reference(data), "dataset_id": model["dataset"]["dataset_id"],
        "counts": model["dataset"]["factory_counts"],
        "training_files": {k: data["files"][k] for k in ("train.jsonl", "validation.jsonl",
                                                         "reviewed/train.jsonl", "reviewed/validation.jsonl")},
        "assessments": [{k: a[k] for k in ("quality_passed", "user_accepted", "report_sha256")}
                        for a in model["assessments"]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", nargs="+")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    write_json(args.output, {"schema_version": 1, "releases": [entry(read_json(p)) for p in args.receipts]})


if __name__ == "__main__":
    main()
