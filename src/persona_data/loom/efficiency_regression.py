"""Small frozen reviewer regression, isolated from training and model evaluation."""
import json
from pathlib import Path

from ..models import digest
from .contracts import DialogueRecord
from .efficiency import configure
from .generation import review_dialogue
from .store import file_hash, write_json


def protocol_hash():
    root = Path(__file__).parent
    files = {name: file_hash(root / name) for name in (
        "efficiency.py", "efficient_review.py", "generation.py", "character_data_review.py",
        "character_prompts.py", "character.py", "contracts.py", "teacher.py",
        "compact_review.py", "request_accounting.py", "review_feedback.py", "suffix_repair.py")}
    files.update({name: file_hash(root.parent / name) for name in (
        "generator.py", "structured_transport.py", "worker_profile.py")})
    return digest(files)


def run_regression(store, teacher, recipe, fixture_path, output):
    fixtures = json.loads(Path(fixture_path).read_text())
    if fixtures["recipe_sha256"] != digest(recipe.model_dump(mode="json")):
        raise ValueError("Reviewer regression belongs to another recipe")
    if not 4 <= len(fixtures["cases"]) <= 8:
        raise ValueError("Reviewer regression must stay bounded to four to eight cases")
    configure(teacher, recipe, phase="regression")
    rows = []
    for case in fixtures["cases"]:
        # Prior verdicts and expected labels never enter the call.
        record = DialogueRecord.model_validate(case["record"])
        if record.reviews:
            raise ValueError("Regression candidate contains prior judgments")
        reviewed = DialogueRecord.model_validate(store.stage("efficiency_regression_review", {
            "record_sha256": digest(case["record"]), "protocol_sha256": protocol_hash()},
            lambda: review_dialogue(store, teacher, record)))
        actual = reviewed.reviews[-1].accepted
        rows.append({"id": case["id"], "expected_accepted": case["expected_accepted"],
                     "accepted": actual, "matches": actual == case["expected_accepted"],
                     "record_sha256": digest(case["record"]),
                     "reasons": reviewed.reviews[-1].reasons})
    receipt = {"kind": "efficiency_reviewer_regression_v1", "recipe_sha256": fixtures["recipe_sha256"],
               "fixture_sha256": file_hash(fixture_path), "protocol_sha256": protocol_hash(),
               "passed": all(r["matches"] for r in rows), "cases": rows,
               "usage": teacher.budget.totals("regression"), "not_model_evaluation": True,
               "reviewer": "agent", "same_model_independent_calls": True}
    store.put("efficiency_regression_gate", recipe.id, receipt)
    write_json(output, receipt)
    configure(teacher, recipe, phase="pilot")
    if not receipt["passed"]:
        raise ValueError("Reviewer regression failed; new pilot is not authorized by the quality gate")
    return receipt


def verify_regression(store, recipe):
    gate = store.get("efficiency_regression_gate", recipe.id)
    if (not gate["passed"] or gate["recipe_sha256"] != digest(recipe.model_dump(mode="json"))
            or gate["protocol_sha256"] != protocol_hash()):
        raise ValueError("Missing, stale or failed reviewer regression")
