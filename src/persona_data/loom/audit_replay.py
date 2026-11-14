"""Verify optimized admission by replaying recorded calls; never invoke a model.

The generator and its review mapping remain the authority. A private in-memory
store receives replay writes so verification cannot rewrite production history.
"""
from copy import deepcopy
import json

from ..models import digest
from .store import payload


class ReplayStore:
    def __init__(self, source, cache=None):
        self.source = source
        self.root = source.root
        self.cache = cache if cache is not None else {}
        self.overlay = {}

    def get(self, kind, ident):
        if ident in self.overlay.get(kind, {}):
            return deepcopy(self.overlay[kind][ident])
        return deepcopy(self.source.get(kind, ident))

    def put(self, kind, ident, value):
        value = payload(value)
        self.overlay.setdefault(kind, {})[ident] = deepcopy(value)
        return digest(value)

    def objects(self, kind):
        if kind not in self.cache:
            self.cache[kind] = {
                ident: json.loads(raw) for ident, raw in self.source.connection.execute(
                    "SELECT id,payload FROM objects WHERE kind=? ORDER BY id", (kind,))
            }
        return deepcopy(list({**self.cache[kind], **self.overlay.get(kind, {})}.values()))

    def stage(self, name, inputs, operation):
        if name != "risk_second_review":
            raise ValueError("Unexpected stage during read-only audit replay: " + name)
        return payload(operation())


class RecordedReviewer:
    """Resolve the exact Teacher.call identity and replay its saved raw result."""
    def __init__(self, source, recipe):
        self.source = source
        self.efficiency = recipe.optimization.efficiency
        self.prompt_profile = recipe.optimization.prompt_profile
        self.identity = deepcopy(source.get("run_binding", recipe.id)["teacher"])
        if self.identity.get("efficiency_policy_sha256") != digest(
                self.efficiency.model_dump(mode="json")):
            raise ValueError("Frozen reviewer efficiency policy differs")
        self.calls = []

    def call(self, purpose, instruction, data, schema):
        from .efficiency import project_data
        from .prompt_packing import render_prompt

        if purpose not in {"character_full_audit_v2", "character_unified_audit_v1",
                           "character_delegated_admission_v1"}:
            raise ValueError("Non-review call requested during audit replay")
        data = project_data(data, self.efficiency.expression_anchors)
        prompt = render_prompt(instruction, data, self.prompt_profile)
        binding = {"purpose": purpose, "prompt": prompt,
                   "schema": schema.model_json_schema(), **self.identity}
        binding["effort"] = self.efficiency.purpose_effort.get(purpose, "high")
        if self.prompt_profile != "legacy_v1":
            binding.update(prompt_profile=self.prompt_profile, task_data_sha256=digest(data))
        call_id = digest(binding)
        call = self.source.get("teacher_call", call_id)
        if (any(call.get(k) != value for k, value in binding.items())
                or call.get("prompt_sha256") != digest(prompt)):
            raise ValueError("Recorded review call differs from its exact input/identity")
        self.calls.append(call_id)
        return schema.model_validate(deepcopy(call["result"])), call_id, digest(prompt)


def verify_optimized_data_review(store, recipe, record, receipt, *, cache=None):
    """Recompute both review mappings from immutable recorded provider outputs."""
    from .character_data_review import audit_record
    from .contracts import DialogueRecord
    from .generation import review_dialogue

    replay = ReplayStore(store, cache)
    teacher = RecordedReviewer(store, recipe)
    if receipt["audit_round"] == "admission":
        protocol = ("character-full-audit/2" if teacher.efficiency.version == "character-efficiency/2"
                    else "character-unified-audit/1")
        if receipt.get("protocol") != protocol or not record["reviews"]:
            raise ValueError("Optimized admission protocol or primary review is missing")
        candidate = {**deepcopy(record), "reviews": deepcopy(record["reviews"][:-1])}
        reviewed = review_dialogue(replay, teacher, DialogueRecord.model_validate(candidate))
        if reviewed.model_dump(mode="json") != record:
            raise ValueError("Recorded primary audit differs from the accepted record")
    rebuilt = audit_record(replay, teacher, recipe, record, receipt["authorization_id"],
                           audit_round=receipt["audit_round"])
    if rebuilt != receipt:
        raise ValueError("Delegated receipt differs from replayed primary/secondary decisions")
    for kind, rows in replay.overlay.items():
        for ident, value in rows.items():
            if store.get(kind, ident) != value:
                raise ValueError("Persisted audit evidence differs from replay: " + kind + ":" + ident)
    return {"record_sha256": digest(record), "review_sha256": digest(receipt),
            "call_ids": teacher.calls, "read_only": True}
