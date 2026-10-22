"""Explicit human taste changes prompts and versions, never facts or hard rules."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_loom_calibration_feedback import inputs  # noqa: F401
from test_loom_pipeline import pack, record, setup

from persona_data.loom.calibration_feedback import analyze_draft
from persona_data.loom.calibration_rejudge import rejudge
from persona_data.loom.contracts import BehaviorPack, OptimizationPolicy, UserStyleProfile
from persona_data.loom.optimization_versions import fork_scenarios
from persona_data.loom.store import Store, file_hash, read_rows, write_json
from persona_data.loom.teacher import Teacher
from persona_data.loom.user_style import (
    independent_style_cases,
    judge_user_style,
    style_instruction,
    validate_feedback_profile,
)
from persona_data.models import digest

pytest_plugins = ["test_loom_plan_versions"]


def profile(**changes):
    return UserStyleProfile.model_validate({
        "id": "TEST artistic v1", "feedback_manifest_sha256": "a" * 64,
        "explanation_manifest_sha256": "b" * 64,
        "criteria": [{"id": "works", "source_pair_id": "0", "user_statement": "具体作品",
                      "guidance": "有依据且合适时联系具体作品"},
                     {"id": "literary", "source_pair_id": "0", "user_statement": "具体作品",
                      "guidance": "自然的文学表达"}],
        "limitations": ["软偏好，不新增人物事实或硬规则"], **changes})


def test_optional_style_keeps_legacy_pack_hashes_and_changes_new_version():
    old = pack()
    legacy = old.model_dump(mode="json")
    assert "user_style" not in legacy and old.fingerprint == digest(legacy)
    assert BehaviorPack.model_validate(legacy).model_dump(mode="json") == legacy
    new = old.model_copy(update={"id": "TEST new", "user_style": profile()})
    assert new.fingerprint != old.fingerprint and style_instruction(old) == ""
    assert "软偏好" in style_instruction(new) and "user_custom_style" in style_instruction(new, review=True)
    assert new.model_dump(exclude={"id", "user_style"}) == old.model_dump(exclude={"id", "user_style"})


@pytest.mark.parametrize("damage", ["statement", "feedback", "validation", "missing"])
def test_style_profile_requires_actual_training_explanation(damage):
    human = {"0": {"human_reason": "具体作品", "split": "train"}}
    sha = "a" * 64
    if damage == "statement":
        human["0"]["human_reason"] = "OTHER"
    elif damage == "feedback":
        sha = "c" * 64
    elif damage == "validation":
        human["0"]["split"] = "validation"
    else:
        human = {}
    with pytest.raises(ValueError):
        validate_feedback_profile(profile(), sha, human)


def test_independent_style_cases_exclude_full_groups_and_family():
    plans = [dict(id=str(i), plan=dict(split="train", group_ids=[f"g{i}"], family=f"f{i}")) for i in range(4)]
    plans[1]["plan"]["group_ids"].append("g0")
    plans[2]["plan"]["family"] = "f0"
    sources = {r["id"]: r for r in plans}
    mapping = {k: {"record_id": k} for k in sources}
    assert independent_style_cases(profile(), sources, mapping, sources) == ["3"]


def test_custom_judge_gets_only_criteria_and_complete_materials(tmp_path):
    class Capture:
        def call(self, purpose, instruction, data, schema):
            self.purpose, self.data = purpose, deepcopy(data)
            return schema(winner="A", reason="TEST"), "call", "prompt"
    with Store(tmp_path) as store:
        setup(store)
        teacher = Capture()
        judge_user_style(store, teacher, record(), {"history": [], "A": "TEST A", "B": "TEST B",
            "winner": "B", "reason": "TEST HIDDEN TARGET"}, profile())
        assert teacher.purpose == "calibration_judge_user_criteria_v1"
        assert "source_pair_id" not in str(teacher.data) and "TEST HIDDEN TARGET" not in str(teacher.data)
        assert "winner" not in teacher.data and "preference_examples" not in teacher.data
        assert teacher.data["songs"] and teacher.data["style_references"]
        assert teacher.data["user_custom_style_criteria"][1]["id"] == "literary"


def test_generation_and_per_turn_review_receive_style_without_weakening_facts(tmp_path):
    from test_loom_pipeline import FakeTeacher, plan

    from persona_data.loom.generation import (
        StyledTurnVerdicts,
        generate_dialogue,
        review_dialogue,
    )

    class Capture(FakeTeacher):
        def call(self, purpose, instruction, data, schema):
            if purpose == "character_turn":
                assert data["behavior"]["user_style"]["scope"] == "user_customization"
                assert "软偏好" in instruction
            if purpose == "independent_review":
                assert schema is StyledTurnVerdicts and "user_custom_style" in instruction
                return schema(turns=[dict(assistant_index=0, factual_support=False, reaction_fit=True,
                    body_style=True, continuity=True, customization=True, chinese_naturalness=True,
                    responsive=True, reasons=["TEST unsupported fact"], unsupported_claims=["TEST"],
                    memory_consistency=True, history_used=[1], continuity_explanation="TEST first turn",
                    style_comparison=dict(reference_id="S01", source_quote="歌った", reply_quote="参加公开演出",
                                          comparison="TEST concrete detail"),
                    user_custom_style=dict(work_connection="not_needed", literary_expression="natural",
                                           explanation="TEST literary style does not excuse a fact error"))]), "review", "prompt"
            return super().call(purpose, instruction, data, schema)
    with Store(tmp_path) as store:
        persona = setup(store)
        new_pack = pack().model_copy(update={"id": "TEST styled", "user_style": profile()})
        store.put("behavior", new_pack.id, new_pack)
        p = plan(1).model_copy(update={"behavior_id": new_pack.id, "behavior_sha256": new_pack.fingerprint})
        generated = generate_dialogue(store, Capture(), p, persona)
        # New pilot generations carry a fingerprint and require all per-turn dimensions.
        generated.plan.run_fingerprint = "TEST new run"
        reviewed = review_dialogue(store, Capture(), generated)
        assert not reviewed.reviews[-1].accepted and not reviewed.reviews[-1].factual_support
        turns = store.get("turn_review", generated.id)["turns"]
        assert turns[0]["user_custom_style"]["literary_expression"] == "natural"


def test_style_fork_rebinds_scenarios_but_never_carries_old_dialogues(versioned):
    store, source, target, teacher, old, _ = versioned
    new_pack = pack().model_copy(update={"id": "TEST styled", "user_style": profile()})
    store.put("behavior", new_pack.id, new_pack)
    target = target.model_copy(update={"behavior_id": new_pack.id, "optimization": OptimizationPolicy()})
    result = fork_scenarios(store, source, target, teacher, "p1", user_style=True)
    new = store.get("plan", target.id + old.id[len(source.id):])
    assert new["behavior_id"] == new_pack.id and new["behavior_sha256"] == new_pack.fingerprint
    assert new["run_fingerprint"] != old.run_fingerprint and new["opening"] == old.opening
    assert "user_style.py" in store.get("run_binding", target.id)["engine"]
    assert result["generated_dialogues_reused"] == 0 and not store.objects("accepted")
    assert store.get("plan", old.id)["behavior_id"] == old.behavior_id
    from persona_data.loom.data_versions import _source_plan
    base, _, chain = _source_plan(store, new)
    assert base["id"] == old.id and chain[0]["plan_id"] == new["id"]


def test_style_fork_cannot_weaken_hard_rules(versioned):
    store, source, target, teacher, _, _ = versioned
    bad = pack().model_copy(update={"id": "TEST bad", "user_style": profile(), "self_reference": None})
    store.put("behavior", bad.id, bad)
    target = target.model_copy(update={"behavior_id": bad.id, "optimization": OptimizationPolicy()})
    with pytest.raises(ValueError, match="only the version and soft"):
        fork_scenarios(store, source, target, teacher, "p1", user_style=True)
    assert not store.objects("plan_reuse")


def test_style_rejudge_selects_only_unshared_cases_and_does_not_grant_approval(tmp_path, inputs):  # noqa: F811
    import json

    from persona_data.loom.prompt_packing import MARKER, unpack
    from persona_data.loom.store import write_rows

    class Backend:
        config = SimpleNamespace(model="TEST", reasoning_effort="high")

        def generate(self, prompt, schema):
            data = unpack(json.loads(prompt.split(MARKER, 1)[1]))
            assert data["history"][-1]["content"].endswith(" 1")
            assert "source_pair_id" not in data and "winner" not in data
            return schema(winner="B", reason="TEST user style comparison")
    bundle, draft, release, feedback = inputs
    # Establish independent sources before hashing the fixture's immutable inputs.
    sources = read_rows(release / "conversations.jsonl")
    sources[1]["plan"].update(family="independent", group_ids=["source:2"])
    write_rows(release / "conversations.jsonl", sources)
    alternatives = read_rows(bundle / "private-alternatives.jsonl")
    alternatives[1]["candidate"]["plan"] = deepcopy(sources[1]["plan"])
    write_rows(bundle / "private-alternatives.jsonl", alternatives)
    manifest = json.loads((release / "manifest.json").read_text())
    manifest["files"]["conversations.jsonl"] = file_hash(release / "conversations.jsonl")
    write_json(release / "manifest.json", manifest)
    binding = json.loads((bundle / "binding.json").read_text())
    binding.update(release_manifest_sha256=file_hash(release / "manifest.json"),
                   alternatives_sha256=file_hash(bundle / "private-alternatives.jsonl"))
    write_json(bundle / "binding.json", binding)
    raw = json.loads(draft.read_text())
    raw["binding"] = binding
    raw["labels"]["blind-pairs:0"]["reason"] = "具体作品"
    write_json(draft, raw)
    with Store(tmp_path / "store") as store:
        setup(store)
        analyze_draft(store, bundle, draft, release, feedback)
        p = profile(feedback_manifest_sha256=file_hash(feedback / "manifest.json"))
        path = tmp_path / "style.json"
        write_json(path, p)
        result = rejudge(store, Teacher(store, Backend()), bundle, feedback, release, tmp_path / "diagnostic",
                         strategy="user_criteria_v1", style_profile=path)
        assert result["complete"] and result["new_summary"]["pairs"] == 1
        assert result["user_style"]["excluded_shared_source_or_family"] == 1
        assert not result["target_human_label_in_judge_prompt"] and not result["approved_for_expansion"]
        assert not store.objects("calibration") and not store.objects("accepted")
