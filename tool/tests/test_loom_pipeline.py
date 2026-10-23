from copy import deepcopy

import pytest

from persona_data.loom.context import render, visible_context
from persona_data.loom.contracts import (
    AgentContext,
    BehaviorPack,
    Claim,
    DialogueRecord,
    EvidenceItem,
    Memory,
    Message,
    PersonaSpec,
    Recipe,
    Review,
    ScenarioPlan,
    Transform,
    TurnAnnotation,
)
from persona_data.loom.generation import CharacterReply, UserReply, generate_dialogue, review_dialogue
from persona_data.loom.ingest import SourcePackage, ingest
from persona_data.loom.legacy import recover_question
from persona_data.loom.release import (
    assert_isolation,
    factory_rows,
    publish,
    supervision_statistics,
    verify_release,
)
from persona_data.loom.segmentation import segment
from persona_data.loom.store import Store, write_json
from persona_data.loom.training import native_recipe, preference_release, write_experiments
from persona_data.models import digest


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "store") as value:
        yield value


def pack():
    return BehaviorPack(id="custom_strict_v1", self_reference="ヰヰ", lyric_policy="recognizable_each_turn",
                        song_library_sha256="abc", public_experience_each_turn=True, min_traits_each_turn=2,
                        distinctive_trait_each_turn=True, identity="ヰ世界情緒")


def evidence():
    return EvidenceItem(
        id="e1", document_id="d1", version_id="v1", source_sha256=digest("質問：歌？\n歌った。"),
        url="https://example.test/interview", source_type="interview", source_ids=["interviews"],
        quote="歌った。", meaning="参加公开演出", speaker="ヰ世界情緒", attribution="first_person",
        start=6, end=10, preceding_question="質問：歌？", uses=["fact", "expression"], status="eligible",
        group_ids=["source:1"], split="train",
        lineage=[Transform(operation="original", parent_ids=["v1"], actor="import")])


def setup(store):
    store.put("behavior", pack().id, pack())
    store.put("evidence", "e1", evidence())
    store.put("song", "s1", {"work_id": "s1", "full_text": "ああ", "title": "歌"})
    persona = PersonaSpec(id="p1", name="ヰ世界情緒", entries=[], unknown_boundaries=["未知"], evidence_snapshot="e1")
    store.put("persona", "p1", persona)
    return persona


def plan(turns=2):
    return ScenarioPlan(
        id="pilot:train:0", split="train", category="reaction", family="f1", user_goal="分享",
        opening="想分享一件事", user_background="普通用户", emotional_cues="犹豫",
        development=["反驳"], ending="结束", turns=turns, context=AgentContext(),
        evidence_ids=["e1"], group_ids=["source:1", "family:f1"], behavior_id=pack().id,
        behavior_sha256=pack().fingerprint, song_ids=["s1"])


def approved():
    return Review(reviewer="judge", model="model", prompt_sha256="prompt", same_source_judge=True,
                  factual_support=True, reaction_fit=True, body_style=True, continuity=True, customization=True,
                  chinese_naturalness=True, responsive=True, reasons=[], unsupported_claims=[])


def record(turns=2):
    p = plan(turns)
    messages = [render(p.context)]
    annotations = []
    for i in range(turns):
        messages += [Message(role="user", content=f"问题{i}"),
                     Message(role="assistant", content=f"ヰヰ参加公开演出。回应{i}。ああ")]
        annotations.append(TurnAnnotation(assistant_index=i, public_claims=[
            Claim(text="参加公开演出", evidence_ids=["e1"])], lyric_song_id="s1", lyric_text="ああ",
            traits=["自我修正", "具体意象"], distinctive_trait="具体意象"))
    return DialogueRecord(id="r1", plan=p, messages=messages, annotations=annotations,
                          supervised_assistant_indices=list(range(turns)),
                          lineage=[Transform(operation="simulation", parent_ids=["e1"], actor="teacher")],
                          generation_call_ids=[], reviews=[approved()])


def test_memory_missing_updates_conflicts_and_future():
    context = AgentContext(memories=[
        Memory(id="old", text="周三"), Memory(id="new", text="周六", supersedes=["old"], available_after_turn=3),
        Memory(id="uncertain", text="或许周日", status="uncertain")])
    early = visible_context(context, 0)
    assert [m["id"] for m in early["相关记忆"]] == ["old", "uncertain"]
    later = visible_context(context, 3)
    assert [m["id"] for m in later["相关记忆"]] == ["new", "uncertain"]
    assert "周六" not in render(context).content
    assert "未知" not in render(AgentContext()).content
    a = render(AgentContext(relationship="陌生")).content
    b = render(AgentContext(relationship="亲近")).content
    assert a != b


def test_immutable_objects_and_interrupted_stage(store):
    store.put("test", "id", {"x": 1})
    store.put("test", "id", {"x": 1})
    with pytest.raises(ValueError, match="Immutable"):
        store.put("test", "id", {"x": 2})
    attempts = []
    def operation():
        attempts.append(True)
        if len(attempts) == 1:
            raise RuntimeError("interrupted")
        return {"accepted": True}
    with pytest.raises(RuntimeError):
        store.stage("test", {"input": 1}, operation)
    assert store.stage("test", {"input": 1}, operation)["accepted"]
    assert store.stage("test", {"input": 1}, operation)["accepted"]
    assert len(attempts) == 2


def test_source_locations_speaker_and_translation_cannot_be_original(store, tmp_path):
    raw = "質問：歌？\n歌った。"
    source = tmp_path / "source.txt"
    source.write_text(raw, encoding="utf-8")
    e = evidence()
    assert raw[e.start:e.end] == e.quote
    package = SourcePackage(version_id="v1", document_id="d1", text=raw, source_path=str(source),
                            source_sha256=digest(raw), evidence=[e], interactions=[])
    path = tmp_path / "package.json"
    write_json(path, package)
    assert ingest(store, path)["evidence"] == 1
    package.evidence[0].lineage = [Transform(operation="simulation", parent_ids=[], actor="teacher")]
    write_json(path, package)
    with pytest.raises(ValueError, match="cannot become original"):
        ingest(store, path)


def test_question_recovery_requires_actual_question():
    text = "──どう感じましたか？\nヰ世界情緒：うれしい。"
    assert recover_question(text, text.index("うれしい"), None)[1] == "recovered_exact"
    assert recover_question("なんとなく\nうれしい", 6, "你为什么开心")[1] == "missing"


def test_caption_eligibility_requires_verification():
    raw = evidence().model_dump()
    raw["auto_captions"] = True
    with pytest.raises(ValueError, match="require review"):
        EvidenceItem.model_validate(raw)
    raw["human_verification"] = "reviewer:human, exact speaker and transcript checked"
    assert EvidenceItem.model_validate(raw).auto_captions


def test_rules_do_not_cross_artifacts(store):
    setup(store)
    r = record()
    r.plan.behavior_sha256 = "wrong"
    from persona_data.loom.generation import deterministic_checks
    assert "behavior_hash_mismatch" in deterministic_checks(r, pack(), store)
    natural = pack().model_copy(update={"id": "natural_v1", "self_reference": None, "lyric_policy": "optional"})
    store.put("behavior", natural.id, natural)
    assert store.get("evidence", "e1")["quote"] == evidence().quote
    assert natural.fingerprint != pack().fingerprint


def test_target_masks_and_partial_dialogue():
    r = record(4)
    r.supervised_assistant_indices = [1, 3]
    rows = factory_rows(r)
    assert len(rows) == 2
    assert all(row["supervision"] == "last_assistant" for row in rows)
    assert [len(row["messages"]) for row in rows] == [5, 9]
    raw = r.model_dump()
    raw["messages"].pop()
    with pytest.raises(ValueError, match="complete user/assistant"):
        DialogueRecord.model_validate(raw)


def test_supervision_profile_counts_exported_context_and_split():
    full = record(12)
    repair = record(4)
    repair.plan.split = "validation"
    repair.supervised_assistant_indices = [3]
    selected = record(4)
    selected.supervised_assistant_indices = [0, 2]
    profile = supervision_statistics([full, repair, selected])
    assert profile["assistant_turns"] == 20
    assert profile["supervised_assistant_turns"] == 15
    assert profile["supervised_continuations"] == 13
    assert profile["history_only_assistant_turns"] == 5
    assert profile["turn_buckets"] == {"1": 0, "2-6": 2, "7-12": 1}
    assert profile["exported_turn_buckets"] == {"1": 1, "2-6": 2, "7-12": 1}
    assert profile["by_split"]["validation"]["supervised_continuations"] == 1
    assert profile["by_split"]["validation"]["history_only_assistant_turns"] == 3


def test_multi_turn_recipe_cannot_silently_train_only_single_turns(store, tmp_path):
    setup(store)
    r = record(1)
    r.persona_sha256 = digest(store.get("persona", "p1"))
    store.put("accepted", r.plan.id, r)
    release = tmp_path / "release"
    publish(store, Recipe(id="pilot", targets={"train": 1}), "p1", release)
    store.put("calibration", "human", {
        "approved_for_expansion": True, "binding": {"behavior_sha256": pack().fingerprint}})
    with pytest.raises(ValueError, match="supervised continuations in train"):
        write_experiments(store, release, tmp_path / "factory", tmp_path / "model",
                          tmp_path / "suite", tmp_path / "experiments", "human")
    assert not (tmp_path / "experiments").exists()


@pytest.mark.parametrize("mixture", [{"2": 1.0}, {"0-4": 1.0}, {"7-20": 1.0}])
def test_unsupported_turn_ranges_fail_before_planning(mixture):
    with pytest.raises(ValueError, match="supported buckets"):
        Recipe(turn_mixture=mixture)


def test_source_family_and_derived_split_isolation():
    r = record()
    other = r.model_copy(deep=True)
    other.id = "r2"
    other.plan.split = "validation"
    other.plan.family = "other"
    with pytest.raises(ValueError, match="Cross-split"):
        assert_isolation([r, other])
    other.plan.group_ids = ["source:2"]
    with pytest.raises(ValueError, match="derivation"):
        assert_isolation([r, other])


def test_release_partial_is_explicit_and_hashes_verified(store, tmp_path):
    setup(store)
    r = record()
    r.persona_sha256 = digest(store.get("persona", "p1"))
    store.put("accepted", r.plan.id, r)
    recipe = Recipe(id="pilot", targets={"train": 2})
    output = tmp_path / "release"
    result = publish(store, recipe, "p1", output)
    assert not result["complete"]
    assert result["statistics"]["gaps"] == {"train": 1}
    assert result["audit_status"] == "candidate"
    assert verify_release(output).counts["train"] == 1
    with pytest.raises(ValueError, match="immutable"):
        publish(store, recipe, "p1", output)
    (output / "train.jsonl").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_release(output)


class FakeTeacher:
    identity = {"model": "test", "effort": "high"}
    def __init__(self):
        self.calls = []
    def call(self, purpose, instruction, data, schema):
        self.calls.append((purpose, deepcopy(data)))
        if schema is UserReply:
            assert "evidence" not in data and "behavior" not in data
            assert data["history"][-1]["role"] == "assistant"
            result = UserReply(content="我不同意刚才的回答")
        elif schema is CharacterReply:
            result = CharacterReply(content="ヰヰ参加公开演出。ああ", public_claims=[
                Claim(text="参加公开演出", evidence_ids=["e1"])], lyric_song_id="s1", lyric_text="ああ",
                traits=["自我修正", "意象"], distinctive_trait="意象")
        else:
            assert "annotations" not in data
            result = schema(factual_support=False, reaction_fit=True, body_style=True, continuity=True,
                            customization=True, chinese_naturalness=True, responsive=True,
                            reasons=["事实不符"], unsupported_claims=["错"])
        return result, digest([purpose, len(self.calls)]), "prompt"


def test_alternating_actual_history_and_judge_separation(store):
    persona = setup(store)
    teacher = FakeTeacher()
    r = generate_dialogue(store, teacher, plan(), persona)
    assert [purpose for purpose, _ in teacher.calls] == ["character_turn", "user_turn", "character_turn"]
    assert teacher.calls[1][1]["history"][-1]["content"] == r.messages[2].content
    reviewed = review_dialogue(store, teacher, r)
    assert not reviewed.reviews[-1].accepted  # style cannot compensate a fact error
    assert reviewed.reviews[-1].same_source_judge


def test_long_dialogue_segmentation_is_causal_and_invalidates_reviews():
    r = record(4)
    observed = []
    def summarize(prefix):
        observed.append(prefix)
        return [Memory(id=f"prefix-{len(prefix)}", text=prefix[-1]["content"]).model_dump()]
    segments = segment(r, lambda messages: len(messages), 5, summarize)
    assert len(segments) == 2
    assert len(observed[0]) == 4
    assert "回应2" not in str(observed[0])
    assert all(not part.reviews for part in segments)
    assert all(part.plan.group_ids == r.plan.group_ids for part in segments)
    with pytest.raises(ValueError, match="One complete turn"):
        segment(r, lambda messages: 999, 5, summarize)


def test_training_recipe_is_fresh_and_dpo_reference_fixed(tmp_path):
    cfg = native_recipe(tmp_path / "model", tmp_path / "run")
    assert "adapter_name_or_path" not in cfg
    assert (cfg["lora_rank"], cfg["lora_alpha"], cfg["gradient_accumulation_steps"]) == (16, 32, 16)
    assert cfg["cutoff_len"] == 4096 and cfg["quantization_bit"] == 4
    assert cfg["mask_history"] is False and cfg["train_on_prompt"] is False
    dpo = native_recipe(tmp_path / "model", tmp_path / "dpo", 5e-6, tmp_path / "sft", stage="dpo")
    assert dpo["adapter_name_or_path"] == dpo["ref_model_adapters"]
    assert dpo["pref_beta"] == .1


def test_dpo_gate_cannot_be_faked_with_empty_pairs(store, tmp_path):
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="300 train / 60"):
        preference_release(store, pairs, [], "parent", tmp_path / "dpo")
