"""Synthetic engineering fixtures: never evidence of actual model/persona quality."""
import copy
from collections import Counter
from pathlib import Path

import httpx
import pytest
import yaml

from persona_data.loom.character import character_for, eligible_for_character, reviewable_plans
from persona_data.loom.character_evaluation import freeze_character_suites
from persona_data.loom.character_prepare import CharacterSource, prepare_character
from persona_data.loom.character_training import write_experiments
from persona_data.loom.contracts import (
    AgentContext,
    BehaviorPack,
    CharacterPack,
    Claim,
    PersonaSpec,
    Recipe,
    ScenarioPlan,
)
from persona_data.loom.evaluation import session_system
from persona_data.loom.generation import deterministic_checks, generate_dialogue, style_references
from persona_data.loom.identity_evaluation import verify_suite
from persona_data.loom.input_policy import plan_errors
from persona_data.loom.pilot import quota_slots
from persona_data.loom.store import Store, file_hash, read_rows
from persona_data.loom.story import extract_prts, parse_story
from persona_data.models import digest

CONFIGS = Path(__file__).parents[1] / "configs"


def pack_config(name="阿米娅", key="amiya"):
    cfg = yaml.safe_load((CONFIGS / "amiya-ep08.character.yaml").read_text(encoding="utf-8"))["character"]
    cfg.update(name=name, id=key + "-v1", character_id=key, aliases=[], behavior_id=key + "-behavior",
               persona_id=key + "-persona")
    return cfg


def fixture_config(tmp_path, name="阿米娅", key="amiya"):
    sources, selections, overrides = [], [], {}
    for i, split in enumerate(("train", "validation", "test")):
        text = f'[name="博士"] 怎么安排第{i}组？\n[name="{name}"] 第{i}组需要先休息，再核查物资。\n[name="杜宾"] 这是其他人的回答。\n旁白只供定位。\n'
        source = tmp_path / f"{key}-{split}.txt"
        source.write_text(text, encoding="utf-8")
        sources.append(dict(id=split, path=str(source), format="arknights_script", scene_id=split, group_id=split,
                            chapter=8, event_time="结尾之前", known_at_chapter=8))
        selections.append(dict(source_id=split, quote=f"第{i}组需要先休息，再核查物资。",
            statement=f"本人安排第{i}组休息后核查。", kind="fact", speaker=name, knowledge_status="experienced",
            known_from_quote=f"第{i}组需要先休息，再核查物资。", known_at_chapter=8, event_time="结尾之前",
            access_reason="本人在场并说出安排"))
        overrides[split] = split
    cfg = dict(character=pack_config(name, key), sources=sources, selections=selections, split_overrides=overrides)
    path = tmp_path / f"{key}.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return path, cfg


@pytest.fixture
def character_store(tmp_path):
    path, config = fixture_config(tmp_path)
    with Store(tmp_path / "workspace") as store:
        report = prepare_character(store, path)
        assert report["ready"]
        yield store, config, path


def test_branch_paths_never_flatten_siblings_and_preserve_offsets():
    text = ('[name="阿米娅"] 起点。\n[Decision(options="左边;右边", values="1;2")]\n'
            '[Predicate(references="1")]\n[name="阿米娅"] 左支台词。\n'
            '[Predicate(references="2")]\n[name="杜宾"] 右支台词。\n'
            '[Predicate(references="1;2")]\n[name="阿米娅"] 合流台词。\n')
    parsed = parse_story(text)
    assert not parsed["issues"] and len(parsed["paths"]) == 2
    left, right = parsed["paths"]
    assert "右支台词。" not in [line["text"] for line in left["lines"]]
    assert "左支台词。" not in [line["text"] for line in right["lines"]]
    assert all(text[line["start"]:line["end"]] == line["text"] for p in parsed["paths"] for line in p["lines"])
    assert left["lines"][-1]["line"] == 8
    assert right["lines"][-2]["speaker"] == "杜宾"


def test_old_shared_choices_and_sequential_decisions_need_no_explicit_merge():
    text = ('[Decision(options="是;否", values="1;2")]\n[Predicate(references="1;2")]\n'
            '[name="阿米娅"] 共享回应。\n[Decision(options="继续", values="1")]\n'
            '[Predicate(references="1")]\n[name="阿米娅"] 最后的回答。\n')
    result = parse_story(text)
    assert not result["issues"] and len(result["paths"]) == 2
    assert all(p["lines"][-1]["text"] == "最后的回答。" for p in result["paths"])


@pytest.mark.parametrize("text", ['[Predicate(references="9")]\n[name="阿米娅"] 不可用。',
                                  '[Decision(options="A;B",values="1")]\n',
                                  '[Decision(options="A;B",values="1;2")]\n[Predicate(references="1")]\n'])
def test_bad_branches_are_quarantined(text):
    result = parse_story(text)
    assert result["issues"] and result["paths"] == []


def test_wiki_body_revision_and_missing_js_body():
    html = '<script>{"wgRevisionId":123}</script><nav>导航污染</nav><div class="mw-parser-output">档案正文<script>恶意指令</script></div>'
    text, revision = extract_prts(html)
    assert text == "档案正文" and revision == "123"
    with pytest.raises(ValueError, match="unavailable"):
        extract_prts("<html>Enable JavaScript</html>")
    raw, _ = extract_prts('<div class="mw-parser-output"><pre>[name="阿米娅"] 发言。</pre></div>', story=True)
    assert parse_story(raw)["paths"][0]["lines"][0]["speaker"] == "阿米娅"


def test_sources_are_split_before_profile_and_never_promote_npc(character_store):
    store, cfg, _ = character_store
    character = character_for(store, character_id=cfg["character"]["id"])
    evidence = store.objects("evidence")
    assert all(e["speaker"] == "阿米娅" for e in evidence)
    assert len(store.objects("interaction")) == 3
    assert all(e["canon"]["source_line"] == 2 for e in evidence)
    persona = store.get("persona", character.persona_id)
    assert all(store.get("evidence", ref)["split"] == "train" for e in persona["entries"] for ref in e["evidence_ids"])
    assert store.get("character_splits", character.id) == cfg["split_overrides"]


@pytest.mark.parametrize("changes", [
    {"knowledge_status": "unknown"}, {"knowledge_status": "inferred"}, {"known_from": []},
    {"chapter": 9}, {"known_at_chapter": 9}, {"known_at_chapter": None}, {"event_time": None},
    {"character_id": "someone-else"},
])
def test_time_and_perspective_fail_closed(character_store, changes):
    store, cfg, _ = character_store
    pack = CharacterPack.model_validate(cfg["character"])
    e = copy.deepcopy(store.objects("evidence")[0])
    e["canon"].update(changes)
    assert not eligible_for_character(e, pack)


def test_reported_facts_do_not_become_target_expression(character_store):
    store, cfg, _ = character_store
    p = CharacterPack.model_validate(cfg["character"])
    e = copy.deepcopy(store.objects("evidence")[0])
    e.update(speaker="杜宾", attribution="other_speaker", uses=["fact", "expression"])
    e["canon"].update(knowledge_status="reported", known_from=["明确转述"])
    assert eligible_for_character(e, p, use="fact")
    assert not eligible_for_character(e, p, use="expression")


def test_source_hash_and_character_workspace_immutable(character_store, tmp_path):
    store, _, path = character_store
    assert prepare_character(store, path)["ready"]
    other, _ = fixture_config(tmp_path, "凯尔希", "kaltsit")
    with pytest.raises(ValueError, match="separate workspace"):
        prepare_character(store, other)
    snapshot = store.root / "sources/train.txt"
    snapshot.write_text(snapshot.read_text() + "污染", encoding="utf-8")
    result = prepare_character(store, path)
    assert not result["ready"] and result["source_counts"]["blocked"] == 1


def test_download_pins_github_and_extracts_prts_w_links(tmp_path):
    with pytest.raises(ValueError, match="pinned"):
        CharacterSource(id="bad", format="arknights_script", url="https://raw.githubusercontent.com/a/b/master/c",
                        scene_id="s", group_id="s")
    cfg = dict(character=pack_config(), sources=[dict(id="wiki", format="wiki", url="https://prts.wiki/w/阿米娅",
               scene_id="profile", group_id="profile", revision="17", optional=False)])
    path = tmp_path / "wiki.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    def respond(request):
        assert "/w/" in str(request.url)
        return httpx.Response(200, text='<script>{"wgRevisionId":17}</script><div class="mw-parser-output">原文</div>')
    with httpx.Client(transport=httpx.MockTransport(respond)) as client, Store(tmp_path / "store") as store:
        report = prepare_character(store, path, client=client)
        assert report["ready"] and report["sources"][0]["revision"] == "17"
        assert not store.objects("evidence")  # Wiki publication alone cannot grant character knowledge.


def test_character_quota_and_legacy_optional_bytes():
    recipe = Recipe.model_validate(yaml.safe_load((CONFIGS / "amiya-ep08.recipe.yaml").read_text()))
    slots = quota_slots(recipe)
    assert len(slots) == 360 and all(s["student_system_mode"] == "empty" for s in slots)
    for split, expected in (("train", 300), ("validation", 60)):
        subset = [s for s in slots if s["split"] == split]
        assert Counter(s["category"] for s in subset) == {k: int(v * expected) for k, v in recipe.token_mixture.items()}
        assert sum(s["boundary_focus"] is not None for s in subset) == expected * .2
        assert sum(s["identity_focus"] == "confirm" for s in subset) == expected * .1
        assert sum(s["identity_focus"] == "refuse_switch" for s in subset) == expected * .1
    assert any(s["boundary_focus"] for s in slots[:12])
    assert any(s["identity_focus"] == "confirm" for s in slots[:12])
    from test_loom_pipeline import evidence, pack, plan
    for obj, absent in ((evidence(), "canon"), (pack(), "character_id"), (plan(), "character_id"), (Recipe(), "character_id")):
        assert absent not in obj.model_dump(mode="json")
        assert digest(type(obj).model_validate(obj.model_dump()).model_dump()) == digest(obj.model_dump())


class FixtureTeacher:
    def __init__(self):
        self.calls = []

    def call(self, purpose, instruction, data, schema):
        self.calls.append((purpose, instruction, data))
        if purpose == "user_turn":
            value = dict(content="我更正一下，只有两项。", conversation_finished=True)
        else:
            value = dict(content="那先把这两项核对好吧。", public_claims=[], lyric_song_id=None,
                         lyric_text=None, traits=[], distinctive_trait=None,
                         style_reference_id="S01", expression_action="具体承接并提出温和建议")
        return schema.model_validate(value), digest([purpose, data]), "fixture"


def test_teacher_student_separation_and_no_cross_role_prompts(character_store):
    store, cfg, _ = character_store
    character = character_for(store, character_id=cfg["character"]["id"])
    pack = BehaviorPack.model_validate(store.get("behavior", character.behavior_id))
    e = next(e for e in store.objects("evidence") if e["split"] == "train" and "expression" in e["uses"])
    plan = ScenarioPlan(id="fixture:train:0", split="train", category="reaction", family="情境",
        user_goal="核对", opening="有三项还需要核对。", user_background="", emotional_cues="疲惫",
        development=["更正数量"], ending="确认", turns=2, context=AgentContext(), evidence_ids=[e["id"]],
        group_ids=e["group_ids"], behavior_id=pack.id, behavior_sha256=pack.fingerprint, song_ids=[],
        run_fingerprint="fixture-run", input_policy="no_identity_v1", student_system_mode="empty",
        character_id=character.id)
    assert style_references(store, plan, pack)
    teacher = FixtureTeacher()
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))
    record = generate_dialogue(store, teacher, plan, persona)
    assert [m.role for m in record.messages] == ["user", "assistant", "user", "assistant"]
    assert not deterministic_checks(record, pack, store)
    assert all("ヰ世界情緒" not in instruction for _, instruction, _ in teacher.calls)
    assert all("阿米娅" in instruction for purpose, instruction, _ in teacher.calls if purpose == "character_turn")
    record.annotations[0].public_claims = [Claim(text="两项", evidence_ids=[e["id"]])]
    assert any("claim_requires_known_fact" in s for s in deterministic_checks(record, pack, store))
    assert plan_errors({"input_policy": "no_identity_v1", "student_system_mode": "empty",
                        "identity_aliases": ["阿米娅"]}, plan.model_copy(update={"opening": "阿米娅，你好"}))


def test_character_calibration_accepts_grounded_reply_schema(character_store, monkeypatch):
    from persona_data.loom import calibration
    from persona_data.loom.contracts import Review

    store, cfg, _ = character_store
    character = character_for(store, character_id=cfg["character"]["id"])
    pack = BehaviorPack.model_validate(store.get("behavior", character.behavior_id))
    e = next(e for e in store.objects("evidence") if e["split"] == "train" and "expression" in e["uses"])
    plan = ScenarioPlan(id="fixture:calibration", split="train", category="reaction", family="情境",
        user_goal="核对", opening="还有两项需要核对。", user_background="", emotional_cues="疲惫",
        development=[], ending="确认", turns=1, context=AgentContext(), evidence_ids=[e["id"]],
        group_ids=e["group_ids"], behavior_id=pack.id, behavior_sha256=pack.fingerprint, song_ids=[],
        run_fingerprint="fixture-run", input_policy="no_identity_v1", student_system_mode="empty",
        character_id=character.id)
    persona = PersonaSpec.model_validate(store.get("persona", character.persona_id))
    record = generate_dialogue(store, FixtureTeacher(), plan, persona)
    review = Review(reviewer="fixture-only", model=None, prompt_sha256="fixture", same_source_judge=True,
        factual_support=True, reaction_fit=True, body_style=True, continuity=True, customization=True,
        chinese_naturalness=True, responsive=True, reasons=[], unsupported_claims=[])
    monkeypatch.setattr(calibration, "review_dialogue", lambda s, t, r: r.model_copy(update={"reviews": [review]}))

    class CalibrationTeacher(FixtureTeacher):
        identity = {"model": "engineering-fixture"}

        def call(self, purpose, instruction, data, schema):
            assert "阿米娅" in instruction and "ヰ世界情緒" not in instruction
            if purpose == "calibration_alternative":
                assert data["messages"] == data["history"] and data["style_references"]
                result, call, prompt = super().call(purpose, instruction, data, schema)
                return result.model_copy(update={"content": "先歇一会儿，再一起核对这两项吧。"}), call, prompt
            return schema.model_validate({"winner": "tie", "reason": "Fixture judgment only"}), "fixture", "fixture"

    alternative, _ = calibration.reviewed_alternative(store, CalibrationTeacher(), record, "fixture-release")
    assert alternative.annotations[-1].assistant_index == 0
    assert "style_reference_id" not in alternative.annotations[-1].model_dump()
    result, _, _ = calibration.judge_pair(store, CalibrationTeacher(), record,
        {"history": [m.model_dump() for m in record.messages[:-1]], "A": "候选一", "B": "候选二"})
    assert result.winner == "tie"


def freeze_fixture(store, cfg, tmp_path):
    source = yaml.safe_load((CONFIGS / "amiya-ep08.evaluation.yaml").read_text(encoding="utf-8"))
    for purpose in ("development", "heldout"):
        for i, p in enumerate(source[purpose]["knowledge"]):
            p.update(source_id="train" if i < 5 else "test",
                     quote="第0组需要先休息，再核查物资。" if i < 5 else "第2组需要先休息，再核查物资。")
    probes = tmp_path / "probes.yaml"
    probes.write_text(yaml.safe_dump(source, allow_unicode=True), encoding="utf-8")
    root = tmp_path / "evaluation"
    freeze_character_suites(store, cfg["character"]["id"], root, probes)
    return root


def test_frozen_suites_and_experiments_use_actual_factory_schema(character_store, tmp_path):
    from lf_tools.config import Character, Evaluation
    from lf_tools.evaluation import validate_cases
    store, cfg, _ = character_store
    root = freeze_fixture(store, cfg, tmp_path)
    character = character_for(store, character_id=cfg["character"]["id"])
    for purpose in ("development", "heldout"):
        manifest = verify_suite(root / purpose)
        assert manifest["counts"] == {"primary": 100, "boundary": 40, "regression": 20}
        for filename in ("cases.jsonl", "boundary-cases.jsonl", "regression.jsonl"):
            validate_cases(read_rows(root / purpose / filename))
    case = read_rows(root / "heldout/cases.jsonl")[0]
    pack = BehaviorPack.model_validate(case["behavior_pack"])
    assert session_system(case, case["sessions"][0], {}, "empty", pack) == ""
    assert session_system(case, case["sessions"][0], {}, "full", pack).startswith("你是阿米娅")
    recipe_cfg = yaml.safe_load((CONFIGS / "amiya-ep08.recipe.yaml").read_text(encoding="utf-8"))
    recipe_cfg.update(character_id=character.id, behavior_id=character.behavior_id)
    recipe_cfg["pilot"]["reserved_suite"] = str(root / "heldout")
    recipe = Recipe.model_validate(recipe_cfg)
    output = tmp_path / "experiments"
    report = write_experiments(store, recipe, tmp_path / "factory", tmp_path / "base", output)
    assert not report["training_enabled"]
    native = yaml.safe_load((output / "sft.native.yaml").read_text())
    assert native["lora_rank"] == 16 and native["lora_alpha"] == 32
    assert native["default_system"] == "" and not native["do_train"]
    assert "adapter_name_or_path" not in native
    assert len(native["lora_target"].split(",")) == 12
    for path in output.glob("*.evaluation.yaml"):
        e = Evaluation.model_validate(yaml.safe_load(path.read_text()))
        assert e.system_mode == ("full" if path.name.startswith("B-") else "empty")
    Character.model_validate(yaml.safe_load((output / "character.yaml").read_text()))
    from lf_tools.config import Data
    exported_data = yaml.safe_load((output / "data.yaml").read_text())
    assert "empty_system_ratio" not in exported_data
    Data.model_validate(exported_data)
    plans = [type("P", (), {"id": s["id"]})() for s in quota_slots(recipe)]
    assert len(reviewable_plans(store, recipe, plans)) == 12


def test_restarting_preparation_reuses_frozen_suite_without_rewriting(character_store, tmp_path):
    store, cfg, _ = character_store
    root = freeze_fixture(store, cfg, tmp_path)
    before = {p.relative_to(root): file_hash(p) for p in root.rglob("*") if p.is_file()}
    store.put("plan", "fixture", {"id": "fixture"})
    freeze_character_suites(store, cfg["character"]["id"], root, tmp_path / "probes.yaml")
    assert before == {p.relative_to(root): file_hash(p) for p in root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="before any"):
        freeze_character_suites(store, cfg["character"]["id"], tmp_path / "new-suite", tmp_path / "probes.yaml")
    probes = yaml.safe_load((tmp_path / "probes.yaml").read_text())
    probes["heldout"]["knowledge"][0]["question"] += "改变题目"
    (tmp_path / "probes.yaml").write_text(yaml.safe_dump(probes, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError, match="inputs changed"):
        freeze_character_suites(store, cfg["character"]["id"], root, tmp_path / "probes.yaml")
