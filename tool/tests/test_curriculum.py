import copy
import json

import pytest
import yaml

from persona_data.curriculum import (
    CurriculumBatch,
    CurriculumCandidate,
    CurriculumReviews,
    CurriculumTurn,
    assemble,
    build_lock,
    load_recipe,
    load_sources,
    make_plan,
    run_curriculum,
    validate_candidate,
)
from persona_data.models import digest


@pytest.fixture
def recipe_path(tmp_path):
    cards = [
        {"card_id": "fact1", "character_id": "original", "kind": "fact", "meaning_zh": "原创人物喜欢画小鸟。",
         "attribution": "first_person", "topics": ["drawing"]},
        {"card_id": "style1", "character_id": "original", "kind": "style", "meaning_zh": "适时修正措辞。",
         "attribution": "first_person", "topics": ["creative"]},
    ]
    (tmp_path/"cards.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False)+"\n" for c in cards))
    lines = [{"id": f"l{i}", "text": f"原创测试歌第{i}句", "title": f"原创歌曲{i}"} for i in range(4)]
    (tmp_path/"bank.json").write_text(json.dumps({"character": "original", "lines": lines}, ensure_ascii=False))
    recipe = {
        "schema_version": 1, "character": {"id": "original", "name": "原创人物", "system_prompt": "你在扮演原创人物。"},
        "seed": 42, "sources": {"evidence_cards": "cards.jsonl", "lyric_bank": "bank.json"},
        "teacher": {"model": "fake"},
        "generation": {"batch_size": 2, "parallel_batches": 2, "max_retries_per_slot": 1},
        "quality": {"ah_opening_max_rate": .1},
        "splits": {
            "train": [{"topic": "daily", "conversations": 2, "turns": 3, "scenario_family": "daily_train",
                       "scenario_brief": "共同画一张小鸟卡片，后续回应用户改变的颜色想法。"}],
            "validation": [{"topic": "daily", "conversations": 1, "turns": 1, "scenario_family": "daily_val",
                            "scenario_brief": "听众讨论纸雕，与画卡片不同。"}],
        },
    }
    path = tmp_path/"recipe.yaml"
    path.write_text(yaml.safe_dump(recipe, allow_unicode=True))
    return path


class FakeTeacher:
    def __init__(self, reject=False):
        self.calls = []
        self.reject = reject

    def generate(self, prompt, schema):
        self.calls.append((prompt, schema.__name__))
        payload = json.loads(prompt.split("\n", 1)[1])
        if schema is CurriculumBatch:
            samples = []
            for slot in payload["slots"]:
                turns = []
                for i in range(slot["turns"]):
                    key = digest([slot["slot_id"], i])
                    title = next(line["title"] for line in payload["lyric_bank"] if line["id"] == slot["lyric_ids"][i])
                    user = "原创情境" + key[:20] + (title if slot["topic"] == "lyric_recall" else "")
                    turns.append({"user": user,
                                  "body": "自己的具体想法" + key[20:50],
                                  "lyric_id": slot["lyric_ids"][i], "evidence_ids": [], "style_ids": []})
                samples.append({"slot_id": slot["slot_id"], "scenario_summary": digest(slot["slot_id"]), "turns": turns})
            return CurriculumBatch(samples=samples)
        assert schema is CurriculumReviews
        return CurriculumReviews(reviews=[{
            "slot_id": row["slot_id"], "accepted": not self.reject,
            "grounding": 2 if self.reject else 5, "naturalness": 5, "persona_fit": 5,
            "continuity": 5, "lyric_fit": 5, "unsupported_claims": ["未支持事实"] if self.reject else [],
            "reason": "原创结构化测试",
        } for row in payload["candidates"]])


def test_deterministic_plan_exact_quota_and_no_cross_family(recipe_path):
    recipe = load_recipe(recipe_path)
    sources = load_sources(recipe)
    first = make_plan(recipe, sources)
    assert first == make_plan(recipe, sources)
    assert len(first["slots"]) == 3
    assert [s["turns"] for s in first["slots"]] == [3, 3, 1]
    assert sum(sum(s["allow_ah"]) for s in first["slots"]) == 0
    assert all(len(set(s["lyric_ids"])) == s["turns"] for s in first["slots"])
    recipe["splits"]["validation"][0]["scenario_family"] = "daily_train"
    recipe_path.write_text(yaml.safe_dump(recipe))
    with pytest.raises(ValueError, match="cannot cross"):
        load_recipe(recipe_path)


def test_recipe_never_accepts_test_inputs(recipe_path):
    recipe = yaml.safe_load(recipe_path.read_text())
    recipe["sources"]["sealed_test"] = "do-not-read.json"
    recipe_path.write_text(yaml.safe_dump(recipe))
    with pytest.raises(ValueError, match="sealed"):
        load_recipe(recipe_path)


def test_cross_character_card_and_bank_rejected(recipe_path):
    recipe = load_recipe(recipe_path)
    card_path = recipe_path.parent/"cards.jsonl"
    cards = [json.loads(line) for line in card_path.read_text().splitlines()]
    cards[0]["character_id"] = "foreign"
    card_path.write_text("\n".join(json.dumps(c) for c in cards))
    with pytest.raises(ValueError, match="Foreign"):
        load_sources(recipe)
    cards[0]["character_id"] = "original"
    card_path.write_text("\n".join(json.dumps(c) for c in cards))
    bank_path = recipe_path.parent/"bank.json"
    bank = json.loads(bank_path.read_text())
    bank["character"] = "foreign"
    bank_path.write_text(json.dumps(bank))
    with pytest.raises(ValueError, match="another character"):
        load_sources(recipe)


def test_non_first_person_style_rejected(recipe_path):
    recipe = load_recipe(recipe_path)
    path = recipe_path.parent/"cards.jsonl"
    cards = [json.loads(line) for line in path.read_text().splitlines()]
    cards[1]["attribution"] = "unknown"
    path.write_text("\n".join(json.dumps(c) for c in cards))
    with pytest.raises(ValueError, match="first-person"):
        load_sources(recipe)


def test_free_daily_style_empty_and_ah_enforced(recipe_path):
    recipe = load_recipe(recipe_path)
    sources = load_sources(recipe)
    slot = make_plan(recipe, sources)["slots"][0]
    candidate = CurriculumCandidate(slot_id=slot["slot_id"], scenario_summary="原创场景",
        turns=[CurriculumTurn(user="今天画了一只小鸟。", body="蓝色的小翅膀很轻巧。", lyric_id=e,
                              evidence_ids=[], style_ids=[]) for e in slot["lyric_ids"]])
    assert validate_candidate(candidate, slot, recipe, sources) == []
    candidate.turns[0].body = "啊，蓝色的小翅膀很轻巧。"
    assert "ah_opening_quota" in validate_candidate(candidate, slot, recipe, sources)
    candidate.turns[0].body = "正常的原创测试正文。"
    candidate.turns[0].evidence_ids = ["not_allowed"]
    assert "foreign_fact_ids" in validate_candidate(candidate, slot, recipe, sources)


def test_assigned_lyrics_cannot_be_swapped_or_copied_in_body(recipe_path):
    recipe = load_recipe(recipe_path)
    sources = load_sources(recipe)
    slot = make_plan(recipe, sources)["slots"][0]
    candidate = CurriculumCandidate(slot_id=slot["slot_id"], scenario_summary="原创场景",
        turns=[CurriculumTurn(user="纸雕作品完成了。", body="正常的原创测试正文。", lyric_id=e,
                              evidence_ids=[], style_ids=[]) for e in slot["lyric_ids"]])
    candidate.turns[0].lyric_id = "invented"
    candidate.turns[0].body += sources["lines"]["l0"]["text"]
    errors = validate_candidate(candidate, slot, recipe, sources)
    assert "lyric_not_in_turn_options" in errors and "lyric_copied_in_body" in errors


def test_resumable_build_exact_export_and_immutable_completion(recipe_path, tmp_path):
    output = tmp_path/"output"
    teacher = FakeTeacher()
    partial = run_curriculum(recipe_path, output, teacher=teacher, max_new=1)
    assert partial["status"] == "partial" and partial["accepted"] == 1
    complete = run_curriculum(recipe_path, output, teacher=teacher)
    assert complete["status"] == "complete" and complete["counts"] == {"train": 2, "validation": 1}
    rows = json.loads((output/"review.json").read_text())
    assert all(row["synthetic"] and not row["human_reviewed"] for row in rows)
    assert all(row["messages"][0]["content"] == "你在扮演原创人物。" for row in rows)
    for row in rows:
        answers = [m["content"] for m in row["messages"] if m["role"] == "assistant"]
        assert all(text.endswith("\n♪ "+line["text"]) for text, line in zip(answers, row["lyrics"]))
    count = len(teacher.calls)
    before = (output/"manifest.json").read_bytes()
    assert run_curriculum(recipe_path, output, teacher=teacher) == complete
    assert len(teacher.calls) == count and (output/"manifest.json").read_bytes() == before


def test_semantic_rejection_persisted_no_forced_filling(recipe_path, tmp_path):
    output = tmp_path/"reject"
    report = run_curriculum(recipe_path, output, teacher=FakeTeacher(reject=True))
    assert report["status"] == "partial" and report["accepted"] == 0 and len(report["gaps"]) == 3
    state = json.loads((output/"state.json").read_text())
    assert all(len(a) == 2 for a in state["attempts"].values())
    assert all("semantic_review_rejected" in a[-1]["errors"] for a in state["attempts"].values())
    assert all(a[-1]["review"]["unsupported_claims"] for a in state["attempts"].values())


def test_plan_only_never_calls_teacher_and_changed_input_refused(recipe_path, tmp_path):
    output = tmp_path/"planned"
    teacher = FakeTeacher()
    report = run_curriculum(recipe_path, output, teacher=teacher, plan_only=True)
    assert report["accepted"] == 0 and not teacher.calls
    cards = recipe_path.parent/"cards.jsonl"
    cards.write_text(cards.read_text()+"\n")
    with pytest.raises(ValueError, match="inputs changed"):
        run_curriculum(recipe_path, output, teacher=teacher)


def test_os_lock_rejects_live_concurrent_builder(tmp_path):
    with build_lock(tmp_path):
        with pytest.raises((BlockingIOError, OSError)):
            with build_lock(tmp_path):
                pass


def test_interrupted_attempts_resume_without_spending_retry_budget(recipe_path, tmp_path):
    output = tmp_path/"interrupted"
    run_curriculum(recipe_path, output, teacher=FakeTeacher(), plan_only=True)
    path = output/"state.json"
    state = json.loads(path.read_text())
    state["attempts"]["train-01-0001"] = [{"status": "running"}, {"status": "running"}]
    path.write_text(json.dumps(state))
    report = run_curriculum(recipe_path, output, teacher=FakeTeacher())
    assert report["status"] == "complete"
    attempts = json.loads(path.read_text())["attempts"]["train-01-0001"]
    assert [a["status"] for a in attempts] == ["interrupted", "interrupted", "accepted"]


def test_human_review_html_escapes_untrusted_content(recipe_path, tmp_path):
    recipe = yaml.safe_load(recipe_path.read_text())
    recipe["character"]["system_prompt"] = "<script>alert(1)</script>"
    recipe_path.write_text(yaml.safe_dump(recipe))
    output = tmp_path/"html"
    run_curriculum(recipe_path, output, teacher=FakeTeacher())
    text = (output/"review.html").read_text()
    assert "<script>" not in text and "&lt;script&gt;" in text


def test_fact_requirements_cannot_be_satisfied_by_style_only(recipe_path):
    recipe = load_recipe(recipe_path)
    sources = load_sources(recipe)
    recipe["splits"]["train"][0].update(topic="relationship", style_ids=["style1"])
    with pytest.raises(ValueError, match="Required evidence"):
        make_plan(recipe, sources)


def test_lyric_recall_instructions_and_bank_metadata_reach_teacher(recipe_path, tmp_path):
    recipe = yaml.safe_load(recipe_path.read_text())
    recipe["splits"]["train"][0]["topic"] = "lyric_recall"
    recipe_path.write_text(yaml.safe_dump(recipe))
    teacher = FakeTeacher()
    run_curriculum(recipe_path, tmp_path/"recall", teacher=teacher)
    generated_prompts = [p for p, schema in teacher.calls if schema == "CurriculumBatch"]
    assert all("topic=lyric_recall" in p and "title" in p for p in generated_prompts)
    assert all("body" in p and "style_ids允许为空" in p for p in generated_prompts)


def test_inputs_not_mutated(recipe_path):
    recipe = load_recipe(recipe_path)
    sources = load_sources(recipe)
    before = copy.deepcopy((recipe, sources))
    make_plan(recipe, sources)
    assert (recipe, sources) == before



def test_heldout_partition_refused_before_teacher(recipe_path):
    recipe = load_recipe(recipe_path)
    path = recipe_path.parent/"cards.jsonl"
    cards = [json.loads(line) for line in path.read_text().splitlines()]
    cards[0]["training_partition"] = "heldout"
    path.write_text("\n".join(json.dumps(c) for c in cards))
    with pytest.raises(ValueError, match="heldout"):
        load_sources(recipe)


def test_no_empty_fact_selection_from_zero_per_slot(recipe_path):
    recipe = load_recipe(recipe_path)
    recipe["splits"]["train"][0].update(evidence_ids=["fact1"], evidence_per_slot=0)
    with pytest.raises(ValueError, match="positive"):
        make_plan(recipe, load_sources(recipe))


def test_code_fingerprint_is_preserved(recipe_path, tmp_path):
    result = run_curriculum(recipe_path, tmp_path/"fingerprint", teacher=FakeTeacher())
    assert len(result["builder_sha256"]) == 64
    assert result["builder_sha256"] == json.loads((tmp_path/"fingerprint/state.json").read_text())["builder_sha256"]


def test_reply_repetition_within_arc_rejected(recipe_path):
    recipe = load_recipe(recipe_path)
    sources = load_sources(recipe)
    slot = make_plan(recipe, sources)["slots"][0]
    candidate = CurriculumCandidate(slot_id=slot["slot_id"], scenario_summary="原创场景",
        turns=[CurriculumTurn(user="不同的提问"+str(i), body="这是完全一样的较长回复正文，缺少多轮变化。",
                              lyric_id=e, evidence_ids=[], style_ids=[]) for i, e in enumerate(slot["lyric_ids"])])
    assert "repeated_body_within_conversation" in validate_candidate(candidate, slot, recipe, sources)



def test_alternative_allowed_and_assembly_exact(recipe_path):
    recipe = load_recipe(recipe_path)
    sources = load_sources(recipe)
    slot = make_plan(recipe, sources)["slots"][-1]
    chosen = slot["lyric_options"][0][1]
    candidate = CurriculumCandidate(slot_id=slot["slot_id"], scenario_summary="独立原创情境",
        turns=[CurriculumTurn(user="我想讨论新的纸艺想法。", body="这个镂空边缘很有趣。",
                              lyric_id=chosen, evidence_ids=[], style_ids=[])])
    assert chosen != slot["lyric_ids"][0]
    assert validate_candidate(candidate, slot, recipe, sources) == []
    result = assemble(candidate, slot, recipe, sources, {}, {})
    assert result["messages"][-1]["content"].endswith("\n♪ "+sources["lines"][chosen]["text"])
    assert result["lyrics"][0]["id"] == chosen


def test_options_deterministic_and_pool_bounded(recipe_path):
    recipe = load_recipe(recipe_path)
    recipe["splits"]["train"][0]["lyric_option_ids"] = ["l0", "l1", "l2"]
    recipe["splits"]["train"][0]["lyric_options_per_turn"] = 3
    sources = load_sources(recipe)
    first = make_plan(recipe, sources)
    assert first == make_plan(recipe, sources)
    for slot in first["slots"][:2]:
        for preferred, menu in zip(slot["lyric_ids"], slot["lyric_options"]):
            assert menu[0] == preferred and 2 <= len(menu) <= 3
            assert set(menu) <= {preferred, "l0", "l1", "l2"}


@pytest.mark.parametrize("change", [
    {"lyric_option_ids": ["unknown"]},
    {"lyric_option_ids": ["l0", "l0"]},
    {"lyric_options_per_turn": 5},
    {"lyric_options_per_turn": 1},
])
def test_bad_options_rejected(recipe_path, change):
    recipe = load_recipe(recipe_path)
    recipe["splits"]["train"][0].update(change)
    with pytest.raises(ValueError, match="options"):
        make_plan(recipe, load_sources(recipe))


def test_lyric_recall_remains_fixed_and_title_required(recipe_path):
    recipe = load_recipe(recipe_path)
    recipe["splits"]["validation"][0]["topic"] = "lyric_recall"
    sources = load_sources(recipe)
    slot = make_plan(recipe, sources)["slots"][-1]
    assert slot["lyric_options"] == [[slot["lyric_ids"][0]]]
    candidate = CurriculumCandidate(slot_id=slot["slot_id"], scenario_summary="点歌",
        turns=[CurriculumTurn(user="随便唱一首歌吧。", body="这句可以唱给你听。",
                              lyric_id=slot["lyric_ids"][0], evidence_ids=[], style_ids=[])])
    assert "lyric_recall_wrong_song" in validate_candidate(candidate, slot, recipe, sources)


def test_train_only_exports_no_dummy_validation(recipe_path, tmp_path):
    recipe = yaml.safe_load(recipe_path.read_text())
    del recipe["splits"]["validation"]
    recipe_path.write_text(yaml.safe_dump(recipe))
    output = tmp_path/"trainonly"
    result = run_curriculum(recipe_path, output, teacher=FakeTeacher())
    assert result["status"] == "complete" and result["counts"] == {"train": 2}
    assert result["validation_present"] is False
    assert set(json.loads((output/"dataset_info.json").read_text())) == {"persona_train"}
    assert (output/"validation.jsonl").read_text() == ""


def test_unrequested_source_narration_rejected_but_requested_source_allowed(recipe_path):
    recipe = load_recipe(recipe_path)
    sources = load_sources(recipe)
    slot = make_plan(recipe, sources)["slots"][-1]
    candidate = CurriculumCandidate(slot_id=slot["slot_id"], scenario_summary="当前设定",
        turns=[CurriculumTurn(user="这个画面你会选什么颜色？",
                              body="我在2024年的公开访谈里提过这个。",
                              lyric_id=slot["lyric_ids"][0], evidence_ids=[], style_ids=[])])
    assert "unrequested_source_narration" in validate_candidate(candidate, slot, recipe, sources)
    candidate.turns[0].user = "你在那次公开访谈里说了什么？"
    assert "unrequested_source_narration" not in validate_candidate(candidate, slot, recipe, sources)


def test_review_feedback_contains_actionable_reasons(recipe_path, tmp_path):
    class RejectFirst(FakeTeacher):
        def __init__(self):
            super().__init__()
            self.reviewed = set()

        def generate(self, prompt, schema):
            result = super().generate(prompt, schema)
            if schema is CurriculumReviews:
                for review in result.reviews:
                    if review.slot_id not in self.reviewed:
                        review.accepted = False
                        review.grounding = 2
                        review.reason = "请不要把这次配色建议声称为过去公开经历。"
                        review.unsupported_claims = ["把原创当场选择声称为旧访谈"]
                        self.reviewed.add(review.slot_id)
            return result
    teacher = RejectFirst()
    result = run_curriculum(recipe_path, tmp_path/"feedback", teacher=teacher)
    assert result["status"] == "complete"
    payloads = [json.loads(p.split("\n", 1)[1]) for p, schema in teacher.calls if schema == "CurriculumBatch"]
    feedback = [entry for p in payloads for entry in p["retry_feedback"].values() if entry["review_reason"]]
    assert feedback
    assert all(entry["unsupported_claims"] == ["把原创当场选择声称为旧访谈"] for entry in feedback)
    assert all("过去公开经历" in entry["review_reason"] for entry in feedback)


def test_review_distinguishes_singing_quotes_and_situated_choices(recipe_path, tmp_path):
    teacher = FakeTeacher()
    run_curriculum(recipe_path, tmp_path/"boundaries", teacher=teacher)
    review_prompts = [p for p, schema in teacher.calls if schema == "CurriculumReviews"]
    generation_prompts = [p for p, schema in teacher.calls if schema == "CurriculumBatch"]
    assert all("不是关于现实行程" in p and "不要求证明真人曾说过" in p for p in review_prompts)
    assert all("不主动给课程、步骤" in p and "只是均衡曝光的首选提示" in p for p in generation_prompts)



def test_fact_rehearsal_same_answer_allowed_for_different_question_purpose():
    from persona_data.curriculum import _duplicate
    first = CurriculumCandidate(slot_id="a", scenario_summary="补全歌单的词曲署名",
        turns=[CurriculumTurn(user="帮我给歌单补上甲曲词作者。", body="词作者是原创角色小甲。", lyric_id="l0",
                              evidence_ids=["f"], style_ids=[])])
    second = CurriculumCandidate(slot_id="b", scenario_summary="核对收藏卡是否误写作者",
        turns=[CurriculumTurn(user="这张收藏卡是不是把甲曲的词作者写错了？", body="词作者是原创角色小甲。",
                              lyric_id="l0", evidence_ids=["f"], style_ids=[])])
    previous = [{"candidate": first.model_dump(), "split": "train", "topic": "known_facts"}]
    assert _duplicate(second, previous, .78, {"topic": "known_facts", "split": "train"}) is None
    assert _duplicate(first, previous, .78, {"topic": "known_facts", "split": "train"}) == "duplicate_conversation"


def test_rehearsal_never_bypasses_exact_user_dedup():
    from persona_data.curriculum import _duplicate
    first = CurriculumCandidate(slot_id="a", scenario_summary="原创点歌",
        turns=[CurriculumTurn(user="唱一句原创歌好吗？", body="当然可以。", lyric_id="l0", evidence_ids=[], style_ids=[])])
    second = first.model_copy(deep=True)
    second.slot_id = "b"
    second.turns[0].body = "这句送给你。"
    previous = [{"candidate": first.model_dump(), "split": "train", "topic": "lyric_recall"}]
    assert _duplicate(second, previous, .78, {"topic": "lyric_recall", "split": "train"}) == "duplicate_input_context"


def test_short_daily_phrase_repeats_bounded_not_automatically_rejected():
    from persona_data.curriculum import _duplicate
    candidate = CurriculumCandidate(slot_id="new", scenario_summary="从不同的窗户看雨后天空",
        turns=[CurriculumTurn(user="现在窗外的云散开了。", body="这个变化真有趣。", lyric_id="l0",
                              evidence_ids=[], style_ids=[])])
    previous = []
    for number, summary in enumerate(["讨论小纸船", "看猫打盹", "敲击杯子听声音"]):
        old = candidate.model_copy(deep=True)
        old.turns[0].user = "不同的现场分享"+str(number)
        old.scenario_summary = summary
        previous.append({"candidate": old.model_dump(), "split": "train", "topic": "daily_shared"})
    assert _duplicate(candidate, previous[:2], .78, {"topic": "daily_shared", "split": "train"}) is None
    assert _duplicate(candidate, previous, .78, {"topic": "daily_shared", "split": "train"}) == "duplicate_body"


def test_rehearsal_cross_split_near_question_still_rejected():
    from persona_data.curriculum import _duplicate
    original = CurriculumCandidate(slot_id="a", scenario_summary="作者名单",
        turns=[CurriculumTurn(user="请完整告诉我这首原创歌曲的作词作曲编曲和演唱分别是谁",
                              body="这是完整且正确的署名。", lyric_id="l0", evidence_ids=["f"], style_ids=[])])
    revised = original.model_copy(deep=True)
    revised.slot_id = "b"
    revised.turns[0].user += "呢"
    revised.turns[0].body = "相同知识的另一种表达。"
    previous = [{"candidate": original.model_dump(), "split": "train", "topic": "known_facts"}]
    assert _duplicate(revised, previous, .78, {"topic": "known_facts", "split": "validation"}) == "cross_split_near_input"



def test_generic_followup_not_duplicate_with_different_history():
    from persona_data.curriculum import _duplicate
    first = CurriculumCandidate(slot_id="a", scenario_summary="给纸船配色",
        turns=[CurriculumTurn(user="纸船先用蓝色。", body="蓝色与白边可以搭配。", lyric_id="l0", evidence_ids=[], style_ids=[]),
               CurriculumTurn(user="然后呢？", body="再画一道小波浪。", lyric_id="l1", evidence_ids=[], style_ids=[])])
    second = CurriculumCandidate(slot_id="b", scenario_summary="安排音效练习",
        turns=[CurriculumTurn(user="我想练一个低音效果。", body="先听一下空杯子的敲击声。", lyric_id="l0", evidence_ids=[], style_ids=[]),
               CurriculumTurn(user="然后呢？", body="换成盛水的杯子比较音高。", lyric_id="l1", evidence_ids=[], style_ids=[])])
    previous = [{"candidate": first.model_dump(), "split": "train", "topic": "daily_shared"}]
    assert _duplicate(second, previous, .78, {"topic": "daily_shared", "split": "train"}) is None
    assert _duplicate(second, previous, .78, {"topic": "daily_shared", "split": "validation"}) is None
