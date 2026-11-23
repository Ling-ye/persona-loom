"""Exercise the question gate through the regular pilot, export and resume code."""

import json
from types import SimpleNamespace

import pytest

from persona_data.loom.generation import TurnVerdicts
from persona_data.loom.prompt_packing import MARKER
from persona_data.loom.store import Store, read_rows, write_json
from persona_data.loom.teacher import Teacher
from persona_data.models import digest
from persona_loom.contracts import RunSpec
from persona_loom.curriculum import build_blueprint
from persona_loom.dataflow import ScenarioDraft, approved_evidence, generate_dataset
from persona_loom.question_overlap import BATCH_SIZE, REPLAN, protected_cases
from persona_loom.question_quality import CurriculumTeacher, QuestionReview, opening_errors, screen_question
from persona_loom.research import collect
from tests.unified.test_pipeline_integration import TeacherFixture
from tests.unified.test_research import NoSearch


class QuestionTeacher(TeacherFixture):
    def __init__(self, *, always_reject=False, bad_rubric=False):
        self.always_reject = always_reject
        self.bad_rubric = bad_rubric
        self.plans = []
        self.screens = 0
        self.reviews = 0

    def generate(self, prompt, schema):
        if MARKER not in prompt:
            return super().generate(prompt, schema)
        data = json.loads(prompt.split(MARKER)[1])
        if schema is ScenarioDraft:
            self.plans.append(data)
            opening = ("上次你陪我登山时说的话，还记得吗？" if not data["attempt"] else
                       "行李箱塞满了，我得先留下哪几样？" if data["card"]["split"] == "train" else
                       "我烤的草莓蛋糕有点太甜了，你觉得怎么调整？")
            return schema(opening=opening, user_goal="解决手边的小事", user_background="普通来访者",
                          emotional_cues="犹豫", development=[], ending="得到明确回复")
        if issubclass(schema, QuestionReview):
            assert schema.model_json_schema()['properties']['premise_citations']['maxItems'] == 0
            self.screens += 1
            supported = not self.always_reject and "登山" not in data["draft"]["opening"]
            return schema(realistic_request=True, skill_observable=True, answerable_from_visible_context=True,
                          supported_premises=supported, requires_canon_premise=not supported, premise_citations=[], finding="核对用户预设",
                          missing_material="" if supported else "缺少两人曾一起登山的原文")
        if "criterion_findings" in schema.model_fields:
            self.reviews += 1
            raw = super().generate(prompt, TurnVerdicts).model_dump()
            findings = [{"criterion_index": i, "message_index": 1, "demonstrated": True,
                         "quote": "并不存在的片段" if self.bad_rubric else data["original_assistant_replies"][0],
                         "reason": "对照实际回复逐项核查"}
                        for i, _ in enumerate(data["question_design"]["success_criteria"])]
            return schema(**raw, criterion_findings=findings)
        return super().generate(prompt, schema)


def prepare(root, backend):
    source = root / "input"
    source.mkdir()
    for i in range(3):
        (source / f"{i}.txt").write_text(f"独立来源{i}\n星灯：山脚有第{i}盏灯。")
    write_json(root / "identity.json", {"candidates": [{"name": "星灯", "world": "原创", "aliases": []}], "selected": 0})
    spec = RunSpec(character="星灯", world="原创", model="base", teacher_model="fixture", search_model="fixture",
                   sources=[str(source)], supplement_web=False, train_count=1, validation_count=1,
                   pilot_count=1, eval_cases_per_split=2)
    report = collect(root, spec, backend, NoSearch())
    blueprint = build_blueprint(report, spec)
    assert blueprint["ready"]
    write_json(root / "dataset-blueprint.json", blueprint)
    return spec


def test_screen_rewrite_review_and_export(tmp_path):
    backend = QuestionTeacher()
    spec = prepare(tmp_path, backend)
    generate_dataset(tmp_path, spec, backend, pilot=True)
    generate_dataset(tmp_path, spec, backend, pilot=False)
    generate_dataset(tmp_path, spec, backend, pilot=False)
    assert (backend.screens, backend.reviews) == (4, 2)
    report = json.loads((tmp_path / "dataset-question-audit.json").read_text())
    assert report["accepted"] == report["target"] == 2
    assert report["screen_rejections"] == 2
    for row in report["slots"]:
        first, second = row["screenings"]
        assert "缺少两人曾一起登山的原文" == first["review"]["missing_material"]
        assert first["draft_call"] != first["review_call"] != row["review_call"]
        assert second["accepted"] and row["result"] == "accepted"
        assert len(row["criterion_findings"]) == len(row["success_criteria"])
    assert all("颗糖" not in json.dumps(data, ensure_ascii=False) for data in backend.plans)
    assert all("recent_same_split_openings" not in data for data in backend.plans)
    assert "criterion_findings" not in (tmp_path / "records.jsonl").read_text()
    assert len(read_rows(tmp_path / "records.jsonl")) == 2


@pytest.mark.parametrize("bad_rubric", [False, True])
def test_failed_screen_or_unverifiable_execution_never_exported(tmp_path, bad_rubric):
    backend = QuestionTeacher(always_reject=not bad_rubric, bad_rubric=bad_rubric)
    spec = prepare(tmp_path, backend)
    with pytest.raises(ValueError, match="三次"):
        generate_dataset(tmp_path, spec, backend, pilot=True)
    calls = (len(backend.plans), backend.screens, backend.reviews)
    with pytest.raises(ValueError, match="三次"):
        generate_dataset(tmp_path, spec, backend, pilot=True)
    assert calls == (len(backend.plans), backend.screens, backend.reviews)
    with Store(tmp_path / "corpus", read_only=True) as store:
        assert store.objects("accepted") == []
        outcomes = store.objects("attempt_outcome")
        if bad_rubric:
            assert len(outcomes) == 3
            assert all("引用与实际消息不符" in str(r["reasons"]) for r in outcomes)
        else:
            assert outcomes == []
    assert not (tmp_path / "records.jsonl").exists()
    audit = json.loads((tmp_path / "pilot-question-audit.json").read_text())["slots"][0]
    assert audit["result"] == ("dialogue_rejected" if bad_rubric else "question_rejected")
    assert len(audit["screenings"]) == (2 if bad_rubric else 3)
    assert backend.reviews == (1 if bad_rubric else 0)


def test_first_question_comparison_includes_near_duplicates():
    previous = ["上周我给你讲过的排练临时取消，我该怎么告诉队友呢？"]
    assert opening_errors("上周我给你讲过的排练临时取消了，我该怎么告诉队友呢?", [], previous)
    assert opening_errors(" 台灯，坏了！ ", [], ["台灯坏了"])
    assert not opening_errors("台灯能修么？", [], ["台灯坏了"])

def test_mixed_use_spans_are_projected_per_split():
    rows = [
        {"id": "v", "split": "train", "uses": ["fact", "expression"], "status": "eligible"},
        {"id": "f", "split": "train", "uses": ["fact"], "status": "eligible"},
        {"id": "v", "split": "validation", "uses": ["expression"], "status": "eligible"},
    ]
    pools = {"fact": [], "voice": ["v"], "reaction": []}
    blueprint = {"splits": {"train": {"evidence_pools": pools}}}
    assert approved_evidence(rows, blueprint) == [{**rows[0], "uses": ["expression"]}]
    assert rows[0]["uses"] == ["fact", "expression"]


def test_fact_question_requires_actual_target_span(tmp_path):
    class WrongCitation:
        def call(self, purpose, instruction, data, schema):
            if schema is ScenarioDraft:
                return schema(opening="我们上次讨论的那个剧目是你写的吗？", user_goal="确认署名",
                              user_background="听众", emotional_cues="疑问", development=[], ending="结束"), "draft", ""
            return schema(realistic_request=True, skill_observable=True, answerable_from_visible_context=True,
                          supported_premises=True, requires_canon_premise=True, finding="认为能核对署名",
                          premise_citations=[{"evidence_id": "style", "quote": "我想想。"}],
                          missing_material=""), "review", ""

    character = SimpleNamespace(name="星灯", aliases=[], world="原创", default_interlocutor="路人", canon_cutoff="")
    with Store(tmp_path / "corpus") as store:
        with pytest.raises(ValueError, match="知识目标对应的事实原文"):
            screen_question(store, WrongCitation(), plan_id="s", run_key="r",
                            card={"split": "train", "primary_fact_id": "work"},
                            evidence=[{"id": "work", "uses": ["fact"], "quote": "该剧的署名是星灯。"},
                                      {"id": "style", "uses": ["expression"], "quote": "我想想。"}],
                            character=character, all_plans={}, eval_cases=[], schema=ScenarioDraft)
        assert len(store.objects("question_screen")) == 3

def test_final_eval_leakage_veto_precedes_export(tmp_path, monkeypatch):
    from lf_tools import data

    backend = QuestionTeacher()
    spec = prepare(tmp_path, backend)
    actual_overlap_report = data.overlap_report

    def reject_test_overlap(rows):
        if any(row["split"] == "test" for row in rows):
            raise ValueError("冻结评测用户序列重叠")
        return actual_overlap_report(rows)

    monkeypatch.setattr(data, "overlap_report", reject_test_overlap)
    with pytest.raises(ValueError, match="评测用户序列重叠"):
        generate_dataset(tmp_path, spec, backend, pilot=False)
    assert not (tmp_path / "records.jsonl").exists()

def test_semantic_veto_rewrites_real_paraphrase_without_disclosing_frozen_item(tmp_path):
    frozen = "你是在什么时间、哪场演出结束后，开始觉得‘色彩’能够概括这张专辑的？"
    paraphrase = "关于专辑《色彩》，你是什么时候觉得‘色彩’这个词能概括整张专辑的？简单说一下当时的节点就好。"
    transfer = "我把‘演出的标题来自专辑’写进了节目单，你能帮我核对这句因果关系，改成有把握的一句吗？"
    fact = {"id": "album", "uses": ["fact"], "quote": "在演出结束后，我才觉得色彩可以概括这张专辑。"}
    eval_cases = [{"id": "protected-dev-1", "users": [frozen], "group_id": "development:1", "evidence_ids": ["album"]}]
    prior = {"val": {"id": "val", "split": "validation", "opening": "这一行日期需要换一种写法，你会怎么标？",
                     "evidence_ids": ["album"]}}
    private = "审核员机密分析：提问所需作答相同"

    class IsolatedJudge:
        def __init__(self):
            self.identity = {"model": "fixture", "backend": "test"}
            self.planning = []
            self.comparisons = 0

        def generate(self, prompt, schema):
            data = json.loads(prompt.split(MARKER)[1])
            if schema is ScenarioDraft:
                self.planning.append(data)
                return schema(opening=paraphrase if len(self.planning) == 1 else transfer,
                              user_goal="核对一条陈述", user_background="编辑", development=[], emotional_cues="求证", ending="结束")
            if issubclass(schema, QuestionReview):
                return schema(realistic_request=True, skill_observable=True, answerable_from_visible_context=True,
                              supported_premises=True, requires_canon_premise=True,
                              premise_citations=[{"evidence_id": "album", "quote": fact["quote"]}],
                              finding="核对原文", missing_material="")
            assert schema.__name__ == "SemanticOverlapReview"
            self.comparisons += 1
            assert any(row["users"] == [frozen] for row in data["protected"])
            return schema(comparisons=[{"index": row["index"],
                    "relation": "same_task" if row["users"] == [frozen] and data["proposal"]["opening"] == paraphrase else "distinct_task",
                    "reason": private} for row in data["protected"]])

    backend = IsolatedJudge()
    role = SimpleNamespace(name="星灯", aliases=[], world="原创", default_interlocutor="听众", canon_cutoff="")
    assert not opening_errors(paraphrase, [], [frozen])
    with Store(tmp_path / "corpus") as store:
        for _ in range(2):
            draft = screen_question(store, Teacher(store, backend), plan_id="current", run_key="run",
                                    card={"split": "train", "primary_fact_id": "album"}, character=role, evidence=[fact],
                                    all_plans=prior, eval_cases=eval_cases, schema=ScenarioDraft)
            assert draft.opening == transfer
        checks = sorted(store.objects("question_overlap"), key=lambda r: r["attempt"])
        assert [r["status"] for r in checks] == ["same_task", "clear"]
        assert checks[0]["matches"] == ["protected-dev-1"]
        assert checks[0]["frozen_eval_ids"] == ["protected-dev-1"]
        assert checks[1]["selected_ids"] == checks[1]["checked_ids"] == ["protected-dev-1", "val"]
        assert checks[1]["exposure"] == "restricted_reviewer_only"
    assert backend.comparisons == len(backend.planning) == 2
    assert backend.planning[1]["previous_drafts"] == [{"opening": paraphrase, "issues": [REPLAN]}]
    public = json.dumps(backend.planning, ensure_ascii=False)
    assert all(hidden not in public for hidden in (frozen, private, "protected-dev-1", prior["val"]["opening"]))


def test_retrieval_keeps_all_same_fact_and_selects_related_cross_partition_questions():
    draft = SimpleNamespace(opening="你什么时候觉得色彩能概括这张专辑的？")
    rows = [{"id": f"f{i}", "users": [f"测试的第{i}个用户话题"], "group_id": "heldout:1", "evidence_ids": ["fact"]}
            for i in range(BATCH_SIZE + 3)]
    rows.append({"id": "lexical", "users": ["哪场演出后，你觉得色彩能够概括整张专辑呢？"],
                 "group_id": "development:2", "evidence_ids": []})
    rows.append({"id": "irrelevant", "users": ["你好！"], "group_id": "development:3", "evidence_ids": []})
    found = protected_cases(draft, {"fact"}, "slot", {}, rows)
    assert {r["id"] for r in found} == {r["id"] for r in rows if r["id"] != "irrelevant"}

def test_pre_guard_approved_blueprint_pilot_is_checked_before_reuse(tmp_path):
    plan = SimpleNamespace(run_fingerprint="old", id="slot", opening="你是从哪一场演出开始决定专辑名字的？",
                           user_goal="追问命名时间", development=[])
    cases = [{"id": "fixed", "users": ["你是何时决定专辑标题的？"], "group_id": "development:0", "evidence_ids": ["album"]}]

    class SameTaskTeacher:
        def __init__(self):
            self.identity = {"model": "fixture"}
            self.calls = 0

        def generate(self, prompt, schema):
            self.calls += 1
            return schema(comparisons=[{"index": 0, "relation": "same_task", "reason": "所问均为命名的时间。"}])

    with Store(tmp_path / "corpus") as store:
        old_screen = {"accepted": True, "opening": plan.opening, "review": {"finding": "原审核通过"}}
        key = digest(["old", "slot", 0])
        store.put("question_screen", key, old_screen)
        backend = SameTaskTeacher()
        teacher = CurriculumTeacher(store, backend, {}, [{"id": "album", "uses": ["fact"]}])
        for _ in range(2):
            with pytest.raises(ValueError, match="历史试样未通过语义隔离"):
                teacher.bind_screening(plan, {}, cases)
        assert store.get("question_screen", key) == old_screen
        assert store.objects("question_overlap")[0]["matches"] == ["fixed"]
        assert backend.calls == 1

def test_duplicated_criterion_retries_scoring_without_regenerating_transcript(tmp_path):
    class RubricRetryTeacher(QuestionTeacher):
        def __init__(self):
            super().__init__()
            self.review_inputs = []

        def generate(self, prompt, schema):
            result = super().generate(prompt, schema)
            if "criterion_findings" in schema.model_fields:
                self.review_inputs.append(json.loads(prompt.split(MARKER)[1]))
                if self.reviews == 1:
                    result.criterion_findings[1].criterion_index = 0
            return result

    backend = RubricRetryTeacher()
    spec = prepare(tmp_path, backend)
    generate_dataset(tmp_path, spec, backend, pilot=True)
    first, retry = backend.review_inputs
    assert first["messages"] == retry["messages"]
    assert retry["invalid_criterion_indices"] == [0, 0, 2]
    assert [item["criterion_index"] for item in retry["numbered_criteria"]] == [0, 1, 2]
    with Store(tmp_path / "corpus", read_only=True) as store:
        assert len(store.objects("generated")) == len(store.objects("accepted")) == 1
        assert len([r for r in store.objects("teacher_call") if r["purpose"] == "independent_review"]) == 2
