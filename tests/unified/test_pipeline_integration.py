"""Offline contract test through the real evidence, generation, audit and export code."""
import json
from types import SimpleNamespace
import pytest

from persona_data.loom.prompt_packing import MARKER
from persona_data.loom.store import Store, read_rows, write_json
from persona_data.models import AdapterError
from persona_loom.contracts import RunSpec
from persona_loom.dataflow import RoleDraft, EvalSuite, ScenarioDraft, generate_dataset, verify_corpus
from persona_loom.research import collect
from persona_loom.review_summary import review_summary
from tests.unified.test_research import Extractor, NoSearch


class TeacherFixture(Extractor):
    identity = {"backend": "offline_test", "model": "fixture"}
    config = SimpleNamespace(model="fixture", reasoning_effort=None, service_tier=None)

    def usage(self):
        return {"requests": 0, "fixture": True}

    def generate(self, prompt, schema):
        assert "ヰ世界情緒" not in prompt
        if schema is RoleDraft:
            return schema(expression_rules=["温和、具体地回应"], boundaries=["不编造未知经历"])
        if schema is EvalSuite:
            return schema.model_validate({s: [
                {"category":"general","users":[f"{s}：四颗糖吃掉一颗后还剩多少？"],
                 "evidence_ids":[],"knowledge_status":"not_applicable"},
                {"category":"memory","users":[f"{s}：我把一个紫色风铃放在窗边了。"],
                 "evidence_ids":[],"knowledge_status":"not_applicable"}] for s in ("development","heldout")})
        if schema is ScenarioDraft:
            data = json.loads(prompt.split("\n",1)[1])
            opening = ("帮我想一个整理行李的顺序。" if ":train:" in data["slot"]
                       else "我做的草莓蛋糕有点太甜了。")
            return schema(opening=opening,user_goal="获得具体回应",user_background="新认识",
                          emotional_cues="平静",development=[],ending="自然结束")
        if MARKER not in prompt:
            return super().generate(prompt, schema)
        data = json.loads(prompt.split(MARKER,1)[1])
        if "turns" in schema.model_fields:
            ref, evidence = next(iter(data["style_references"].items()))
            return schema.model_validate({"turns":[{
                **{k:True for k in ("factual_support","reaction_fit","body_style","continuity",
                    "customization","chinese_naturalness","responsive","memory_consistency")},
                "assistant_index":0,"history_used":[],"continuity_explanation":"回应当前用户",
                "reasons":[],"unsupported_claims":[],
                "style_comparison":{"reference_id":ref,"source_quote":evidence["quote"],
                    "reply_quote":data["body_without_markers"][0],"comparison":"具体温和的回应"}}]})
        content = "先把必需品放在一起，再看看还缺什么吧。" if "行李" in prompt else "下次可以少放一些糖，再尝尝看。"
        return schema.model_validate(dict(content=content,public_claims=[],lyric_song_id=None,
            lyric_text=None,traits=[],distinctive_trait=None,style_reference_id="S01",expression_action="温和建议"))


class RepairingTeacherFixture(TeacherFixture):
    def __init__(self):
        self.review_count = 0
        self.feedback_seen = []

    def generate(self, prompt, schema):
        if MARKER in prompt:
            data = json.loads(prompt.split(MARKER, 1)[1])
            if "content" in schema.model_fields:
                self.feedback_seen.append(data.get("previous_attempt_feedback", []))
            result = super().generate(prompt, schema)
            if "content" in schema.model_fields and data.get("previous_attempt_feedback"):
                result.content += "可以先列个清单。"
            if "turns" in schema.model_fields:
                self.review_count += 1
                if self.review_count == 1:
                    result.turns[0].customization = False
                    result.turns[0].reasons = ["The reply missed the user's concrete request."]
            return result
        return super().generate(prompt, schema)


class MalformedReviewFixture(TeacherFixture):
    def __init__(self):
        self.review_count = 0

    def generate(self, prompt, schema):
        result = super().generate(prompt, schema)
        if MARKER in prompt and "turns" in schema.model_fields:
            self.review_count += 1
            if self.review_count == 1:
                result.turns[0].style_comparison.reply_quote = "This quote is absent from the reply."
        return result


def test_protocol_retry_limit_survives_resume(tmp_path, monkeypatch):
    from persona_loom.dataflow import REVIEW_PROTOCOL_VERSION, review_with_protocol_retries
    calls = []

    def invalid(store, teacher, record):
        calls.append(record.id)
        store.put("review_protocol_failure", str(len(calls)), {
            "record_id": record.id, "protocol_version": REVIEW_PROTOCOL_VERSION})
        raise AdapterError("review_protocol", "invalid history index", retryable=True)

    monkeypatch.setattr("persona_loom.dataflow.review_dialogue", invalid)
    for _ in range(2):
        with Store(tmp_path / "corpus") as store:
            with pytest.raises(AdapterError) as caught:
                review_with_protocol_retries(store, None, SimpleNamespace(id="candidate"))
            assert caught.value.code == "review_protocol_exhausted"
    assert len(calls) == 3


@pytest.mark.parametrize("teacher_type", [TeacherFixture, RepairingTeacherFixture, MalformedReviewFixture])
def test_source_to_pilot_expansion_resume_and_no_identity(tmp_path, teacher_type):
    source = tmp_path / "input"
    source.mkdir()
    for i in range(3):
        (source/f"{i}.txt").write_text(f"独立资料{i}\n星灯：今天去第{i}座小山看看吧。")
    root = tmp_path/"run"
    root.mkdir()
    write_json(root/"identity.json",{"candidates":[{"name":"星灯","world":"原创","aliases":[]}],"selected":0})
    spec = RunSpec(character="星灯",world="原创",model="base",teacher_model="fixture",search_model="fixture",
                   sources=[str(source)],supplement_web=False,train_count=1,validation_count=1,pilot_count=1,eval_cases_per_split=2)
    backend = teacher_type()
    collect(root,spec,backend,NoSearch())
    assert generate_dataset(root,spec,backend,pilot=True)["accepted"] == 1
    assert generate_dataset(root,spec,backend,pilot=False)["accepted"] == 2
    assert generate_dataset(root,spec,backend,pilot=False)["accepted"] == 2
    rows = read_rows(root/"records.jsonl")
    assert {r["split"] for r in rows} == {"train","validation"}
    assert all([m["role"] for m in r["messages"]] == ["user","assistant"] for r in rows)
    verify_corpus(root)
    if isinstance(backend, RepairingTeacherFixture):
        assert backend.feedback_seen[0] == []
        assert backend.feedback_seen[1][0]["failed_turns"][0]["reasons"] == [
            "The reply missed the user's concrete request."]
        from persona_data.loom.store import Store
        with Store(root / "corpus", read_only=True) as store:
            outcomes = store.objects("attempt_outcome")
        assert sum(o["status"] == "rejected" for o in outcomes) == 1
        assert sum(o["status"] == "accepted" for o in outcomes) == 2
        summary = review_summary(root)
        assert summary["accepted"] == 2 and summary["rejected"] == 1
        assert summary["reasons"] == [["训练", "候选拒收", "The reply missed the user's concrete request.", 1]]
    if isinstance(backend, MalformedReviewFixture):
        from persona_data.loom.store import Store
        with Store(root / "corpus", read_only=True) as store:
            assert len(store.objects("review_protocol_failure")) == 1
            assert len(store.objects("generated")) == 2
        assert backend.review_count == 3
        summary = review_summary(root)
        assert summary["rejected"] == 0 and summary["protocol_failures"] == 1
        assert summary["reasons"] == [["训练", "回执校验失败", "invalid or missing source/body style comparison", 1]]
