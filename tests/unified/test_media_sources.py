import json

import httpx
import pytest

from persona_data.loom.store import file_hash, write_json
from persona_loom.contracts import RunSpec
from persona_loom.live_response import LiveFinding, live_anchors, live_errors
from persona_loom.media_candidates import SuggestedPair, Suggestions, suggest
from persona_loom.media_capture import Asset, Capture, bilibili_part, fetch_bilibili
from persona_loom.media_review import MediaReview, seal
from persona_loom.media_transcript import CrossDraft, Draft, Segment
from persona_loom.research import collect
from persona_loom.source_manifest import capture_snapshot, load_snapshots


def fixture(folder, name="one", split="train", kind="screen_chat"):
    d = folder / name
    d.mkdir()
    (d / "track").write_bytes(name.encode())
    a = Asset(file="track", sha256=file_hash(d / "track"))
    write_json(
        d / "capture.json",
        Capture(url="https://example.org/" + name, title=name, audio=a, video=a, uploader="剪辑者"),
    )
    utterance = "听说明天会变成饼干，那是什么饼干呀？"
    write_json(
        d / "draft.json",
        Draft(
            capture_sha256=file_hash(d / "capture.json"),
            model_sha256="x",
            tokens_sha256="y",
            language="zh",
            segments=[Segment(start=0, end=11, text=utterance)],
        ),
    )
    rev = MediaReview(
        draft_sha256=file_hash(d / "draft.json"),
        event="同一场直播",
        split=split,
        speaker="小雨",
        speaker_basis="画内主持人姓名及其相邻发言",
        reviewer="核对者",
        reviewer_type="agent",
        exchanges=[
            {
                "cue_kind": kind,
                "cue": "听说明天会变成饼干",
                "cue_time": {"start": 1, "end": 5},
                "reply": "那是什么饼干呀？",
                "reply_time": {"start": 5, "end": 9},
                "observation": "承接饼干追问品种。",
            }
        ],
    )
    write_json(d / "review.json", rev)
    return d, rev


def collect_media(tmp, paths, speaker="小雨"):
    root = tmp / "research"
    write_json(
        root / "identity.json",
        {"selected": 0, "candidates": [{"name": speaker, "world": "原创", "aliases": []}]},
    )
    spec = RunSpec(
        kind="dataset", character=speaker, world="原创", sources=list(map(str, paths)), supplement_web=False
    )
    return collect(root, spec, None, None)


def test_two_reviews_of_one_url_keep_both_time_windows_and_replay_their_receipts(tmp_path):
    from persona_data.loom.pilot import natural_evidence
    from persona_data.loom.store import Store
    from persona_loom.source_manifest import SourceManifest

    folder, review = fixture(tmp_path)
    first = seal(folder, folder / "review.json")
    turn = review.exchanges[0]
    turn.reply_time.end -= 1
    write_json(folder / "review.json", review)
    second = seal(folder, folder / "review.json")
    combined = folder / "combined.sources.json"
    write_json(combined, SourceManifest(format="persona-sources/1",
               documents=[*load_snapshots(first), *load_snapshots(second)]))
    report = collect_media(tmp_path, [combined])
    assert len(report["documents"]) == 2
    assert len({doc["url"] for doc in report["documents"]}) == 1
    ids = {e["id"] for e in report["evidence"]}
    assert len(ids) == 2
    with Store(tmp_path / "research/corpus", read_only=True) as store:
        assert ids <= natural_evidence(store).keys()


def test_optional_bottom_subtitles_bind_video_transcript_and_mask(tmp_path):
    from persona_loom.media_subtitles import BOTTOM_BAND, CHAT_MASK

    folder, review = fixture(tmp_path)
    video = Capture.model_validate_json((folder / "capture.json").read_bytes()).video
    captions = folder / "captions.json"
    packet = dict(draft_sha256=review.draft_sha256, video_sha256=video.sha256,
                  region=list(BOTTOM_BAND), masked_top_left=list(CHAT_MASK),
                  policy="masked_subtitles_v3", rows=[])
    for changed in ({}, {"video_sha256": "0" * 64}, {"draft_sha256": "1" * 64},
                    {"masked_top_left": [0, 0, 0, 0]}, {"region": [0, 0, 1, 1]}):
        write_json(captions, {**packet, **changed})
        evidence = Asset(file=captions.name, sha256=file_hash(captions))
        write_json(folder / "review.json", review.model_copy(update={"bottom_subtitles": evidence}))
        if changed:
            with pytest.raises(ValueError, match="底部字幕"):
                seal(folder, folder / "review.json")
        else:
            manifest = seal(folder, folder / "review.json")
            snapshot, = load_snapshots(manifest)
            saved = MediaReview.model_validate_json(snapshot.media.review.resolve(folder).read_bytes())
            write_json(captions, {"new_working_copy": True})
            assert json.loads(saved.bottom_subtitles.resolve(folder).read_bytes()) == packet


@pytest.mark.parametrize("kind,exact", [("host_readback", False), ("context", False), ("screen_chat", True)])
def test_only_visible_live_chat_can_be_an_original_question(tmp_path, kind, exact):
    d, _ = fixture(tmp_path, kind=kind)
    path = seal(d, d / "review.json")
    (d / "review.json").write_text("{}")
    result = collect_media(tmp_path, [path])
    (e,) = result["evidence"]
    assert (
        e["speaker"] == "小雨"
        and bool(e["preceding_question"]) == exact
        and e["time_locator"] == "5.00–9.00s"
    )
    (doc,) = result["documents"]
    p = json.loads((tmp_path / "research" / "evidence" / (doc["id"] + ".json")).read_bytes())
    (pair,) = p["interactions"]
    assert bool(pair["question"]) == exact and p["text"][e["start"] : e["end"]] == pair["reply"]
    from persona_loom.live_response import observed_context

    packet, = observed_context([e], [pair])
    assert packet["context_before"] == pair["before"]
    assert packet["observed_cue"] == {"kind": kind, "text": pair["before"], "question_origin": pair["question_origin"]}
    assert bool(packet.get("preceding_question")) == exact
    assert e["uses"] == ["expression", "reaction"] and e["id"] in live_anchors([e])
    from types import SimpleNamespace

    from persona_data.loom.character import eligible_for_character
    from persona_data.loom.pilot import natural_evidence
    from persona_data.loom.store import Store

    with Store(tmp_path / "research" / "corpus", read_only=True) as db:
        assert e["id"] in natural_evidence(db)
    character = SimpleNamespace(
        name="小雨", aliases=[], character_id=e["canon"]["character_id"], canon_cutoff_chapter=None
    )
    assert eligible_for_character(e, character, use="expression")
    assert not eligible_for_character(e, character, use="fact")
    assert not eligible_for_character({**e, "lineage": []}, character, use="expression")


def test_audience_export_preserves_original_and_keeps_unknowns_in_audit(tmp_path):
    from persona_loom.audience_dataset import collect_audience
    from persona_loom.media_review import AudienceAttribution

    folder, review = fixture(tmp_path)
    turn = review.exchanges[0]
    base = {"decision": "confirmed", "channel": "marshmallow", "intent": "预测点心变化",
            "basis": "中央卡片有原句，主播接同一个词，排除侧栏另一个问题。", "criterion": "追问点心种类",
            "frame_seconds": 3, "region": (.3, .2, .7, .6)}
    turn.audience = AudienceAttribution(**base)
    write_json(folder / "review.json", review)
    manifest = seal(folder, folder / "review.json")
    train, prompts, audit = collect_audience([manifest], {"小雨"}, {}, [])
    assert train == [{"messages": [{"role": "user", "content": turn.cue},
                                   {"role": "assistant", "content": turn.reply}]}]
    assert prompts == {"validation": [], "test": []}
    assert audit[0]["origin"] == "screen_chat"
    assert audit[0]["attribution"]["frame_seconds"] == 3

    for decision in ("inferred", "not_audience"):
        turn.audience = AudienceAttribution(**{**base, "decision": decision})
        write_json(folder / "review.json", review)
        manifest = seal(folder, folder / "review.json")
        train, prompts, audit = collect_audience([manifest], {"小雨"}, {}, [])
        assert not train and not prompts["test"] and audit[0]["status"] == decision
        assert collect_media(tmp_path, [manifest])["evidence"] == []


def test_audience_test_shows_only_viewer_text_and_refuses_overlap(tmp_path):
    from persona_data.models import digest
    from persona_loom.audience_dataset import collect_audience
    from persona_loom.media_review import AudienceAttribution

    folder, review = fixture(tmp_path, split="test")
    turn = review.exchanges[0]
    turn.audience = AudienceAttribution(decision="confirmed", channel="danmaku", intent="聊变化",
            basis="聊天框出现同一句，主播接话。", criterion="承接想象", frame_seconds=3, region=(0, 0, .4, .5))
    write_json(folder / "review.json", review)
    manifest = seal(folder, folder / "review.json")
    train, prompts, audit = collect_audience([manifest], {"小雨"}, {}, [])
    assert not train and prompts["test"] == [{"id": audit[0]["id"], "users": [turn.cue]}]
    with pytest.raises(ValueError, match="跨分区"):
        collect_audience([manifest], {"小雨"}, {("event", digest(["broadcast", review.event])): "train"}, [])
    with pytest.raises(ValueError, match="重叠"):
        collect_audience([manifest], {"小雨"}, {}, [("train", "user", turn.cue + "！")])
    with pytest.raises(ValueError, match="重复"):
        collect_audience([manifest, manifest], {"小雨"}, {}, [])


def test_audience_review_requires_located_screen_and_spoken_support(tmp_path):
    from persona_loom.audience_dataset import collect_audience
    from persona_loom.media_review import Exchange

    folder, review = fixture(tmp_path)
    raw = review.exchanges[0].model_dump()
    attribution = dict(decision="confirmed", channel="unknown", intent="调侃", basis="复核上下文", criterion="追问")
    for change in ({}, {"frame_seconds": 10, "region": [0, 0, .5, .5]},
                   {"frame_seconds": 3, "region": [0, .7, .5, .5]}):
        with pytest.raises(ValueError):
            Exchange(**raw, audience={**attribution, **change})
    with pytest.raises(ValueError, match="场景描述"):
        Exchange(**{**raw, "cue_kind": "context"}, audience=attribution)
    review.exchanges = [Exchange(**{**raw, "cue_kind": "host_readback"}, audience=attribution)]
    write_json(folder / "review.json", review)
    manifest = seal(folder, folder / "review.json")
    train, _, audit = collect_audience([manifest], {"小雨"}, {}, [])
    assert not train and audit[0]["status"] == "unverified_readback"
    (folder / "track").write_bytes(b"changed")
    with pytest.raises(ValueError, match="指纹"):
        collect_audience([manifest], {"小雨"}, {}, [])


def test_audience_detects_reposted_clips_from_transcripts():
    from persona_loom.audience_dataset import index_speech, partition_keys

    phrase = "昨天下午我从门口的小书店买了一本天文学入门读物准备带给明天来吃饭的朋友"
    def draft(text):
        return Draft(capture_sha256="a", model_sha256="b", tokens_sha256="c", language="zh",
                     segments=[Segment(start=0, end=20, text=text)])

    index = {}
    index_speech(index, draft("直播已经开始。" + phrase + "。"), "train", check=False)
    index_speech(index, draft(phrase), "train", check=True)
    with pytest.raises(ValueError, match="转写重合"):
        index_speech(index, draft(phrase + "，接下来读另一条。"), "test", check=True)
    index_speech(index, draft("哈哈" * 30), "test", check=True)
    assert (partition_keys("a", "b", "https://www.bilibili.com/video/BV1234567890/?p=1")[-1]
            == partition_keys("c", "d", "https://m.bilibili.com/video/BV1234567890?share_source=x")[-1])


def test_split_and_tamper_and_speaker_checks(tmp_path):
    d, _ = fixture(tmp_path)
    e, _ = fixture(tmp_path, "two", "test", "context")
    paths = [seal(f, f / "review.json") for f in (d, e)]
    with pytest.raises(ValueError, match="分区"):
        collect_media(tmp_path, paths)
    with pytest.raises(ValueError, match="说话人"):
        collect_media(tmp_path, [paths[0]], speaker="剪辑者")
    (d / "track").write_bytes(b"changed")
    (s,) = load_snapshots(paths[0])
    with pytest.raises(ValueError, match="指纹"):
        capture_snapshot(tmp_path / "test", paths[0], s)


def test_invalid_interval_or_absent_video(tmp_path):
    d, r = fixture(tmp_path)
    r.exchanges[0].reply_time.end = 12
    write_json(d / "review.json", r)
    with pytest.raises(ValueError, match="时间区间"):
        seal(d, d / "review.json")
    r.exchanges[0].reply_time.end = 9
    cap = Capture.model_validate_json((d / "capture.json").read_bytes()).model_copy(update={"video": None})
    write_json(d / "capture.json", cap)
    draft = Draft.model_validate_json((d / "draft.json").read_bytes())
    draft.capture_sha256 = file_hash(d / "capture.json")
    write_json(d / "draft.json", draft)
    r.draft_sha256 = file_hash(d / "draft.json")
    write_json(d / "review.json", r)
    with pytest.raises(ValueError, match="画面"):
        seal(d, d / "review.json")


@pytest.mark.parametrize(("kind", "readback", "second_agrees", "origin"), [
    ("host_readback", False, True, "simulated"),
    ("context", True, True, "simulated"),
    ("screen_chat", True, True, "screen_chat"),
    ("host_readback", True, True, "host_readback"),
    ("host_readback", True, False, "simulated"),
])
def test_original_reply_and_cue_origin_survive_pair_generation(tmp_path, kind, readback, second_agrees, origin):
    from persona_loom.media_pairs import AudienceLine, TrainingPairReview, prepare_pairs

    d, review = fixture(tmp_path, kind=kind)
    if readback:
        primary = Draft.model_validate_json((d / "draft.json").read_bytes())
        alternate = primary.model_dump()
        alternate["model_sha256"] = "another-model"
        if not second_agrees:
            alternate["segments"] = [Segment(start=0, end=11, text="别的话。那是什么饼干呀？")]
        cross = d / "cross.json"
        write_json(cross, CrossDraft(**alternate, draft_sha256=file_hash(d / "draft.json")))
        review.cross_transcript = Asset(file=cross.name, sha256=file_hash(cross))
        write_json(d / "review.json", review)
    manifest = seal(d, d / "review.json")
    turn = review.exchanges[0]

    class Backend:
        def __init__(self):
            self.identity = {"model": "fixture"}
            self.last_receipt = {"request": "fixture-request"}

        def generate(self, prompt, schema):
            if origin == "simulated" and readback:
                payload = json.loads(prompt.split("\n")[-1])
                packet = payload if schema == AudienceLine else payload["recording"]
                assert turn.reply in packet["recording_context"]["independent"]
                assert turn.reply in packet["recording_context"]["primary"]
            if schema == AudienceLine:
                assert origin == "simulated"
                return AudienceLine(text="你明天要变饼干啦。")
            user = turn.cue if origin != "simulated" else "你明天要变饼干啦。"
            if origin == "host_readback":
                payload = json.loads(prompt.split("\n")[-1])
                context = payload["recording"]["readback_context"]
                assert turn.cue in context["primary"] and turn.reply in context["independent"]
                assert "自己的追问" in prompt
            assert schema == TrainingPairReview and user in prompt
            finding = LiveFinding(assistant_index=0, cue_quote=user, reply_quote=turn.reply,
                                  source_quote=turn.reply, evidence_id="source_reply",
                                  explanation="核对饼干的品种。", format_only=False, fits=True)
            return schema(relevant_to_recorded_cue=True, works_as_standalone_dialogue=True,
                          answers_all_requests=True, scene_supported=True, finding=finding)

    model = Backend()
    path = prepare_pairs(manifest, tmp_path, "小雨", model, model, use_readback=readback)
    strict = json.loads(prepare_pairs(manifest, tmp_path, "小雨", None, model, only_readbacks=True).read_bytes())
    if origin == "host_readback":
        assert [r["user_origin"] for r in strict["rows"]] == ["host_readback"]
        assert strict["rows"][0]["author_receipt"] is None and not strict["excluded"]
    else:
        assert not strict["rows"] and strict["excluded"][0]["reason"] == "no_verified_host_readback"
    row, = json.loads(path.read_bytes())["rows"]
    assert row["accepted"] and row["messages"][1]["content"] == turn.reply
    assert row["user_origin"] == origin
    assert bool(row["author_receipt"]) == (origin == "simulated")
    from types import SimpleNamespace

    from persona_loom.media_dataset import dialogue, source_turns

    bound = next(iter(source_turns(manifest, readback).values()))
    from persona_loom.media_dataset import readback_receipts
    e = {"id":"utterance","document_id":"d","speaker":review.speaker,"split":review.split,
         "source_type":"reviewed_clip","time_locator":"5.00–9.00s","quote":review.exchanges[0].reply}
    receipts = readback_receipts([e],[{"document":"d","manifest":str(manifest),"manifest_sha256":file_hash(manifest),"url":bound[2]}])
    assert bool(receipts) == (origin == "host_readback")
    if receipts:
        assert receipts["utterance"]["heard"] == review.exchanges[0].cue
        assert receipts["utterance"]["cue_time"] == review.exchanges[0].cue_time.model_dump()
        context = receipts["utterance"]["readback_context"]
        assert turn.cue in context["primary"]
        assert set(context["verbatim_cue_then_reply"]) == {"primary", "independent"}
    source = {"id": "source", "quote": turn.reply, "speaker": "小雨", "split": review.split, "group_ids": ["clip"]}
    template = SimpleNamespace(behavior_id="behavior", behavior_sha256="fingerprint", character_id="rain")
    sample, finding = dialogue(row, source, bound, template, model.identity, model.identity)
    for criterion in ("answers_all_requests", "scene_supported"):
        with pytest.raises(ValueError, match="未通过"):
            dialogue({**row, "assessment": {**row["assessment"], criterion: False}}, source, bound, template,
                     model.identity, model.identity)
    legacy = {key: value for key, value in row.items() if key != "assessment_version"}
    legacy["assessment"] = {key: value for key, value in row["assessment"].items()
                            if key not in {"answers_all_requests", "scene_supported"}}
    assert dialogue(legacy, source, bound, template, model.identity, model.identity)[0].id == sample.id
    assert sample.messages[1].content == turn.reply and sample.supervised_assistant_indices == [0]
    assert not sample.annotations[0].simulated_reaction and finding["evidence_id"] == source["id"]
    assert [step.operation for step in sample.lineage] == (["original", "simulation"] if origin == "simulated" else ["original"])
    with pytest.raises(ValueError, match="分区不符"):
        dialogue({**row, "user_origin": "unverified"}, source, bound, template, model.identity, model.identity)
    with pytest.raises(ValueError, match="说话人"):
        prepare_pairs(manifest, tmp_path, "切片发布者", model, model)


def test_pair_cli_keeps_authorship_local_when_using_an_independent_reviewer(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from typer.testing import CliRunner
    from lf_tools import config
    from persona_loom import codex_backend, local_audit, media_cli, media_pairs

    local, external = object(), object()
    modes = []
    def reviewer(directory, spec, mode):
        modes.append((mode, spec.codex_reasoning_effort, spec.codex_service_tier))
        return external

    def pair(manifest, directory, speaker, author, reviewer, **options):
        assert author is local and reviewer is external
        return directory / "pairs.json"

    monkeypatch.setattr(config, "Bundle", lambda _: SimpleNamespace(model=SimpleNamespace(local_path=tmp_path, template="qwen3")))
    monkeypatch.setattr(local_audit, "LocalAudit", lambda *args: nullcontext(local))
    monkeypatch.setattr(codex_backend, "teacher", reviewer)
    monkeypatch.setattr(media_pairs, "prepare_pairs", pair)
    args = ["pairs", str(tmp_path/"source.json"), str(tmp_path), "小雨", "--local-author-bundle",
            str(tmp_path/"local.yaml"), "--effort", "high", "--fast"]
    result = CliRunner().invoke(media_cli.app, args)
    assert result.exit_code == 0, (result.output, result.exception)
    assert modes == [("evaluate", "high", "fast")]
    assert CliRunner().invoke(media_cli.app, args + ["--only-readbacks"]).exit_code == 2


def test_only_the_same_signed_spoken_exchange_can_replace_its_shorter_training_reply():
    from persona_loom.media_dataset import extends_readback

    old = {"user_origin": "host_readback", "reply_origin": "verified_recording", "review_receipt": "first",
           "audio_sha256": "track", "source_url": "recording", "cue_time": {"start": 1, "end": 3},
           "reply_time": {"start": 3, "end": 6}}
    item = {**old, "review_receipt": "second", "split": "train", "reply_time": {"start": 3, "end": 9},
            "messages": [{"role": "user", "content": "为什么？"}, {"role": "assistant", "content": "嗯，我来讲。因为网速慢。"}]}
    assert extends_readback(old, "嗯，我来讲！", item)
    assert not extends_readback(old, "我不清楚。", item)
    for change in ({"user_origin": "simulated"}, {"split": "validation"}, {"audio_sha256": "other"},
                   {"cue_time": {"start": 2, "end": 3}}, {"reply_time": {"start": 4, "end": 9}},
                   {"reply_time": {"start": 3, "end": 6}}, {"review_receipt": ""}):
        assert not extends_readback(old, "嗯，我来讲。", {**item, **change})
    within = {**item, "reply_time": old["reply_time"]}
    readings = ("嗯我来讲，因为网速慢。下一个。", "嗯，我来讲，因为网速慢。")
    assert extends_readback(old, "嗯，我来讲。", within, readings=readings)
    assert not extends_readback(old, "嗯，我来讲。", within, readings=(readings[0], "因为网速慢，嗯我来讲。"))
    assert not extends_readback(old, "嗯，我来讲。", within, readings=(readings[0], "嗯我来讲。你猜怎么着？"))
    assert not extends_readback(old, "嗯，我来讲。", {**within, "review_receipt": "first"}, readings=readings)


def test_media_candidates_cli_can_nominate_locally_without_an_external_teacher(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from typer.testing import CliRunner
    from lf_tools import config
    from persona_loom import codex_backend, local_audit, media_cli

    directory, _ = fixture(tmp_path)
    backend = SimpleNamespace(identity={"model": "local-test"}, generate=lambda *_: Suggestions(pairs=[]))
    monkeypatch.setattr(config, "Bundle", lambda _: SimpleNamespace(model=SimpleNamespace(local_path=tmp_path, template="qwen3")))
    monkeypatch.setattr(local_audit, "LocalAudit", lambda *args: nullcontext(backend))
    monkeypatch.setattr(codex_backend, "teacher", lambda *_: pytest.fail("selected local-only collection"))
    result = CliRunner().invoke(media_cli.app, ["candidates", str(directory), "小雨", "--local-bundle",
                                                str(tmp_path/"local.yaml"), "--no-frames", "--no-captions"])
    assert result.exit_code == 0, result.output
    record = json.loads((directory/"suggestions.json").read_bytes())
    assert record["status"] == "needs_review" and record["reviewer_model"] == backend.identity


def test_unlocated_suggestions_stay_out_of_evidence(tmp_path):
    d, _ = fixture(tmp_path)

    class Model:
        @property
        def identity(self):
            return {"model": "fixture"}

        def generate(self, prompt, schema):
            return Suggestions(
                pairs=[
                    SuggestedPair(
                        cue_segment=0,
                        reply_segment=0,
                        cue_quote=q,
                        reply_quote="那是什么饼干呀",
                        reason="候选",
                    )
                    for q in ["听说明天会变成饼干", "伪造的原文", "什么饼干呀"]
                ]
            )

    result = json.loads(suggest(d, "小雨", Model(), frames=False).read_bytes())
    assert (
        result["status"] == "needs_review"
        and result["rejected_unlocated"] == 2
        and len(result["candidates"]) == 1
    )
    assert not list(d.glob("*.sources.json"))


def test_continued_reply_requires_contiguous_words_after_the_cue_in_both_segments(tmp_path):
    d, _ = fixture(tmp_path)
    draft = Draft.model_validate_json((d / "draft.json").read_bytes())
    draft.segments = [
        Segment(start=0, end=8, text="伙食费这么少吗？嗯，菜买回去。"),
        Segment(start=8, end=14, text="能做很久啊。"),
        Segment(start=17, end=20, text="新来了一条。"),
    ]
    write_json(d / "draft.json", draft)

    class Backend:
        identity = {"model": "fixture"}

        def generate(self, prompt, schema):
            return Suggestions(pairs=[
                SuggestedPair(cue_segment=0, cue_quote="伙食费这么少吗", reply_segment=start,
                              reply_end_segment=end, reply_quote=quote, reason="原音待核对")
                for start,end,quote in (
                    (0,1,"菜买回去能做很久啊"), (0,1,"菜买回去很久啊"), (0,1,"能做很久啊"),
                    (0,1,"伙食费这么少吗？嗯，菜买回去。能做很久"), (1,2,"能做很久啊。新来了一条"),
                )
            ])

    result = json.loads(suggest(d, "小雨", Backend(), frames=False).read_bytes())
    assert result["status"] == "needs_review" and result["rejected_unlocated"] == 4
    assert len(result["candidates"]) == 1
    candidate = result["candidates"][0]
    assert candidate["reply_end_segment"] == 1 and candidate["window"] == {"start":0,"end":14}


@pytest.mark.parametrize("split", ["train", "validation"])
def test_source_reply_variants_keep_recorded_text_and_split(tmp_path, split):
    from persona_loom.media_pairs import AudienceLine, prepare_pairs

    folder, source = fixture(tmp_path, split=split)
    manifest = seal(folder, folder / "review.json")

    class Backend:
        identity = {"model": "fixture"}
        last_receipt = {"request": "independent-request"}

        def generate(self, prompt, schema):
            if schema is AudienceLine:
                return schema(text="这张诅咒卡说睡醒会变成一块点心。")
            payload = json.loads(prompt.split("\n")[-1])
            user, answer = [m["content"] for m in payload["messages"]]
            return schema(relevant_to_recorded_cue=True, works_as_standalone_dialogue=True,
                          answers_all_requests=True, scene_supported=True,
                          finding=LiveFinding(assistant_index=0, cue_quote=user, reply_quote=answer,
                              source_quote=answer, evidence_id="source_reply", explanation="追问具体品种。",
                              format_only=False, fits=True))

    reviewed = prepare_pairs(manifest, tmp_path, "小雨", Backend(), Backend(), cue_variants=2)
    rows = json.loads(reviewed.read_bytes())["rows"]
    assert all(r["messages"][1]["content"] == source.exchanges[0].reply for r in rows)
    assert rows[0]["user_origin"] == "screen_chat"
    if split == "validation":
        assert len(rows) == 1
    else:
        assert [r["accepted"] for r in rows] == [True, True, False]
        assert [r["cue_variant"] for r in rows[1:]] == [1, 2]
        assert all(r["user_origin"] == "simulated" and r["author_receipt"] for r in rows[1:])


@pytest.mark.parametrize("windows", [False, True])
def test_public_bilibili_selects_requested_part_and_hashes_both_tracks(tmp_path, monkeypatch, windows):
    bv = "BV1234567890"

    def serve(req):
        if req.url.path.endswith("view"):
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "title": "录播",
                        "owner": {"name": "切片者"},
                        "pages": [{"page": 2, "cid": 34, "part": "后半场"}],
                    },
                },
            )
        if req.url.path.endswith("playurl"):
            assert req.url.params["cid"] == "34"
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "dash": {
                            k: [{"bandwidth": 3, "baseUrl": "https://cdn.example/" + k}]
                            for k in ("audio", "video")
                        }
                    },
                },
            )
        return httpx.Response(200, content=req.url.path.encode())

    def windows_chunks(url, headers):
        assert headers["Referer"].endswith("?p=2")
        yield serve(httpx.Request("GET", url, headers=headers)).content

    monkeypatch.setattr("persona_loom.media_capture.windows_https_chunks", windows_chunks)
    with httpx.Client(transport=httpx.MockTransport(serve)) as c:
        cap = fetch_bilibili(None if windows else c, f"https://www.bilibili.com/video/{bv}/?p=2", tmp_path)
    assert cap.part_id == "34" and cap.url.endswith("?p=2") and cap.uploader == "切片者"
    assert (
        cap.audio.resolve(tmp_path).read_bytes() == b"/audio"
        and cap.video.resolve(tmp_path).read_bytes() == b"/video"
    )
    with pytest.raises(ValueError):
        bilibili_part("https://www.bilibili.com.example/video/" + bv)


def test_windows_media_read_is_paced_and_partial_stream_fails(tmp_path, monkeypatch):
    import io
    from contextlib import nullcontext
    from types import SimpleNamespace

    from persona_loom import media_capture

    executable = tmp_path / "curl.exe"
    executable.touch()
    monkeypatch.setattr(media_capture, "WINDOWS_CURL", executable)
    limits = []

    def pace(chunks, rate):
        limits.append(rate)
        yield from chunks

    def launch(args, *, stdout):
        assert args[:3] == [str(executable), "--disable", "--fail"]
        assert args[-2:] == ["--", "https://cdn.example/track"]
        return nullcontext(SimpleNamespace(stdout=io.BytesIO(b"incomplete"), wait=lambda: 18,
                                           poll=lambda: 18, returncode=18))

    monkeypatch.setattr(media_capture, "paced_chunks", pace)
    monkeypatch.setattr(media_capture, "configured_rate", lambda: 16000000)
    monkeypatch.setattr(media_capture.subprocess, "Popen", launch)
    headers = {"Referer": "https://www.bilibili.com/", "User-Agent": "Mozilla/5.0"}
    stream = media_capture.windows_https_chunks("https://cdn.example/track", headers)
    assert next(stream) == b"incomplete"
    with pytest.raises(ValueError, match="18"):
        next(stream)
    assert limits == [16000000]


def test_live_review_requires_correct_turn_and_source_quote():
    messages = [{"role": "user", "content": "有饼干"}, {"role": "assistant", "content": "什么口味？"}]
    f = LiveFinding(
        assistant_index=0,
        cue_quote="饼干",
        reply_quote="口味",
        fits=True,
        format_only=False,
        evidence_id="s",
        source_quote="什么饼干",
        explanation="承接细节",
    )
    assert not live_errors(messages, [0], [f], {"s": {"quote": "那是什么饼干呀"}})
    assert live_errors(messages, [0], [f], {})
    assert live_errors(messages, [1], [f.model_copy(update={"assistant_index": 1})], {})
    assert live_errors(
        messages, [0], [f.model_copy(update={"cue_quote": "口味"})], {"s": {"quote": "什么饼干"}}
    )


def test_asr_calendar_spelling_preserves_the_actual_month_and_day():
    from persona_loom.media_subtitles import audio_support

    assert audio_support("8月8号", "所以呢是八月八号，很好记吧。") == 1
    assert audio_support("十二月三十一日", "活动在12月31日结束。") == 1
    assert audio_support("二月八号", "十二月八号") == 0
    assert audio_support("生日是八月八号，很好记吧", "生日是8月18号，很好记吧") == 0
    assert audio_support("八月八号", "八月八日") < 1
    assert audio_support("八月有活动", "听说八月有活动") == 1


def test_host_subtitle_crop_hides_audience_even_with_custom_rectangle():
    from PIL import Image

    from persona_loom.media_subtitles import caption_role, crosses_subtitle_center, subtitle_band

    original = Image.new("RGB", (200, 100), "white")
    original.paste("red", (0, 0, 96, 58))
    original.paste("green", (60, 86, 160, 95))
    for region in [(0, 0, 1, 1), (0.13, 0.78, 0.97, 0.99)]:
        band = subtitle_band(original, region)
        colors = {color for _, color in band.getcolors()}
        assert (255, 0, 0) not in colors and (0, 128, 0) in colors
    assert caption_role("（读弹幕）你还在吗？") == "host_readback"
    assert caption_role("【弹幕】你还在吗？") == "host_readback"
    assert caption_role("念SC：你还在吗？") == "host_readback"
    assert caption_role("弹幕说什么我都可以听见呀。") == "speaker_unverified"
    assert caption_role("(只奖励最忠诚的观众）") == "quoted_or_editorial"
    assert not crosses_subtitle_center([[2, 15], [29, 15], [29, 21], [2, 21]], 100)
    assert crosses_subtitle_center([[9, 12], [85, 12], [85, 21], [9, 21]], 100)


def test_silent_overlay_and_readback_are_not_eligible_host_replies(tmp_path):
    d, r = fixture(tmp_path)
    for wrong, reason in [("路过签到关注了主播", "音轨"), ("【读弹幕】听说明天会变成饼干", "读弹幕")]:
        r.exchanges[0].reply = wrong
        write_json(d / "review.json", r)
        with pytest.raises(ValueError, match=reason):
            seal(d, d / "review.json")


def test_independent_audio_receipt_must_agree_in_the_actual_reply_window(tmp_path):
    d, review = fixture(tmp_path)
    first = Draft.model_validate_json((d / "draft.json").read_bytes())
    assert "cross_transcript" not in review.model_dump()
    second = CrossDraft(**first.model_dump(), draft_sha256=file_hash(d / "draft.json"))
    path = d / "independent.json"
    for model, quote, error in [
        (first.model_sha256, first.segments[0].text, "独立模型"),
        ("independent", "这个是另外一段录音。", "匹配不足"),
        ("independent", first.segments[0].text, None),
    ]:
        second.model_sha256 = model
        second.segments[0].text = quote
        write_json(path, second)
        review.cross_transcript = Asset(file=path.name, sha256=file_hash(path))
        write_json(d / "review.json", review)
        if error:
            with pytest.raises(ValueError, match=error):
                seal(d, d / "review.json")
        else:
            assert seal(d, d / "review.json").is_file()
    review.exchanges[0].cue_kind = "host_readback"
    review.exchanges[0].cue = "观众请问三角函数怎么计算"
    write_json(d / "review.json", review)
    with pytest.raises(ValueError, match="触发语"):
        seal(d, d / "review.json")


def test_sparse_subtitle_windows_seek_in_recording_time(monkeypatch):
    import sys
    from types import SimpleNamespace

    from persona_loom.media_subtitles import sampled_frames

    monkeypatch.setitem(sys.modules, "av", SimpleNamespace(time_base=1000, FFmpegError=OSError))

    class Recording:
        start_time = 1000

        def __init__(self):
            self.first, self.seeks = 0, []

        def decode(self, video):
            return (SimpleNamespace(time=1 + i) for i in range(self.first, 30))

        def seek(self, offset, backward):
            self.seeks.append(offset)
            self.first = offset // 1000 - 3

    recording = Recording()
    assert [sec for sec, _ in sampled_frames(recording, [0, 0.2, 20, 20.4])] == [0, 1, 20, 21]
    assert recording.seeks == [21000]


def test_candidates_refuse_full_frame_ocr(tmp_path):
    d, _ = fixture(tmp_path)
    write_json(d / "captions.json", {"rows": [{"seconds": 1, "ocr": "观众弹幕"}]})
    with pytest.raises(ValueError, match="左上弹幕遮罩"):
        suggest(d, "小雨", None, frames=False)

    class AudioOnly:
        def __init__(self):
            self.identity = {"model": "test"}

        def generate(self, prompt, schema):
            assert "观众弹幕" not in prompt
            return Suggestions(pairs=[])

    result = json.loads(suggest(d, "小雨", AudioOnly(), frames=False, use_captions=False).read_bytes())
    assert result["captions_sha256"] is None


def test_candidates_cross_check_reply_in_matching_audio_window(tmp_path):
    d, _ = fixture(tmp_path)
    primary = Draft.model_validate_json((d / "draft.json").read_bytes())
    second = CrossDraft(**{**primary.model_dump(), "model_sha256": "independent"},
                        draft_sha256=file_hash(d / "draft.json"))
    path = d / "cross.json"

    class Model:
        def __init__(self):
            self.identity = {"model": "fixture"}

        def generate(self, prompt, schema):
            assert "independent_asr" in prompt
            return Suggestions(pairs=[SuggestedPair(cue_segment=0, cue_quote="听说明天会变成饼干",
                reply_segment=0, reply_quote="那是什么饼干呀", reason="追问")])

    def candidates():
        write_json(path, second)
        return json.loads(suggest(d, "小雨", Model(), frames=False, cross_transcript=path).read_bytes())

    hit = candidates()
    assert len(hit["candidates"]) == 1 and hit["cross_transcript_sha256"] == file_hash(path)
    second.segments = [Segment(start=0, end=11, text="什么也没有说"),
                       Segment(start=13, end=16, text="那是什么饼干呀")]
    assert candidates()["candidates"] == []
    second.draft_sha256 = "another-recording"
    with pytest.raises(ValueError, match="同一音轨"):
        candidates()


def test_dialogue_body_labels_and_user_requested_literal_prefix():
    from persona_loom.live_response import dialogue_texts

    def clean(user, assistant):
        return dialogue_texts([{"role": "user", "content": user}, {"role": "assistant", "content": assistant}], ["小雨"])

    assert clean("观众：来了吗？", "小雨：来了。") == ["来了吗？", "来了。"]
    assert clean("主播：来了吗？", "来了。") == ["主播：来了吗？", "来了。"]
    assert clean("请把通知写成“助手：完成”。", "助手:完成")[-1] == "助手:完成"


def test_same_window_readback_needs_a_distinct_later_answer(tmp_path):
    d, review = fixture(tmp_path, kind="host_readback")
    turn = review.exchanges[0]
    turn.cue_time = turn.reply_time
    for cue, reply in [(turn.reply, turn.cue), (turn.cue, turn.cue)]:
        turn.cue, turn.reply = cue, reply
        write_json(d / "review.json", review)
        with pytest.raises(ValueError, match="同一时窗"):
            seal(d, d / "review.json")


def test_review_frames_do_not_reuse_legacy_unmasked_crop(tmp_path, monkeypatch):
    from persona_data.models import digest
    from persona_loom.media_subtitles import CHAT_MASK

    d, _ = fixture(tmp_path)
    region = (0, 0, 1, 1)
    write_json(d / "captions.json", {"masked_top_left": list(CHAT_MASK), "region": region, "rows": [],
               "draft_sha256": file_hash(d / "draft.json"), "video_sha256": file_hash(d / "track")})
    old = d / ("review-frames-" + digest(region)[:12])
    old.mkdir()
    (old / "2.200.jpg").write_bytes(b"legacy picture")

    class Model:
        identity = "fixture"

        def generate(self, prompt, schema):
            return Suggestions(pairs=[SuggestedPair(cue_segment=0, cue_quote="听说明天会变成饼干",
                reply_segment=0, reply_quote="那是什么饼干呀", reason="追问")])

    def inspect(video, seconds, target, requested):
        assert tuple(requested) == region
        target.write_bytes(b"new masked picture")
        return True

    monkeypatch.setattr("persona_loom.media_candidates.inspect_frame", inspect)
    result = json.loads(suggest(d, "小雨", Model()).read_bytes())
    assert result["review_frame_binding"]["masked_top_left"] == list(CHAT_MASK)
    for asset in result["candidates"][0]["frames"]:
        assert (d / asset).parent != old and (d / asset).read_bytes() == b"new masked picture"


def test_discovery_keeps_distinct_playable_parts_without_attributing_speech(tmp_path):
    from persona_loom.media_capture import discover_clips

    class Search:
        def discover(self, prompt):
            assert "小雨" in prompt
            base = "https://www.bilibili.com/video/BV1234567890/"
            return {"urls": [base + "?p=2", base + "?p=2&share=abc", "https://example.org/", base]}

    def serve(request):
        return httpx.Response(
            200,
            json={
                "code": 0,
                "data": {
                    "title": "聊天切片",
                    "owner": {"name": "切片作者"},
                    "pages": [
                        {"page": 1, "part": "别人的聊天", "duration": 60},
                        {"page": 2, "part": "小雨读弹幕", "duration": 25},
                    ],
                },
            },
        )

    with httpx.Client(transport=httpx.MockTransport(serve)) as client:
        data = json.loads(discover_clips(tmp_path, "小雨", "读弹幕", Search(), client=client).read_bytes())
    assert data["discovery_only"] and len(data["urls"]) == 2 and data["urls"][0].endswith("?p=2")
    assert [c["speaker_mentioned_in_title"] for c in data["clips"]] == [True, False]
    assert data["clips"][0]["duration"] == 25 and data["clips"][0]["uploader"] == "切片作者"


def test_resuming_clip_collection_cannot_mix_two_parts(tmp_path):
    from persona_loom.media_cli import collect_clip

    d, _ = fixture(tmp_path)
    path = d / "capture.json"
    recorded = Capture.model_validate_json(path.read_bytes())
    recorded.url = "https://www.bilibili.com/video/BV1234567890/"
    write_json(path, recorded)
    with pytest.raises(ValueError, match="其他媒体"):
        collect_clip(recorded.url + "?p=2", d, "小雨", tmp_path / "model", tmp_path / "tokens")


def test_freezing_child_dataset_rechecks_parent_broadcast_groups():
    from persona_loom.dataset_versions import freeze

    parent = {"group": "old", "media_event": "night", "media_audio_sha256": "one"}
    child = {"group": "new", "media_event": "night", "media_audio_sha256": "two"}
    with pytest.raises(ValueError, match="同场直播"):
        freeze(
            None,
            "role",
            "parent",
            "approval",
            [],
            {"documents": [parent, child]},
            {"old": "train", "new": "validation"},
            {},
            {},
            set(),
            {},
        )


def test_parallel_media_downloads_share_workspace_budget(tmp_path, monkeypatch):
    import sqlite3
    from concurrent.futures import ThreadPoolExecutor

    from persona_loom import download_rate

    monkeypatch.setenv("PERSONA_LOOM_HOME", str(tmp_path))
    monkeypatch.delenv("PERSONA_LOOM_DOWNLOAD_BPS", raising=False)
    monkeypatch.delenv("PERSONA_LOOM_DOWNLOAD_STATE", raising=False)
    write_json(tmp_path / "settings/download.local.json", {"bytes_per_second": 16000000})
    now = 71000000000
    monkeypatch.setattr(download_rate.time, "time_ns", lambda: now)
    monkeypatch.setattr(download_rate.time, "sleep", lambda delay: None)

    def receive(content):
        response = httpx.Response(200, content=content)
        return b"".join(download_rate.download_bytes(response))

    parts = [b"x" * 65536, b"y" * 65536]
    with ThreadPoolExecutor(max_workers=2) as workers:
        assert list(workers.map(receive, parts)) == parts
    with sqlite3.connect(tmp_path / "settings/download-rate.sqlite3") as db:
        reserved, total = db.execute("SELECT next_ns, total FROM budget").fetchone()
    assert total == 131072
    assert reserved - now == total * 1000000000 // 16000000


def test_hub_stream_and_media_use_same_bandwidth_counter(tmp_path, monkeypatch):
    import sqlite3
    from persona_loom.download_rate import PacedStream, configured_rate, download_bytes

    monkeypatch.setenv("PERSONA_LOOM_HOME", str(tmp_path))
    monkeypatch.setenv("PERSONA_LOOM_DOWNLOAD_BPS", "16000000")
    monkeypatch.delenv("PERSONA_LOOM_DOWNLOAD_STATE", raising=False)
    response = httpx.Response(200, stream=PacedStream(httpx.ByteStream(b"weights"), configured_rate()))
    try:
        assert response.read() == b"weights"
    finally:
        response.close()
    assert b"".join(download_bytes(httpx.Response(200, content=b"video"))) == b"video"
    with sqlite3.connect(tmp_path / "settings/download-rate.sqlite3") as db:
        assert db.execute("SELECT total FROM budget").fetchone()[0] == len(b"weightsvideo")
def test_reviewed_topics_are_verbatim_and_older_reviews_stay_compatible():
    import pytest
    from persona_loom.media_review import Exchange

    item = dict(cue_kind="host_readback", cue="会什么语言？", reply="我会说中文。",
                cue_time={"start":1, "end":2}, reply_time={"start":2, "end":4}, observation="先说自己会的。")
    assert "response_topics" not in Exchange(**item).model_dump()
    assert Exchange(**item, response_topics=["语言", "中文"]).response_topics == ["语言", "中文"]
    for topics in (["法语"], ["中文", "中文"], ["我"]):
        with pytest.raises(ValueError):
            Exchange(**item, response_topics=topics)
def test_overlapping_asr_windows_retain_direction_and_uncertainty():
    from types import SimpleNamespace
    from persona_loom.media_pairs import readback_context
    from persona_loom.media_transcript import Interval

    span = Interval(start=2, end=5)
    turn = SimpleNamespace(cue_time=span, reply_time=span, cue="好甜啊", reply="喝无糖的吧")
    def draft(text):
        return SimpleNamespace(segments=[SimpleNamespace(start=2, end=5, text=text)])
    forward = draft("好甜啊，喝无糖的吧。")
    reverse = draft("喝无糖的吧，好甜啊。")
    partial = draft("好甜啊，后面听不清。")
    receipt = readback_context(turn, forward, reverse)
    assert receipt["overlapping_windows"]
    assert receipt["verbatim_cue_then_reply"] == {"primary": True, "independent": False}
    assert readback_context(turn, forward, partial)["verbatim_cue_then_reply"]["independent"] is None


def test_extended_readback_keeps_the_spoken_explanation_and_intervening_words():
    from persona_loom.media_candidates import locate_reply

    chunk = {i: Segment(start=i, end=i+1, text=text) for i, text in enumerate(
        ["在铺垫吗？铺垫什么呀。", "哎。", "我很久没玩了。", "所以手生。", "又来一条。"])}
    def locate(text, end):
        pair = SuggestedPair(cue_segment=0, cue_quote="在铺垫吗？", reply_segment=0,
                             reply_end_segment=end, reply_quote=text, reason="核实接话及其解释")
        return locate_reply(pair, chunk)
    assert locate("铺垫什么呀。哎。我很久没玩了。所以手生。", 3) == 3
    assert locate("铺垫什么呀哎我很久没玩了", 2) == 2
    assert locate("铺垫什么呀我很久没玩了", 2) is None
    assert locate("哎。我很久没玩了。", 2) is None
    assert locate("铺垫什么呀。哎。我很久没玩了。所以手生。又来一条。", 4) is None
    chunk[1] = Segment(start=1.3, end=2, text="哎。")
    assert locate("铺垫什么呀。哎。我很久没玩了。", 2) is None


def test_adjacent_complete_exchanges_are_split_only_with_two_located_readbacks():
    from persona_loom.media_candidates import separate_readbacks

    texts = ["今天带雨伞了吗？我把伞送人了。", "出门穿雨衣吧，你这招倒是挺好。"]
    chunk = {i: Segment(start=i*5, end=i*5+5, text=t) for i, t in enumerate(texts)}
    rows = [{"id": i, "independent_asr": t} for i, t in enumerate(texts)]
    quotes = [("今天带雨伞了吗？", "我把伞送人了。"), ("出门穿雨衣吧，", "你这招倒是挺好。")]
    timed = [{"seconds": i*5+j, "audio_similarity": 1, "ocr": q}
             for i, exchange in enumerate(quotes) for j, q in enumerate(exchange)]
    coarse = SuggestedPair(cue_segment=0, reply_segment=1, cue_quote=texts[0], reply_quote=texts[1], reason="粗选")

    class Backend:
        def generate(self, prompt, schema):
            payload = json.loads(prompt.split("\n")[-1])
            i = payload["本段"]["id"]
            cut = next(o["编号"] for o in payload["选项"] if o["来话"] == quotes[i][0])
            return schema(boundary=cut, reason="一次回应")

    def run():
        return separate_readbacks([coarse], chunk, rows, timed, True, Backend(), "小雨")
    assert [(p.cue_segment, p.reply_segment) for p in run()] == [(0, 0), (1, 1)]
    rows[1]["independent_asr"] = "另一句话"
    assert run()[0] == coarse and len(run()) == 2
    assert separate_readbacks([coarse], chunk, rows, [], True, None, "小雨") == [coarse]


def test_captioned_clause_at_a_disputed_boundary_remains_a_separate_candidate():
    from persona_loom.media_candidates import separate_readbacks

    texts = ["你害怕迟到吧，我怎么会怕，明明提前到了。", "你是不是跑来的？是坐地铁来的。"]
    chunk = {i: Segment(start=i*8, end=i*8+8, text=t) for i,t in enumerate(texts)}
    rows = [{"id": i, "independent_asr": t} for i,t in enumerate(texts)]
    caps = [{"seconds": t, "audio_similarity": 1, "ocr": s} for t,s in
            ((0,"你害怕迟到吧"),(3,"我怎么会怕"),(6,"明明提前到了"),(9,"你是不是跑来的"),(13,"是坐地铁来的"))]
    coarse = SuggestedPair(cue_segment=0, reply_segment=1, cue_quote=texts[0], reply_quote=texts[1], reason="初选")
    class Backend:
        def generate(self, prompt, schema):
            row = json.loads(prompt.split("\n")[-1])["本段"]
            return schema(boundary=1 if row["id"]==0 else 0, reason="分界待回听")
    found = separate_readbacks([coarse], chunk, rows, caps, True, Backend(), "小雨")
    assert [r.reply_quote for r in found if r.reply_segment==0] == ["明明提前到了。", "我怎么会怕，明明提前到了。"]


def test_recording_weights_require_matching_train_audio_and_supervised_text():
    from persona_loom.media_dataset import recorded_training_ids

    research = {"documents": [{"id": "one", "media_audio_sha256": "audio", "source_split": "train"}],
                "evidence": [{"id": "clip", "document_id": "one", "source_type": "reviewed_clip",
                              "split": "train", "status": "eligible", "quote": "等一下，谁说的？"}]}
    row = {"sample_id": "original", "split": "train", "evidence_ids": ["clip"],
           "messages": [{"role": "user", "content": "是你说的吗？"}, {"role": "assistant", "content": "等一下，谁说的？"}]}
    receipts = {"original": {"classification": {"origin": "verified_source_pair"}},
                "simulation": {"classification": {"origin": "reviewed live response transfer"}}}
    assert recorded_training_ids([row, {**row, "split": "validation", "sample_id": "val"},
                                  {**row, "sample_id": "simulation"}], research, receipts) == ["original"]
    with pytest.raises(ValueError, match="录音目标"):
        recorded_training_ids([{**row, "evidence_ids": []}], research, receipts)


def test_recorded_followup_supervises_only_the_new_turn():
    from persona_data.models import digest
    from persona_loom.media_dataset import recorded_followup_targets

    original = [{"role": "user", "content": "现在跟谁说话？"}, {"role": "assistant", "content": "跟你说话哦。"}]
    parent = {"id": "talk", "plan": {"split": "train", "evidence_ids": ["clip"]},
              "messages": original, "supervised_assistant_indices": [0]}
    receipt = {"digest": digest(parent), "classification": {"origin": "verified_source_pair"}}
    binding = {"id": "talk", "digest": digest(parent), "evidence_id": "clip"}
    research = {"documents": [{"id": "audio", "media_audio_sha256": "sha", "source_split": "train"}],
                "evidence": [{"id": "clip", "document_id": "audio", "source_type": "reviewed_clip",
                              "split": "train", "status": "eligible", "quote": original[1]["content"]}]}
    dialogue = [*original, {"role": "user", "content": "我没报名字，你认得我吗？"},
                {"role": "assistant", "content": "你还没说名字呀。"}]
    assert recorded_followup_targets(parent, receipt, binding, dialogue, research) == [1]
    with pytest.raises(ValueError, match="保留录音原始来回"):
        recorded_followup_targets(parent, receipt, binding, [original[0], dialogue[-1], *dialogue[2:]], research)
    with pytest.raises(ValueError, match="训练区原始互动"):
        recorded_followup_targets(parent, {**receipt, "classification": {"origin": "source_reply_simulated_cue"}},
                                  binding, dialogue, research)
