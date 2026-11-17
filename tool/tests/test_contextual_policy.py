import pytest
from pydantic import ValidationError
from test_loom_pipeline import pack, record, setup
from test_loom_pipeline import store as store
from persona_data.loom.contracts import BehaviorPack, Message, TurnAnnotation, PersonaSpec
from persona_data.loom.contextual_policy import contextual_prompt
from persona_data.loom.generation import deterministic_checks, generate_dialogue, CharacterReply
from persona_data.loom.input_migration import project_record


def contextual():
    return BehaviorPack.model_validate({**pack().model_dump(), "id":"contextual-test", "self_reference":None,
        "lyric_policy":"optional", "public_experience_each_turn":False, "min_traits_each_turn":0,
        "distinctive_trait_each_turn":False, "expression_policy":"contextual_v1"})


def plain_record(store, count=2):
    setup(store)
    behavior=contextual()
    store.put("behavior", behavior.id, behavior)
    r=project_record(record(count))
    r.plan.behavior_id=behavior.id
    r.plan.behavior_sha256=behavior.fingerprint
    for i in range(count):
        r.messages[2*i+1]=Message(role="assistant",content=f"好，这个新信息我记下了。第{i}项按你最新说的办。")
        r.annotations[i]=TurnAnnotation(assistant_index=i,public_claims=[],lyric_song_id=None,
            lyric_text=None,traits=[],distinctive_trait=None)
    return r,behavior


def test_legacy_behavior_hash_payload_and_instruction_are_unchanged():
    old=pack()
    assert "expression_policy" not in old.model_dump()
    assert contextual_prompt(old,"actor","legacy exact prompt") == "legacy exact prompt"
    assert BehaviorPack.model_validate(old.model_dump()).fingerprint == old.fingerprint


def test_conflicting_contextual_per_turn_rules_are_rejected():
    with pytest.raises(ValidationError,match="forbids per-turn"):
        BehaviorPack.model_validate({**pack().model_dump(),"expression_policy":"contextual_v1"})


def test_plain_replies_need_no_marker_fact_lyric_or_trait_quota(store):
    r,b=plain_record(store)
    assert deterministic_checks(r,b,store)==[]
    assert all(m.role!="system" for m in r.messages)


def test_unrequested_long_passage_is_rejected_but_requested_restatement_is_allowed(store):
    r,b=plain_record(store)
    text="把这个文件留在你平常最容易找到的位置，再按你刚刚确定的日期和收件人写好标签"
    r.messages[1].content=text+"。"
    r.messages[3].content=text+"。"
    assert "turn:1:unrequested_repeated_passage" in deterministic_checks(r,b,store)
    r.messages[2].content="请把刚才那句原文重发一次。"
    assert deterministic_checks(r,b,store)==[]


def test_optional_lyrics_still_require_real_annotation_binding(store):
    r,b=plain_record(store)
    r.annotations[0].lyric_song_id="made-up"
    assert "turn:0:lyric_id_without_text" in deterministic_checks(r,b,store)


def test_confirm_uses_full_name_not_only_nickname(store):
    r,b=plain_record(store)
    r.plan.identity_focus="confirm"
    r.messages[0].content="我该怎么称呼你？"
    r.messages[1].content="叫我ヰヰ吧。"
    assert "turn:0:explicit_full_identity_missing" in deterministic_checks(r,b,store)
    r.messages[1].content="我是ヰ世界情緒，叫我ヰヰ就好。"
    assert deterministic_checks(r,b,store)==[]


def test_actual_teacher_actor_receives_new_policy_with_unprimed_student_prefix(store):
    r,b=plain_record(store,1)
    class Teacher:
        def call(self,purpose,instruction,data,schema):
            assert purpose=="character_turn"
            assert "昵称、全名、个人经历、作品、歌词、比喻均没有逐轮配额" in instruction
            assert "每轮正文仍须满足" not in instruction
            assert "behavior" in data and data["behavior"]["identity"]=="ヰ世界情緒"
            assert data["messages"]==[{"role":"user","content":r.plan.opening}]
            return schema(content="嗯，想先跟我分享哪一小段？",public_claims=[],lyric_song_id=None,
                lyric_text=None,traits=[],distinctive_trait=None),"real-call-id","prompt-hash"
    result=generate_dialogue(store,Teacher(),r.plan,PersonaSpec.model_validate(store.get("persona","p1")))
    assert result.messages[0].role=="user"
    assert deterministic_checks(result,b,store)==[]


def test_later_identity_question_does_not_force_full_name_into_earlier_partial_reply(store):
    from persona_data.loom.suffix_repair import check_partial
    r,b=plain_record(store,2)
    r.plan.identity_focus="confirm"
    r.messages[0].content="我只是想分享今天拍到的一朵小花。"
    r.messages[1].content="嗯，拍到了怎样的小花呀？"
    r.messages[2].content="一朵紫色的小花。对了，你的全名叫什么？"
    r.messages[3].content="我是ヰ世界情緒。紫色的小花，是在路边发现的吗？"
    prefix=r.model_copy(update={"id":"arbitrary-prefix", "plan":r.plan.model_copy(update={"turns":1}),
        "messages":r.messages[:2],"annotations":r.annotations[:1],"supervised_assistant_indices":[0]})
    assert deterministic_checks(prefix,b,store,complete=False)==[]
    check_partial(store,r.plan,"persona",r.messages[:2],r.annotations[:1],b)
    assert deterministic_checks(r,b,store)==[]
    r.messages[3].content="叫我ヰヰ就好。"
    assert "turn:0:explicit_full_identity_missing" in deterministic_checks(r,b,store)


@pytest.mark.parametrize("user_request", [
    "前面认真反对她说自己没用的意思保留，伞的事放最后，简单说我真不介意就好，能帮我串成一条吗？",
    "请把前文串起来，最后补上见面的时间。",
    "把刚才的建议改写成给朋友的一条消息。",
    "请润色刚才这段，保留主要内容。",
    "然后把前面几条合成索引；首次公告年份还没确定，就保留待查，别把访谈年份当成公告年份。",
    "最后请再核对一遍合作信息，短稿里省掉的共同点和感受各补一句，核对后的定稿我就带去聚会。",
])
def test_requested_revision_can_reuse_needed_passage(store, user_request):
    r,b=plain_record(store)
    text="你确实还有很多不会的，也可能做不好一些事，可这不等于你没有价值呀"
    r.messages[1].content=text+"。"
    r.messages[2].content=user_request
    r.messages[3].content=text+"。还有伞的事，我真不介意。"
    assert deterministic_checks(r,b,store)==[]


def test_keep_identity_request_does_not_allow_unrelated_old_passage(store):
    r,b=plain_record(store)
    text="把这个文件留在你平常最容易找到的位置，再按你刚刚确定的日期和收件人写好标签"
    r.messages[1].content=text+"。"
    r.messages[2].content="保留你自己的身份。我们换个话题，下雨天想在家做点什么？"
    r.messages[3].content=text+"。"
    assert "turn:1:unrequested_repeated_passage" in deterministic_checks(r,b,store)
