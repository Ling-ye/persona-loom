from types import SimpleNamespace

import pytest

from persona_loom.chat_worker import answer
from persona_loom.recording_selection import has_runaway_repetition


class Model:
    def __init__(self, *replies):
        self.engine = SimpleNamespace(template=SimpleNamespace(default_system=""))
        self.replies = iter(replies)
        self.calls = []

    def chat(self, messages, **options):
        self.calls.append((messages.copy(), options))
        return [next(self.replies)]


def reply(text, finish="stop", tokens=12):
    return SimpleNamespace(response_text=text, finish_reason=finish, response_length=tokens)


QUESTION = [{"role": "user", "content": "拼图还差几块？"}]


@pytest.mark.parametrize("text", ["还差两块，还差两块。", "拼拼拼好了。", "慢点，慢点，慢点。"])
def test_spoken_repetitions_keep_the_first_generation(text):
    model = Model(reply(text))
    assert answer(model, QUESTION) == text
    assert model.calls == [(QUESTION, {"system": "", "max_new_tokens": 384, "do_sample": False})]


@pytest.mark.parametrize("bad", [
    reply("我去找最后一块，" + "我" * 360, "length", 384),
    reply("找到了，" + "这个" * 180, "length", 384),
    reply("这事" + "不一定，" * 30 + "好了。", "stop", 105),
])
def test_regenerates_once_using_the_same_history(bad):
    history = [*QUESTION, {"role": "assistant", "content": "还差两块边角。"},
               {"role": "user", "content": "最左边那块呢？"}]
    model = Model(bad, reply("左边那块在盒盖里。"))
    assert answer(model, history) == "左边那块在盒盖里。"
    assert [msgs for msgs, _ in model.calls] == [history, history]
    assert model.calls[1][1] == {**model.calls[0][1], "repetition_penalty": 1.18}


def test_regular_long_reply_keeps_the_original_output():
    text = "".join(chr(0x4e00 + i) for i in range(384))
    model = Model(reply(text, "length", 384))
    assert answer(model, QUESTION) == text
    assert len(model.calls) == 1


@pytest.mark.parametrize("second", [
    reply("好吧，" * 128, "length", 384),
    reply("".join(chr(0x4e00 + i) for i in range(384)), "length", 384),
    reply(" "),
])
def test_unusable_retry_is_never_returned(second):
    model = Model(reply("我" * 384, "length", 384), second)
    with pytest.raises(ValueError):
        answer(model, QUESTION)
    assert len(model.calls) == 2


def test_long_answer_with_a_natural_refrain_remains_usable():
    text = " ".join(f"第{i}段，我知道，我知道，现在说第{i}件事。" for i in range(16))
    assert not has_runaway_repetition(text, "stop", 200, 384)
