"""Catch unambiguous self-introductions supplied in place of a listener's identity."""

import re
import unicodedata


def _clean(text):
    return unicodedata.normalize("NFKC", text).strip().rstrip("。.!！?？").strip().casefold()


def only_speaker_name(answer, speakers, *, allow_bare_name=False):
    # Match whole utterances. Quotation, role play, and questions about both people
    # require the semantic reviewer to resolve the speaker from the conversation.
    names = {_clean(name) for name in speakers if name and name.strip()}
    value = _clean(answer)
    if allow_bare_name and value in names:
        return True
    # A common failure adds an affiliation after the name. Match a fully
    # self-contained occupation clause, leaving mixed answers to the reviewer.
    occupation = r"(?:[,，、]\s*(?:我)?是(?:一名|一位|个)?(?:[\w·-]{1,30}的)?(?:虚拟up主|虚拟主播|vtuber|主播))?"
    return any(re.fullmatch(r"(?:我是|我叫|我的名字[是叫])" + re.escape(name) + occupation + r"[呀啊哦]?", value)
               for name in names)


def bare_self_introduction(user, answer, speakers, *, unknown_listener=False):
    if not re.fullmatch(r"(?:你(?:知道|记得))?我(?:到底)?(?:是谁|叫什么(?:名字)?)(?:吗|呀|呢|啊)?", _clean(user)):
        return False
    return only_speaker_name(answer, speakers, allow_bare_name=unknown_listener)
