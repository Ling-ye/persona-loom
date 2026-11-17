"""Output-language policy without treating Chinese characters as the only valid text."""

import re


def matches_language(text, language):
    primary = language.lower().split("-")[0]
    if not text.strip():
        return False
    if primary == "zh":
        return bool(re.search(r"[\u4e00-\u9fff]", text))
    if primary == "ja":
        return bool(re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", text))
    if primary == "en":
        return bool(re.search(r"[A-Za-z]", text))
    return any(c.isalpha() for c in text)
