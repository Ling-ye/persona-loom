"""Model choices shared by the role workspace forms."""

from .contracts import DEFAULT_SEARCH_MODEL

TEACHER_MODELS = {
    "codex": ("gpt-6.1-sol", "gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.1-terra"),
    "openai": ("gpt-5-mini", "gpt-4.1", "gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.2-astra"),
}
SEARCH_MODELS = (DEFAULT_SEARCH_MODEL, *TEACHER_MODELS["openai"])
