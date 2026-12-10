"""Detect repetitive replies and rank checkpoints on frozen live dialogue prompts."""
import unicodedata


def _speech_characters(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def has_runaway_repetition(text: str, finish: str, tokens: int, limit: int) -> bool:
    if repeated_at_limit(text, finish, tokens, limit):
        return True
    # A model can resume briefly or emit EOS after an otherwise exact loop.
    chars = _speech_characters(text)
    for period in range(1, min(24, len(chars) // 8) + 1):
        required = max(48, 8 * period)
        run = period
        for left, right in zip(chars, chars[period:]):
            run = run + 1 if left == right else period
            if run >= required:
                return True
    return False


def repeated_at_limit(text: str, finish: str, tokens: int, limit: int) -> bool:
    """Look for a sustained short cycle at the end of a length-capped response."""
    if finish == "stop" or tokens < limit:
        return False
    tail = _speech_characters(text)[-120:]
    if len(tail) < 48:
        return False
    for period in range(1, min(24, len(tail) // 4) + 1):
        matches = sum(left == right for left, right in zip(tail, tail[period:]))
        if matches >= 0.85 * (len(tail) - period):
            return True
    return False


def development_order(candidate: dict) -> tuple:
    return (candidate["repeat_cap_cases"], -candidate["usable_cases"],
            candidate["all_cap_cases"], candidate["validation_loss"], candidate["step"])


def whole_dialogue_order(candidate: dict) -> tuple:
    """Count an episode only when all of its turns pass on the model's own history."""
    return (-candidate["whole_dialogue_cases"], *development_order(candidate))
