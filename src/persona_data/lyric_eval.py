"""Score raw standalone responses without repairing them or claiming semantic quality."""
from collections import Counter


def score_responses(responses, library, expected_ids=None):
    ids = [row["id"] for row in responses]
    if not responses or len(set(ids)) != len(ids):
        raise ValueError("Responses must have non-empty unique IDs")
    if expected_ids is not None and set(ids) != set(expected_ids):
        raise ValueError("Missing or extra benchmark responses")
    all_lines = {line["text"] for line in library["lines"]}
    trained_lines = {line["text"] for line in library["lines"] if line["split"] == "train"}
    endings, details = Counter(), []
    for row in responses:
        text = row["response"].rstrip()
        final_line = text.splitlines()[-1] if text else ""
        has_suffix = "\n♪ " in text and final_line.startswith("♪ ")
        lyric = final_line.removeprefix("♪ ") if has_suffix else ""
        exact = has_suffix and lyric in all_lines
        learned = has_suffix and lyric in trained_lines
        if exact:
            endings[lyric] += 1
        details.append({"id": row["id"], "singing_suffix": has_suffix,
                        "exact_supplied_lyric": exact, "exact_training_lyric": learned})
    total = len(responses)
    return {"count": total, "singing_suffix_rate": sum(r["singing_suffix"] for r in details) / total,
            "exact_supplied_lyric_rate": sum(r["exact_supplied_lyric"] for r in details) / total,
            "exact_training_lyric_rate": sum(r["exact_training_lyric"] for r in details) / total,
            "unique_correct_endings": len(endings), "max_same_ending": max(endings.values(), default=0),
            "context_quality": "requires_human_review", "raw_responses_unchanged": True, "details": details}
