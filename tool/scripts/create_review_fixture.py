"""Synthetic UI fixture, deliberately separate from all source and training stores."""
import argparse
from pathlib import Path

from persona_data.loom.review_ui import write_review_page
from persona_data.loom.store import write_json, write_rows

parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
root = parser.parse_args().output
root.mkdir(parents=True, exist_ok=True)
source = {"id": "TEST-source", "title": "合成测试素材，不是本人发言", "start_seconds": 10,
          "end_seconds": 20, "url": "https://example.test/video", "question": "TEST question",
          "reply": "TEST Japanese transcript", "translation_zh": "TEST 中文译文", "speaker": "TEST speaker",
          "before": "TEST before", "after": "TEST after"}
pair = {"id": "TEST-pair", "history": [{"role": "user", "content": "TEST sharing"}],
        "A": "TEST A </script><script>window.bad=true</script>", "B": "TEST B", "winner": None, "reason": ""}
multi = {"id": "TEST-multi", "messages": [{"role": "user", "content": "TEST 旧信息"},
          {"role": "assistant", "content": "TEST 初始理解"}, {"role": "user", "content": "TEST 更正"},
          {"role": "assistant", "content": "TEST 使用新信息"}], "accepted": None, "reason": ""}
binding = {"kind": "synthetic-browser-test-only", "version": 1}
write_review_page(root / "review.html", "PersonaLoom 审核页面测试（合成内容）", [
    {"key": "source-clips", "title": "测试源片段", "mode": "source", "rows": [source]},
    {"key": "blind-pairs", "title": "测试匿名比较", "mode": "pair", "rows": [pair]},
    {"key": "multi-turn", "title": "测试多轮抽查", "mode": "dialogue", "rows": [multi]}], binding)
write_json(root / "empty-draft.json", {"binding": binding, "labels": {}})
write_rows(root / "valid-source.jsonl", [{**source, "decision": "accept", "reason": "TEST round-trip"}])
write_rows(root / "tampered-source.jsonl", [{**source, "reply": "tampered", "decision": "accept", "reason": "test"}])
write_rows(root / "blank-source.jsonl", [{**source, "decision": None, "reason": ""}])
write_rows(root / "duplicate-source.jsonl", [{**source, "decision": "accept", "reason": "test"}] * 2)
write_rows(root / "valid-pairs.jsonl", [{**pair, "winner": "A", "reason": "TEST round-trip"}])
write_rows(root / "valid-multi.jsonl", [{**multi, "accepted": True, "reason": "TEST round-trip"}])
print(root / "review.html")
