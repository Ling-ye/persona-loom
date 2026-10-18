import json

import pytest

from persona_data.record_export import export_records, sha


def test_export_is_offline_preserves_bytes_and_splits_supervision(tmp_path):
    source = tmp_path / "source.jsonl"
    rows = [{"sample_id": "a", "split": "train", "supervision": "last_assistant", "failure_case": {"id": "f"},
             "messages": [{"role": "system", "content": ""}, {"role": "user", "content": "问题"},
                          {"role": "assistant", "content": "回答"}]}]
    source.write_text("\n".join(json.dumps(row) for row in rows))
    output = tmp_path / "snapshot"
    result = export_records(source, output)
    assert sha(source) == sha(output / "records.jsonl") == result["source_sha256"]
    assert (output / "train_last_assistant.jsonl").exists()
    assert not (output / "train_all_assistant.jsonl").exists()
    with pytest.raises(ValueError, match="new dataset"):
        export_records(source, output)


def test_export_rejects_failed_history_supervision_before_writing(tmp_path):
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps({"sample_id": "a", "split": "train", "failure_case": {"id": "f"},
        "messages": [{"role": "system", "content": ""}, {"role": "user", "content": "问题"},
                     {"role": "assistant", "content": "回答"}]}))
    with pytest.raises(ValueError, match="Failure histories"):
        export_records(source, tmp_path / "output")
    assert not (tmp_path / "output").exists()
