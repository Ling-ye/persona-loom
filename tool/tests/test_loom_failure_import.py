"""The existing real-model failure import remains distinct from suffix regeneration."""
from types import SimpleNamespace

import pytest
from test_loom_pipeline import approved, record, setup

from persona_data.loom import repair
from persona_data.loom.store import Store, write_json, write_rows


@pytest.mark.parametrize("all_turns", [False, True])
def test_actual_failure_import_keeps_history_masks_it_and_retires_case(tmp_path, monkeypatch, all_turns):
    candidate = record(3)
    candidate.failure_case_ids = ["TEST-case"]
    candidate.supervised_assistant_indices = [0, 1, 2] if all_turns else [2]
    write_json(tmp_path / "candidate.json", candidate)
    write_rows(tmp_path / "responses.jsonl", [{"response_id": "TEST-response", "case_id": "TEST-case",
        "messages": [m.model_dump() for m in candidate.messages[:-1]], "text": "TEST actual wrong answer"}])
    reviewed = []
    def review(store, teacher, r):
        reviewed.append(r)
        assert r.messages == candidate.messages and r.supervised_assistant_indices == [2]
        return r.model_copy(update={"reviews": [approved()]})
    monkeypatch.setattr(repair, "review_dialogue", review)
    with Store(tmp_path / "db") as store:
        setup(store)
        args = (store, SimpleNamespace(), tmp_path / "candidate.json", tmp_path / "responses.jsonl", "TEST-response")
        if all_turns:
            with pytest.raises(ValueError, match="only the repaired final"):
                repair.import_repair(*args)
            assert not reviewed and not store.used_evaluations()
        else:
            result = repair.import_repair(*args)
            assert result["accepted"] and result["retired_cases"] == ["TEST-case"]
            assert store.used_evaluations() == {"TEST-case"}
            assert store.get("accepted", candidate.plan.id)["supervised_assistant_indices"] == [2]
