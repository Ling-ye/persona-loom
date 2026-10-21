"""Synthetic, verified-release fixture isolates calibration worker lifecycle."""
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_loom_pipeline import approved, record, setup

from persona_data.loom import calibration
from persona_data.loom.cli import recipe_at
from persona_data.loom.execution import request_pause
from persona_data.loom.generation import CharacterReply
from persona_data.loom.store import Store, read_rows, write_rows
from persona_data.loom.teacher import Teacher
from persona_data.models import AdapterError, digest


class Backend:
    config = SimpleNamespace(model="TEST", reasoning_effort="high")
    capacity_handler = None
    last_receipt = None

    def __init__(self, root, recipe_id, pause, transient, label_drift=False):
        self.root, self.recipe_id, self.pause, self.transient = root, recipe_id, pause, transient
        self.label_drift = label_drift
        self.barrier = threading.Barrier(2)
        self.lock = threading.Lock()
        self.calls = self.active = self.peak = 0

    def generate(self, prompt, schema):
        with self.lock:
            self.calls += 1
            sequence = self.calls
            self.active += 1
            self.peak = max(self.peak, self.active)
        if sequence <= 2:
            self.barrier.wait(timeout=5)
            if self.pause and sequence == 1:
                request_pause(self.root, self.recipe_id, "TEST pause calibration")
        time.sleep(.01)
        with self.lock:
            self.active -= 1
        if self.transient and sequence == 1:
            raise AdapterError("transport", "TEST transient failure")
        if schema is calibration.PairJudgment:
            return schema(winner="A", reason="TEST PRIVATE JUDGE")
        note = record(1).annotations[0].model_dump(exclude={"assistant_index", "simulated_reaction"})
        if self.label_drift:
            note['distinctive_trait'] = 'TEST independently declared feature'
        return schema(content="TEST alternative ヰヰ参加公开演出。ああ", **note)


@pytest.mark.parametrize("pause,transient,limit,label_drift", [
    (False,False,None,False), (True,False,None,False), (False,True,None,False),
    (False,False,7,False), (False,False,None,True)])
def test_calibration_is_bounded_resumable_ordered_and_keeps_human_labels_blank(tmp_path, monkeypatch, pause, transient, limit, label_drift):
    recipe = recipe_at(Path(__file__).parents[1] / "configs/loom-pilot-v2-r14.yaml")
    release = tmp_path / "release"
    release.mkdir()
    (release / "manifest.json").write_text("{}")
    records = []
    categories = [k for k, n in {"alignment":8, "knowledge":8, "reaction":12, "memory":8, "general":4}.items()
                  for _ in range(n)]
    for i, category in enumerate(categories):
        source = record(2 if i % 2 == 0 else 7)
        source.id = f"TEST-source-{i}"
        source.plan.id = f"TEST-plan-{i}"
        source.plan.run_fingerprint = "TEST"
        source.plan.category = category
        source.plan.history_skill = ("纠正误解", "话题切换", "记忆更新")[(i // 2) % 3]
        source.messages[1].content += f" TEST scenario {i}"
        records.append(source)
    write_rows(release / "conversations.jsonl", records)
    monkeypatch.setattr(calibration, "verify_release", lambda _: SimpleNamespace(
        complete=True, recipe_sha256=digest(recipe.model_dump())))
    monkeypatch.setattr(calibration, "review_dialogue", lambda s, t, r: r.model_copy(update={"reviews":[approved()]}))
    root = tmp_path / "store"
    with Store(root) as store:
        setup(store)
        owner, put = threading.get_ident(), store.put
        def checked_put(*args):
            assert threading.get_ident() == owner
            return put(*args)
        store.put = checked_put
        backend = Backend(root, recipe.id, pause, transient, label_drift)
        teacher = Teacher(store, backend)
        output = tmp_path / "bundle"
        result = calibration.prepare_calibration(store, teacher, recipe, output, release,
                                                 concurrency=3, max_inflight=2, max_new=limit)
        if pause:
            assert result["status"] == "paused" and not output.exists()
            assert store.objects("teacher_call") and not store.objects("accepted")
            with pytest.raises(ValueError, match="--resume"):
                calibration.prepare_calibration(store, teacher, recipe, output, release, concurrency=2)
            result = calibration.prepare_calibration(store, teacher, recipe, output, release,
                                                     concurrency=3, max_inflight=2, resume=True)
        if limit:
            previous = 0
            while result['status'] == 'incomplete':
                assert not output.exists() and previous < result['pairs'] <= previous + limit
                previous = result['pairs']
                result = calibration.prepare_calibration(store, teacher, recipe, output, release,
                                                         concurrency=3, max_inflight=2, max_new=limit)
        assert result["status"] == "awaiting_human_labels"
        assert backend.peak == 2 and backend.calls == 80 + transient
        assert len(store.objects("calibration_technical_failure")) == transient
        pairs = read_rows(output / "blind-pairs.jsonl")
        assert len(pairs) == 40 and all(r["winner"] is None and r["reason"] == "" for r in pairs)
        multi = read_rows(output / "multi-turn.jsonl")
        assert len(multi) == 8 and all(r["accepted"] is None for r in multi)
        assert len(store.objects("calibration_pair_checkpoint")) == 40
        normalizations = store.objects('calibration_annotation_normalization')
        assert len(normalizations) == (40 if label_drift else 0)
        if label_drift:
            raw = [r['result'] for r in store.objects('teacher_call') if r['purpose']=='calibration_alternative']
            assert all(r['distinctive_trait'] not in r['traits'] for r in raw)
            alternatives = read_rows(output/'private-alternatives.jsonl')
            for row in alternatives:
                candidate = row['candidate']
                note = candidate['annotations'][-1]
                assert note['distinctive_trait'] in note['traits']
                assert candidate['messages'][-1]['content']=='TEST alternative ヰヰ参加公开演出。ああ'
                assert ':annotation:' in candidate['id']
            assert all(r['content_changed'] is False and r['independent_review_required'] for r in normalizations)
        assert not store.objects("accepted") and not store.objects("human_review")
        html = (output / "review.html").read_text()
        assert "TEST PRIVATE JUDGE" not in html and "teacher_winner" not in html
        again = tmp_path / "replayed-bundle"
        calibration.prepare_calibration(store, teacher, recipe, again, release, concurrency=2, max_inflight=2)
        assert backend.calls == 80 + transient  # Complete pairs, not just raw replies, are durable.
        assert read_rows(again / "blind-pairs.jsonl") == pairs
        assert json.loads((again / "binding.json").read_text()) == json.loads((output / "binding.json").read_text())
        (output/'private-annotation-normalizations.jsonl').write_text('TEST altered provenance\n')
        with pytest.raises(ValueError,match='Original calibration bundle changed'):
            calibration.import_calibration(store,output,output/'blind-pairs.jsonl',output/'multi-turn.jsonl')


@pytest.mark.parametrize('traits,distinctive,enabled,expected', [
    (['one','two'],None,True,False), (['one','two'],'',True,False),
    (['one','two'],'one',True,False), (['one'],'declared',True,False),
    (['one','two'],'declared',False,False), (['one','two'],'declared',True,True)])
def test_trait_annotation_closure_never_invents_missing_features_or_changes_text(traits,distinctive,enabled,expected):
    note = record(1).annotations[0].model_dump(exclude={'assistant_index','simulated_reaction'})
    note.update(traits=traits,distinctive_trait=distinctive)
    raw = CharacterReply(content='UNEDITED original content',**note)
    before = raw.model_dump()
    normalized = calibration.normalize_trait_annotation(raw,SimpleNamespace(
        distinctive_trait_each_turn=enabled,min_traits_each_turn=2))
    assert raw.model_dump()==before
    assert normalized.model_dump(exclude={'traits'})==raw.model_dump(exclude={'traits'})
    assert normalized.traits==([*traits,distinctive] if expected else traits)
