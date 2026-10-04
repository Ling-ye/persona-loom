import json

from persona_data.build import export
from persona_data.models import Character, Config, Source
from persona_data.store import Store


def test_changed_export_invalidates_prior_validation(tmp_path):
    config = Config(character=Character(id="star", name="星灯"),
                    sources=[Source(id="local", channel="local", adapter="local_import")],
                    workspace=str(tmp_path))
    store = Store(tmp_path)
    snapshot = {"sources":[s.model_dump() for s in config.selected()], "versions":[], "evidence_ids":[]}
    store.save_build("fixture", "star", snapshot, 2, profile={"style_guide":["自然回应"]})
    def add_sample(text):
        store.save_sample("fixture", "train", {"category":"daily","scenario":text,"evidence_ids":[],
            "messages":[{"role":"user","content":text},{"role":"assistant","content":"原创中文回答。"}]},
            {}, True, 30)
    add_sample("first")
    root = export(config, store, "fixture")
    hashes = json.loads((root / "manifest.json").read_text())["files"]
    report = root / "llamafactory_validation.json"
    report.write_text(json.dumps({"passed":True,"files":hashes}), encoding="utf-8")
    export(config, store, "fixture")
    assert json.loads(report.read_text())["passed"]
    add_sample("second")
    export(config, store, "fixture")
    assert json.loads(report.read_text())["status"] == "stale"
    assert not json.loads(report.read_text())["passed"]
    store.close()
