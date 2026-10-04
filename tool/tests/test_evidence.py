from persona_data.build import EvidenceBatch, prepare_evidence
from persona_data.models import Character, Config, Document, RawDocument, Reference, Source
from persona_data.store import Store


def test_batched_evidence_requires_exact_quote_attribution_and_current_usage(tmp_path):
    config = Config(character=Character(id="star", name="星灯"),
                    sources=[Source(id="interviews", channel="web", adapter="web_public",
                                    attribution="mixed", usages=["style", "facts"])],
                    workspace=str(tmp_path / "workspace"))
    store = Store(config.workspace)
    versions = []
    for index in range(3):
        body = f"星灯说：我喜欢先观察第{index}种颜色，然后慢慢画出心中想表达的景色，也愿意继续尝试新的方法。"
        doc = Document(identity=str(index), url=f"https://example.org/{index}", text=body)
        versions.append(store.save_document("star", "interviews", doc, RawDocument(
            reference=Reference(url=doc.url), data=body.encode(), mime="text/plain")))
    documents = store.selected_documents(config)

    class Teacher:
        calls = 0
        def generate(self, prompt, schema):
            self.calls += 1
            assert schema == EvidenceBatch
            return EvidenceBatch.model_validate({"items": [
                {"version_id": d["id"], "kind": "style", "quote": d["document"]["text"],
                 "meaning": "观察之后再表达", "speaker": "星灯", "attribution": "first_person", "confidence": 5}
                for d in documents
            ] + [
                {"version_id": documents[0]["id"], "kind": "facts", "quote": "This quote is not present in any source.",
                 "meaning": "杜撰的经历", "speaker": "星灯", "attribution": "first_person", "confidence": 5},
                {"version_id": documents[0]["id"], "kind": "style", "quote": documents[0]["document"]["text"],
                 "meaning": "其他人", "speaker": "另一位角色", "attribution": "first_person", "confidence": 5},
            ]})

    teacher = Teacher()
    evidence = prepare_evidence(config, store, documents, teacher)
    assert len(evidence) == 3
    assert teacher.calls == 1
    assert all(e["offset"] == 0 and e["speaker"] == "星灯" for e in evidence)
    assert prepare_evidence(config, store, documents, teacher) == evidence
    assert teacher.calls == 1
    store.close()
