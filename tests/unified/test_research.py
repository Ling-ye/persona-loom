import json
from pathlib import Path

import pytest
from persona_data.loom.store import write_json
from persona_loom.research import collect, capture, Extraction, Extracted, ConflictReport
from persona_loom.contracts import RunSpec
from persona_data.http_client import Http


class Extractor:
    def generate(self,prompt,schema):
        if schema is ConflictReport:
            return ConflictReport(conflicts=[])
        data = json.loads(prompt.split("\n",1)[1])
        text = data["text"]
        quote = text.split("\n")[-1]
        return Extraction(source_class="user_reference",source_reason="local",gaps=[],items=[
            Extracted(quote=quote,meaning="原文所示事实",kind="fact",topic="身份与设定",speaker=None,
                      character_knows=True,knowledge_reason="原文明确",suspected_conflict=False),
            Extracted(quote=quote,meaning="原作表达",kind="expression",topic="表达方式",speaker="星灯",
                      character_knows=True,knowledge_reason="角色原话",suspected_conflict=False),
            Extracted(quote="不在原文里的假引文",meaning="不能接收",kind="fact",topic="身份与设定",speaker=None,
                      character_knows=True,knowledge_reason="无",suspected_conflict=False)])


class NoSearch:
    def discover(self,*_):
        raise AssertionError("offline must not search")


def test_offline_sources_provenance_dedup_and_quote_validation(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    for i in range(3):
        (source / f"{i}.txt").write_text(f"第{i}个独立场景\n星灯：今天想去第{i}处看星星。")
    (source / "copy.txt").write_text((source / "0.txt").read_text())
    root = tmp_path / "run"
    root.mkdir()
    write_json(root / "identity.json",{"candidates":[{"name":"星灯","world":"原创","aliases":[]}],"selected":0})
    spec = RunSpec(character="星灯",model="base",teacher_model="teacher",search_model="search",sources=[str(source)],supplement_web=False)
    result = collect(root,spec,Extractor(),NoSearch())
    assert result["ready"]
    assert len(result["duplicates"]) == 1
    assert len(result["invalid_extractions"]) == 3
    assert len(result["evidence"]) == 6
    assert set(json.loads((root/"source-splits.json").read_text()).values()) == {"train","validation","test"}
    for evidence in result["evidence"]:
        doc = next(d for d in result["documents"] if d["id"] == evidence["document_id"])
        original = (root/doc["text_file"]).read_text()
        assert original[evidence["start"]:evidence["end"]] == evidence["quote"]


def test_training_jsonl_cannot_masquerade_as_reference_documents(tmp_path):
    path = tmp_path/"dialogue.jsonl"
    path.write_text(json.dumps({"messages":[{"role":"user","content":"hi"}]}))
    http = Http()
    try:
        with pytest.raises(ValueError):
            capture(tmp_path/"run",str(path),http)
    finally:
        http.client.close()


def test_transcript_speaker_overrides_a_teachers_misattribution(tmp_path):
    source = tmp_path/"input"
    source.mkdir()
    for i in range(3):
        (source/f"{i}.txt").write_text(f"第{i}场\n旁人：我刚才说的是第{i}个地方。")
    root = tmp_path/"run"
    write_json(root/"identity.json",{"candidates":[{"name":"星灯","world":"原创","aliases":[]}],"selected":0})
    spec = RunSpec(character="星灯",model="base",sources=[str(source)],supplement_web=False)
    result = collect(root,spec,Extractor(),NoSearch())
    voices = [r for r in result["evidence"] if "expression" in r["uses"]]
    assert len(voices)==3
    assert not result["ready"]
    assert all(r["status"]=="needs_review" and r["attribution"]=="third_party" for r in voices)
    assert all("source_speaker_mismatch: 旁人" in r["limitations"] for r in voices)
