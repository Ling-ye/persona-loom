"""Ingest local, source-located evidence packages after collection/transcription."""
from pathlib import Path

from ..models import StrictModel, digest
from .contracts import EvidenceItem, InteractionFragment


class SourcePackage(StrictModel):
    version_id: str
    document_id: str
    text: str
    source_path: str
    source_sha256: str
    evidence: list[EvidenceItem]
    interactions: list[InteractionFragment]


def ingest(store, package_path):
    package = SourcePackage.model_validate_json(Path(package_path).read_text(encoding="utf-8"))
    source = Path(package.source_path)
    if not source.is_absolute():
        source = Path(package_path).resolve().parent / source
    text = source.read_text(encoding="utf-8")
    if text != package.text or digest(text) != package.source_sha256:
        raise ValueError("Source snapshot does not match package text/hash")
    evidence_ids = {e.id for e in package.evidence}
    for e in package.evidence:
        if e.version_id != package.version_id or e.document_id != package.document_id:
            raise ValueError("Evidence refers to another source")
        if e.source_sha256 != package.source_sha256 or text[e.start:e.end] != e.quote:
            raise ValueError("Evidence span or hash mismatch")
        if any(t.operation != "original" for t in e.lineage):
            raise ValueError("Synthetic/translated material cannot become original evidence")
        if e.preceding_question and e.preceding_question not in text[:e.start]:
            raise ValueError("Question is not present before the reply")
    for interaction in package.interactions:
        if interaction.evidence_id not in evidence_ids:
            raise ValueError("Interaction lacks package evidence")
        e = next(e for e in package.evidence if e.id == interaction.evidence_id)
        if interaction.reply != e.quote or interaction.speaker != e.speaker:
            raise ValueError("Interaction reply/speaker differs from evidence")
        if interaction.question and interaction.question not in text[:e.start]:
            raise ValueError("Interaction question is not source-grounded")
    store.put("source_package", package.version_id, package)
    for e in package.evidence:
        store.put("evidence", e.id, e)
    for i in package.interactions:
        store.put("interaction", i.id, i)
    return {"evidence": len(package.evidence), "interactions": len(package.interactions),
            "needs_review": sum(e.status == "needs_review" for e in package.evidence)}
