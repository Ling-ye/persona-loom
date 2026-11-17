"""Portable supervision metadata; no training framework is imported here."""
from __future__ import annotations

from pydantic import Field

from .models import StrictModel, digest


class ResponseCase(StrictModel):
    case_id: str
    model_id: str
    model_sha256: str
    generation: dict
    history: list[dict[str, str]] = Field(default_factory=list)
    user: str
    response: str
    failure_reason: str
    evidence_ids: list[str]
    source_file_sha256: str


def validate_messages(messages, *, prompt=False):
    if not messages or messages[0].get('role') != 'system':
        raise ValueError('Require one explicit system message (empty content allowed)')
    dialogue = messages[1:]
    if not dialogue or len(dialogue) % 2 != (1 if prompt else 0):
        raise ValueError('Incomplete alternating dialogue')
    for i, message in enumerate(dialogue):
        if (set(message) != {'role', 'content'} or
                message['role'] != ('user' if i % 2 == 0 else 'assistant') or
                not isinstance(message['content'], str) or not message['content'].strip()):
            raise ValueError('Invalid dialogue message')
    return messages


def validate_case(value):
    case = ResponseCase.model_validate(value).model_dump()
    for key in ('model_sha256', 'source_file_sha256'):
        if len(case[key]) != 64 or any(c not in '0123456789abcdef' for c in case[key]):
            raise ValueError('Response case requires content hashes')
    if not all(case[k] for k in ('case_id', 'model_id', 'user', 'response', 'failure_reason', 'evidence_ids')):
        raise ValueError('Incomplete response case')
    validate_messages([{'role': 'system', 'content': ''}] + case['history'] +
                      [{'role': 'user', 'content': case['user']}], prompt=True)
    return case


def supervised_indices(record):
    messages = validate_messages(record['messages'])
    indices = [i for i, m in enumerate(messages) if m['role'] == 'assistant']
    mode = record.get('supervision', 'all_assistant')
    if mode not in ('all_assistant', 'last_assistant'):
        raise ValueError('Unsupported supervision policy')
    if record.get('failure_case') and mode != 'last_assistant':
        raise ValueError('Failure histories must never be supervised')
    return indices[-1:] if mode == 'last_assistant' else indices


def provenance_hash(record):
    return digest({k: record.get(k) for k in ('messages', 'supervision', 'failure_case', 'experience_claims', 'lyrics')})


def verify_witness(witness, documents):
    """A label or URL alone cannot establish a fact; bind the exact source bytes."""
    version = witness.get('version_id')
    document = documents.get(version)
    if document is None:
        raise ValueError('Missing evidence document version')
    text = document['text'] if isinstance(document, dict) else document
    a, b = witness.get('offset'), witness.get('end')
    if (type(a) is not int or type(b) is not int or not 0 <= a < b <= len(text) or
            text[a:b] != witness.get('quote') or digest(text) != witness.get('text_sha256')):
        raise ValueError('Evidence document span/hash mismatch')
    return True


def validate_lyric_reference(text, reference, bank):
    """Structural/source gate. Adaptations additionally need a separate semantic review."""
    source = bank.get(reference.get('id'))
    sung = reference.get('rendered_text', reference.get('text', ''))
    if not source or not sung.strip() or sung not in text:
        raise ValueError('Missing rendered lyric or source')
    if source['text'] != reference.get('text') or source.get('song_id') != reference.get('song_id'):
        raise ValueError('Lyric attribution changed')
    if sung != source['text']:
        review = reference.get('recognition_review', {})
        if (review.get('recognizable') is not True or review.get('rendered_sha256') != digest(sung) or
                review.get('source_sha256') != digest(source['text']) or not review.get('reason')):
            raise ValueError('Adapted lyric needs a source-bound semantic review')
    return {'exact': sung == source['text'], 'recognizable': True}
