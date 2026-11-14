"""Versioned local revalidation; never regenerate or overwrite an old review."""
import json
from pathlib import Path

from .models import digest
from .preference_scope import resolve_legacy_claim_scope
from .preferences import accepted_record, export, read_rows, validate_judgment, validate_pair_input
from .quality import atomic_json


def revalidate(directory, input_path, output, allow_incomplete=False):
    old, target, input_path = Path(directory), Path(output), Path(input_path)
    if target.resolve() == old.resolve() or old.resolve() in target.resolve().parents:
        raise ValueError('Revalidation requires a separate versioned output')
    blobs = {name: (old / name).read_bytes() for name in ('state.json', 'build.json', 'sources.json')}
    blobs['input.jsonl'] = input_path.read_bytes()
    state, config, sources = (json.loads(blobs[name]) for name in ('state.json', 'build.json', 'sources.json'))
    if state['build_hash'] != digest(config) or digest(sources) != config['sources_snapshot_sha256']:
        raise ValueError('Original preference fingerprint changed')
    if digest(blobs['input.jsonl']) != config['input_sha256']:
        raise ValueError('Original preference inputs changed')
    rows = read_rows(input_path)
    ids = {r['pair_id'] for r in rows}
    reviewed = set(state['accepted']) | set(state['rejected'])
    if (len(ids) != len(rows) or set(state['accepted']) & set(state['rejected']) or
            not reviewed <= ids or (ids != reviewed and not allow_incomplete)):
        raise ValueError('Original review must be complete and have unique input IDs')
    parent = config['parent_hash']
    binding = {
        'parent_hash': parent, 'sources_snapshot_sha256': digest(sources),
        'input_sha256': digest(blobs['input.jsonl']),
        'revalidation': {
            'kind': 'legacy_explicit_rejected_claim_scope_v1',
            'original_build_hash': state['build_hash'],
            'original_files': {name: digest(data) for name, data in blobs.items()},
            'rules_sha256': digest(Path(__file__).with_name('preference_scope.py').read_bytes()),
            'validator_sha256': digest(Path(__file__).with_name('preferences.py').read_bytes()),
            'migration_sha256': digest(Path(__file__).read_bytes()),
            'remote_requests': 0,
            'pending_ids_not_reviewed': sorted(ids - reviewed),
        },
    }
    if target.exists():
        current = json.loads((target / 'build.json').read_text())
        if current != binding:
            raise ValueError('Existing revalidation inputs/rules changed; use a new version')
        for name, data in blobs.items():
            if (target / 'legacy' / name).read_bytes() != data:
                raise ValueError('Original review snapshot changed')
        return export(target)
    updated = {'build_hash': digest(binding), 'accepted': {}, 'rejected': {}}
    audit = []
    for row in rows:
        pair_id = row['pair_id']
        if pair_id not in reviewed:
            continue
        validate_pair_input(row, parent)
        previous = state['accepted'].get(pair_id)
        if previous is not None:
            if previous.get('input_record_sha256') != digest(row):
                raise ValueError('Accepted record is not bound to the original input')
            raw = previous.get('raw_review', previous['review'])
            prompt_hash = previous.get('review_prompt_sha256')
        else:
            previous = state['rejected'][pair_id]
            if previous['input'] != row:
                raise ValueError('Rejected record is not bound to the original input')
            raw = previous['review']
            # Old rejected records do not store a prompt hash. Preserve that
            # absence and their old build/source/code hashes; do not invent one.
            prompt_hash = None
        moved = resolve_legacy_claim_scope(row, raw)[1] if raw is not None else []
        try:
            if raw is None:
                raise ValueError('Original review missing; local revalidation cannot create it')
            checked = validate_judgment(row, raw, sources)
        except ValueError as exc:
            updated['rejected'][pair_id] = {'reason': str(exc), 'review': raw, 'input': row}
        else:
            record = accepted_record(row, raw, checked, parent, prompt_hash)
            record['review_lineage'] = {
                'kind': 'local_revalidation_not_new_judge_call',
                'original_build_hash': state['build_hash'],
                'original_state_sha256': digest(blobs['state.json']),
                'original_review_sha256': digest(raw),
            }
            updated['accepted'][pair_id] = record
        audit.append({'pair_id': pair_id, 'original_accepted': pair_id in state['accepted'],
            'accepted': pair_id in updated['accepted'], 'raw_review_sha256': digest(raw),
            'moved_rejected_claims': moved,
            'reason': updated['rejected'].get(pair_id, {}).get('reason')})
    target.mkdir(parents=True)
    (target / 'legacy').mkdir()
    for name, data in blobs.items():
        (target / 'legacy' / name).write_bytes(data)
    atomic_json(target / 'build.json', binding)
    atomic_json(target / 'sources.json', sources)
    atomic_json(target / 'state.json', updated)
    atomic_json(target / 'scope-audit.json', audit)
    return export(target)
