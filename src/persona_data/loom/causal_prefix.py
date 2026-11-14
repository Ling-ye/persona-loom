"""Derive causal training views without changing canonical conversations."""
from collections import Counter
from copy import deepcopy
from ..models import digest


def causal_prefixes(records, *, weights=None):
    """Return last-assistant views and an auditable parent/target mapping.

    Keep scene/source groups and split unchanged. Repeating a training target
    requires an explicit weight; validation and test targets cannot be repeated.
    """
    weights = weights or {}
    views, mapping, seen, groups = [], [], set(), {}
    for record in records:
        ident = record['id']
        if ident in seen:
            raise ValueError('Duplicate canonical ID: ' + ident)
        seen.add(ident)
        if record.get('supervision') != 'all_assistant':
            raise ValueError('Expected canonical all_assistant supervision')
        if record.get('input_policy') != 'no_identity_v1' or record.get('student_system_mode') != 'empty':
            raise ValueError('Causal character views require reviewed empty-system input')
        if any(value for value in record.get('student_context', {}).values()):
            raise ValueError('Hidden student context is forbidden')
        split = record['split']
        if split not in {'train', 'validation', 'test'}:
            raise ValueError('Unknown split')
        parent_groups = list(dict.fromkeys([record['group_id'], *record.get('group_ids', [])]))
        for group in parent_groups:
            if group in groups and groups[group] != split:
                raise ValueError('Source/scenario group crosses splits: ' + group)
            groups[group] = split
        weight = weights.get(ident, 1)
        if type(weight) is not int or weight not in {1, 2} or (split != 'train' and weight != 1):
            raise ValueError('Only train weights 1 or 2 are permitted')
        messages = record['messages']
        if not messages or len(messages) % 2:
            raise ValueError('Complete alternating dialogue required')
        for i, message in enumerate(messages):
            if set(message) != {'role', 'content'} or message['role'] != ('user' if i % 2 == 0 else 'assistant'):
                raise ValueError('Only alternating user/assistant messages are allowed')
            if not isinstance(message['content'], str) or not message['content'].strip():
                raise ValueError('Nonempty text required')
        for turn in range(len(messages) // 2):
            for repeat in range(weight):
                view = deepcopy(record)
                view['id'] = f'{ident}:causal-reply-{turn}:copy-{repeat}'
                view['messages'] = deepcopy(messages[:turn * 2 + 2])
                view['supervision'] = 'last_assistant'
                views.append(view)
                mapping.append({'view_id': view['id'], 'canonical_id': ident,
                    'canonical_sha256': digest(record), 'assistant_index': turn,
                    'target_sha256': digest(messages[turn * 2 + 1]['content']),
                    'split': split, 'group_ids': parent_groups,
                    'evidence_ids': list(record.get('evidence_ids', [])), 'weight': weight})
    if set(weights) - seen:
        raise ValueError('Weight refers to an unknown canonical ID')
    return views, {'format': 'causal_prefix_v1', 'canonical_counts': dict(Counter(r['split'] for r in records)),
        'prefix_counts': dict(Counter(r['split'] for r in views)), 'mapping': mapping,
        'all_canonical_assistants_covered': True, 'history_assistants_masked': True}
