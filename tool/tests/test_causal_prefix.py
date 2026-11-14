from copy import deepcopy
import pytest
from persona_data.loom.causal_prefix import causal_prefixes


def row(ident='a', split='train'):
    return {'id': ident, 'split': split, 'group_id': ident, 'group_ids': [ident],
        'supervision': 'all_assistant', 'input_policy': 'no_identity_v1',
        'student_system_mode': 'empty', 'student_context': {}, 'evidence_ids': ['source1'],
        'messages': [{'role': 'user', 'content': '先问'}, {'role': 'assistant', 'content': '先答'},
                     {'role': 'user', 'content': '后来才问'}, {'role': 'assistant', 'content': '后来才答'}]}


def test_no_future_or_canonical_mutation_and_exact_coverage():
    source = row(); before = deepcopy(source)
    views, proof = causal_prefixes([source])
    assert source == before
    assert len(views) == 2
    assert views[0]['messages'] == source['messages'][:2]
    assert views[1]['messages'] == source['messages']
    assert all(v['supervision'] == 'last_assistant' and v['group_ids'] == ['a'] for v in views)
    assert [m['assistant_index'] for m in proof['mapping']] == [0, 1]
    assert all(m['evidence_ids'] == ['source1'] for m in proof['mapping'])


def test_weight_is_explicit_and_validation_not_repeated():
    views, _ = causal_prefixes([row()], weights={'a': 2})
    assert len(views) == 4 and len({v['id'] for v in views}) == 4
    with pytest.raises(ValueError):causal_prefixes([row(split='validation')], weights={'a': 2})
    with pytest.raises(ValueError):causal_prefixes([row()], weights={'a': 3})
    with pytest.raises(ValueError):causal_prefixes([row()], weights={'unknown': 1})


def test_cross_split_source_group_and_hidden_context_rejected():
    other = row('b', 'validation');other['group_ids'] = ['a']
    with pytest.raises(ValueError):causal_prefixes([row(), other])
    for mutation in ['system', 'context', 'partial', 'last_only']:
        source = row()
        if mutation == 'system':source['messages'][0]['role'] = 'system'
        if mutation == 'context':source['student_context'] = {'scene': '隐藏角色提示'}
        if mutation == 'partial':source['messages'].pop()
        if mutation == 'last_only':source['supervision'] = 'last_assistant'
        with pytest.raises(ValueError):causal_prefixes([source])
