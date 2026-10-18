import copy
import json

import pytest

from persona_data.models import digest
from persona_data.preference_revalidate import revalidate
from persona_data.preference_scope import resolve_legacy_claim_scope
from persona_data.preferences import validate, validate_judgment


def fixture():
    prompt = [{'role': 'system', 'content': ''}, {'role': 'user', 'content': '介绍一次公开绘画经历。'}]
    row = {'pair_id': 'p', 'split': 'train', 'category': 'facts', 'prompt': prompt,
        'evidence_ids': ['card'], 'candidates': [
            {'response': text, 'prompt_sha256': digest(prompt), 'model_sha256': 'a'*64,
             'generation': {'seed': 42}}
            for text in ('ヰヰ画过封面。♪ 原创测试歌句', 'ヰヰ开过飞船。♪ 原创测试歌句')]}
    raw = {'chosen_index': 0, 'reason': '原文支持绘画经历', 'rejected_error': '虚构飞船经历',
        'error_category': 'facts', 'rejected_quote': '开过飞船', 'task_score': 4,
        'supported_claims': [{'text': 'ヰヰ画过封面', 'evidence_ids': ['card']}],
        'unsupported_claims': ['回答1声称开过飞船，当前原文没有支持。'],
        'nickname_self_reference': True, 'self_reference_text': 'ヰヰ画过封面',
        'recognizable_lyrics': True, 'lyric_source_ids': ['line'],
        'lyric_rendered_text': '原创测试歌句', 'lyric_reason': '原创测试材料中的原句'}
    sources = {'cards': {'card': {'kind': 'experience', 'source_binding_verified': True}},
        'lines': {'line': {'text': '原创测试歌句'}},
        'persona_policy': {'enabled': True, 'self_reference': 'ヰヰ'}}
    return row, raw, sources


def test_only_explicit_rejected_side_moves_without_mutating_original():
    row, raw, sources = fixture()
    original = copy.deepcopy(raw)
    checked = validate_judgment(row, raw, sources)
    assert checked['unsupported_claims'] == []
    assert checked['rejected_unsupported_claims'] == original['unsupported_claims']
    assert raw == original
    assert validate_judgment(row, checked, sources) == checked


@pytest.mark.parametrize('claim', [
    '回答0有未核实经历', '飞船经历没有支持', '回答1错，回答0也有错误',
    '回答1和另一方都有未经支持的主张', '回答10存在错误', '回答1错，chosen也错',
])
def test_ambiguous_or_chosen_claims_still_reject(claim):
    row, raw, sources = fixture()
    raw['unsupported_claims'] = [claim]
    with pytest.raises(ValueError, match='No evidence-supported preference'):
        validate_judgment(row, raw, sources)


@pytest.mark.parametrize('quote', ['', '不存在的引用', '原创测试歌句'])
def test_scope_requires_error_quote_unique_to_rejected(quote):
    row, raw, sources = fixture()
    raw['rejected_quote'] = quote
    with pytest.raises(ValueError, match='No evidence-supported preference'):
        validate_judgment(row, raw, sources)


def test_new_schema_never_reinterprets_chosen_claim_field():
    row, raw, sources = fixture()
    raw['rejected_unsupported_claims'] = []
    with pytest.raises(ValueError, match='No evidence-supported preference'):
        validate_judgment(row, raw, sources)


def test_scope_does_not_relax_evidence_or_response_binding():
    row, raw, sources = fixture()
    raw['supported_claims'][0]['text'] = 'ヰヰ画过别的作品'
    with pytest.raises(ValueError, match='binding mismatch'):
        validate_judgment(row, raw, sources)
    raw['supported_claims'][0]['text'] = 'ヰヰ画过封面'
    sources['cards']['card']['source_binding_verified'] = False
    with pytest.raises(ValueError, match='verified source'):
        validate_judgment(row, raw, sources)


def test_reversed_candidates_resolve_to_same_identity():
    row, raw, sources = fixture()
    row['candidates'].reverse()
    raw['chosen_index'] = 1
    raw['unsupported_claims'] = ['回答0声称开过飞船，当前原文没有支持。']
    checked = validate_judgment(row, raw, sources)
    assert checked['chosen_index'] == 1 and not checked['unsupported_claims']


def old_build(tmp_path):
    row, raw, sources = fixture()
    input_path = tmp_path / 'input.jsonl'
    input_path.write_text(json.dumps(row) + '\n')
    config = {'parent_hash': 'a'*64, 'sources_snapshot_sha256': digest(sources),
        'input_sha256': digest(input_path.read_bytes()), 'code_sha256': 'b'*64}
    state = {'build_hash': digest(config), 'accepted': {}, 'rejected': {'p': {
        'reason': 'No evidence-supported preference', 'review': raw, 'input': row}}}
    old = tmp_path / 'old'
    old.mkdir()
    for name, value in [('build', config), ('state', state), ('sources', sources)]:
        (old / (name+'.json')).write_text(json.dumps(value))
    return old, input_path, row, raw


def test_versioned_migration_preserves_raw_and_never_calls_teacher(tmp_path, monkeypatch):
    import persona_data.generator as generator
    def forbidden(*args, **kwargs):
        raise AssertionError('No remote review is authorized by local migration')
    monkeypatch.setattr(generator.CodexCLI, 'generate', forbidden)
    old, input_path, row, raw = old_build(tmp_path)
    before = {p.name: p.read_bytes() for p in old.iterdir()}
    target = tmp_path / 'scope-v2'
    report = revalidate(old, input_path, target)
    assert report['counts'] == {'train': 1}
    result = json.loads((target / 'state.json').read_text())['accepted']['p']
    assert result['raw_review'] == raw
    assert result['review']['rejected_unsupported_claims'] == raw['unsupported_claims']
    assert result['review_prompt_sha256'] is None  # Never misattribute a new prompt.
    assert result['review_lineage']['original_review_sha256'] == digest(raw)
    assert {p.name: p.read_bytes() for p in old.iterdir()} == before
    assert {k: (target/'legacy'/k).read_bytes() for k in before} == before
    assert revalidate(old, input_path, target)['counts'] == {'train': 1}
    assert validate(target)['valid']
    config = json.loads((target / 'build.json').read_text())
    assert config['revalidation']['remote_requests'] == 0
    # A changed answer or a missing original review must not be locally invented.
    row['candidates'][0]['response'] += ' changed'
    input_path.write_text(json.dumps(row)+'\n')
    with pytest.raises(ValueError, match='inputs changed'):
        revalidate(old, input_path, tmp_path/'tampered')


def test_incomplete_review_cannot_be_migrated(tmp_path):
    old, input_path, _, _ = old_build(tmp_path)
    state = json.loads((old/'state.json').read_text())
    state['rejected'] = {}
    (old/'state.json').write_text(json.dumps(state))
    with pytest.raises(ValueError, match='must be complete'):
        revalidate(old, input_path, tmp_path/'incomplete')
    target=tmp_path/'explicit-partial'
    report=revalidate(old,input_path,target,allow_incomplete=True)
    assert report['counts']=={}
    binding=json.loads((target/'build.json').read_text())['revalidation']
    assert binding['pending_ids_not_reviewed']==['p']
    assert not json.loads((target/'state.json').read_text())['accepted']
