import copy

import pytest

from persona_data.models import digest
from persona_data.preferences import validate_judgment, validate_pair_input
from persona_data.supervision import supervised_indices, validate_case, validate_lyric_reference, verify_witness


def messages():
    return [{'role': 'system', 'content': ''}, {'role': 'user', 'content': 'a'},
            {'role': 'assistant', 'content': 'old error'}, {'role': 'user', 'content': 'b'},
            {'role': 'assistant', 'content': 'correct'}]


def test_failure_history_cannot_be_supervised():
    row = {'messages': messages(), 'failure_case': {'case_id': 'x'}}
    with pytest.raises(ValueError, match='never be supervised'):
        supervised_indices(row)
    row['supervision'] = 'last_assistant'
    assert supervised_indices(row) == [4]
    del row['failure_case']
    row['supervision'] = 'all_assistant'
    assert supervised_indices(row) == [2, 4]


def test_source_offset_and_document_version_are_checked():
    witness = {'version_id': 'v1', 'offset': 1, 'end': 4, 'quote': 'bcd', 'text_sha256': digest('abcde')}
    assert verify_witness(witness, {'v1': {'text': 'abcde'}})
    with pytest.raises(ValueError):
        verify_witness(witness, {'v1': {'text': 'abXde'}})
    with pytest.raises(ValueError):
        verify_witness(witness, {'v2': {'text': 'abcde'}})


def test_adapted_lyrics_need_bound_review_and_can_be_anywhere():
    bank = {'line1': {'text': '原创测试歌词', 'song_id': 's1'}}
    ref = {'id': 'line1', 'text': '原创测试歌词', 'song_id': 's1', 'rendered_text': '改写测试歌词'}
    text = '♪ 改写测试歌词\n正文回答'
    with pytest.raises(ValueError):
        validate_lyric_reference(text, ref, bank)
    ref['recognition_review'] = {'recognizable': True, 'rendered_sha256': digest('改写测试歌词'),
                                'source_sha256': digest('原创测试歌词'), 'reason': 'original fixture adaptation'}
    assert validate_lyric_reference(text, ref, bank) == {'exact': False, 'recognizable': True}
    with pytest.raises(ValueError):
        validate_lyric_reference('只有歌名', ref, bank)


def pair():
    prompt = messages()[:-1]
    return {'pair_id': 'p', 'split': 'train', 'prompt': prompt, 'evidence_ids': ['e'],
            'candidates': [{'response': x, 'prompt_sha256': digest(prompt), 'model_sha256': 'a'*64,
                            'generation': {'seed': 42}} for x in ['grounded answer', 'invented answer']]}


def test_preferences_reject_wrong_parent_history_and_test_inputs():
    row = pair()
    assert validate_pair_input(row, 'a'*64) == digest(row['prompt'])
    for field, value in [('model_sha256', 'b'*64), ('prompt_sha256', 'b'*64)]:
        bad = copy.deepcopy(row)
        bad['candidates'][1][field] = value
        with pytest.raises(ValueError):
            validate_pair_input(bad, 'a'*64)
    row['split'] = 'test'
    with pytest.raises(ValueError):
        validate_pair_input(row, 'a'*64)


def test_subjective_preference_cannot_override_unsupported_facts():
    row = pair()
    result = {'chosen_index': 0, 'reason': 'more characterful', 'rejected_error': 'bad answer',
              'task_score': 4, 'supported_claims': [{'text': 'grounded', 'evidence_ids': ['e']}],
              'unsupported_claims': ['invented claim'], 'nickname_self_reference': True,
              'recognizable_lyrics': True, 'lyric_source_ids': ['l'], 'lyric_rendered_text': 'answer',
              'lyric_reason': 'matches'}
    with pytest.raises(ValueError, match='No evidence-supported'):
        validate_judgment(row, result, {'cards': {}, 'lines': {}})


def test_response_case_retains_hashed_actual_model_provenance():
    case = {'case_id': 'c', 'model_id': 'v9', 'model_sha256': 'a'*64, 'generation': {'seed': 42},
            'history': messages()[1:3], 'user': 'b', 'response': 'bad', 'failure_reason': 'error',
            'evidence_ids': ['e'], 'source_file_sha256': 'b'*64}
    assert validate_case(case) == case
    case['model_sha256'] = 'v9'
    with pytest.raises(ValueError):
        validate_case(case)


def test_repair_is_explicit_off_policy_and_bound_to_actual_response():
    row = pair()
    c = row['candidates'][0]
    c.update(origin='teacher_repair', model_id='teacher', model_sha256=None,
             teacher_request_sha256='c'*64, repair_parent_model_sha256='a'*64,
             parent_response_sha256=digest(row['candidates'][1]['response']))
    validate_pair_input(row, 'a'*64)
    c['parent_response_sha256'] = 'bad'
    with pytest.raises(ValueError):
        validate_pair_input(row, 'a'*64)


def test_duplicate_contexts_cannot_cross_splits():
    from persona_data.dataset_release import overlap_audit
    a = {'sample_id':'a', 'split':'train', 'messages':messages()}
    b = dict(a, sample_id='b', split='validation')
    report = overlap_audit([a,b])
    assert not report['passed'] and report['findings'][0]['cross_split']
