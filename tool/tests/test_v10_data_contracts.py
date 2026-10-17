import copy

import pytest

from persona_data.models import digest
from persona_data.preferences import difficulty_diagnostic, validate_judgment, validate_pair_input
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


def test_preference_difficulty_requires_reviewed_markers_on_both_sides():
    row=pair()
    row['category']='facts'
    row['candidates'][0]['response']='ヰヰ画过封面。♪ 原创测试歌词'
    row['candidates'][1]['response']='ヰヰ开过飞船。♪ 原创测试歌词'
    source={'persona_policy':{'enabled':True,'self_reference_mode':'required','self_reference':'ヰヰ'},
            'cards':{'e':{'kind':'experience','source_binding_verified':True}},
            'lines':{'line':{'text':'原创测试歌词'}}}
    result={'chosen_index':0,'reason':'公开记录支持绘画而非飞船经历','rejected_error':'虚构飞船经历',
        'error_category':'facts','rejected_quote':'开过飞船','task_score':4,
        'supported_claims':[{'text':'ヰヰ画过封面','evidence_ids':['e']}],'unsupported_claims':[],
        'nickname_self_reference':True,'self_reference_text':'ヰヰ画过封面',
        'recognizable_lyrics':True,'lyric_source_ids':['line'],'lyric_rendered_text':'原创测试歌词','lyric_reason':'原句'}
    checked=validate_judgment(row,result,source)
    assert not difficulty_diagnostic(checked)['preferred_hard_pair']  # Symbols alone are insufficient.
    result.update(rejected_nickname_self_reference=True,rejected_self_reference_text='ヰヰ开过飞船',
        rejected_recognizable_lyrics=True,rejected_lyric_source_ids=['line'],
        rejected_lyric_rendered_text='原创测试歌词',rejected_lyric_reason='正文事实错，但唱词仍为原句')
    assert difficulty_diagnostic(validate_judgment(row,result,source))['preferred_hard_pair']
    result['rejected_lyric_source_ids']=['nonexistent']
    with pytest.raises(ValueError,match='Rejected lyric'):
        validate_judgment(row,result,source)
    result['rejected_lyric_source_ids']=['line']
    result['rejected_self_reference_text']='没有出现在原回答里的ヰヰ'
    with pytest.raises(ValueError,match='Rejected body'):
        validate_judgment(row,result,source)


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


def test_preference_assessment_accepts_nonfocused_original_lines(tmp_path, monkeypatch):
    import json
    import persona_data.preferences as mod
    path=tmp_path/'catalog.json'
    path.write_text(json.dumps({'songs':[{'song_id':'s1','full_text':'原创重点训练句\n原创其他可选句'}]}))
    monkeypatch.setattr(mod,'load_sources',lambda recipe:{'lines':{'focus':{'id':'focus','text':'原创重点训练句'}},
        'cards':{},'response_cases':{'old':'not evidence'},
        'input_hashes':{'lyric_catalog':{'sha256':digest(path.read_bytes())}}})
    sources=mod.preference_sources({'sources':{'lyric_catalog':str(path)}})
    assert any(x['text']=='原创其他可选句' for x in sources['lines'].values())
    assert 'response_cases' not in sources


def test_distinct_failure_histories_are_grouped_in_train_never_across_splits():
    from persona_data.dataset_release import overlap_audit
    a={'sample_id':'a','split':'train','origin':'failure_repair','messages':messages(),
       'failure_case':{'history':messages()[1:3],'source_file_sha256':'a'*64}}
    b=copy.deepcopy(a)
    b['sample_id']='b'
    b['failure_case']['history'][1]['content']='a different recorded error'
    report=overlap_audit([a,b])
    assert report['passed'] and len(report['related_failure_variants'])==1
    b['split']='validation'
    assert not overlap_audit([a,b])['passed']
    b['split']='train'
    b['failure_case']=a['failure_case']
    assert not overlap_audit([a,b])['passed']


def test_preference_build_exports_both_frameworks_and_rejects_tampered_evidence(tmp_path, monkeypatch):
    import json
    import persona_data.preferences as mod
    source={'cards':{'e':{'kind':'experience','source_binding_verified':True,
                         'source_witnesses':[{'evidence_id':'original-fragment'}]}},
            'lines':{'l':{'id':'l','text':'answer','song_id':'original-fixture'}},'input_hashes':{}}
    monkeypatch.setattr(mod,'load_recipe',lambda p:{'generation':{'parallel_batches':2}})
    monkeypatch.setattr(mod,'preference_sources',lambda recipe:source)
    result={'chosen_index':0,'reason':'grounded','rejected_error':'invented memory','task_score':4,
        'error_category':'facts','rejected_quote':'invented',
        'supported_claims':[{'text':'grounded','evidence_ids':['original-fragment']}],'unsupported_claims':[],
        'nickname_self_reference':True,'recognizable_lyrics':True,'lyric_source_ids':['l'],
        'lyric_rendered_text':'answer','lyric_reason':'fixture source'}
    class Teacher:
        def generate(self,prompt,schema):
            return schema.model_validate(result)
    monkeypatch.setattr(mod,'CodexCLI',lambda config,root:Teacher())
    p=pair()
    p['category']='facts'
    p['source_sample_id']='source-sft-sample'
    p['source_record_sha256']='d'*64
    p['prompt_origin']='frozen_SFT_context_not_claimed_as_A_generated_history'
    data=tmp_path/'input.jsonl'
    data.write_text(json.dumps(p)+'\n')
    out=tmp_path/'build'
    report=mod.build(data,tmp_path/'recipe',out,'a'*64)
    assert report['counts']=={'train':1} and not report['training_ready']
    factory=json.loads((out/'factory_train.jsonl').read_text())
    assert factory['messages']==p['prompt']
    assert factory['chosen']=={'role':'assistant','content':'grounded answer'}
    assert json.loads((out/'dataset_info.json').read_text())['persona_preference_train']['ranking']
    assert mod.build(data,tmp_path/'recipe',out,'a'*64)['counts']=={'train':1}
    state=json.loads((out/'state.json').read_text())
    assert state['accepted']['p']['input_record_sha256']==digest(p)
    assert state['accepted']['p']['prompt_provenance']['source_sample_id']=='source-sft-sample'
    assert state['accepted']['p']['raw_review']['supported_claims'][0]['evidence_ids']==['original-fragment']
    assert state['accepted']['p']['review']['supported_claims'][0]['evidence_ids']==['e']
    assert report['prompt_overlap']['passed']
    assert state['accepted']['p']['length_diagnostic']['difference']==0
    assert report['length_diagnostics']['same_length']==1
    state['accepted']['p']['review']['error_category']='history'
    (out/'state.json').write_text(json.dumps(state))
    with pytest.raises(ValueError,match='allocated objective'):
        mod.validate(out)
    state['accepted']['p']['review']['error_category']='facts'
    (out/'state.json').write_text(json.dumps(state))
    changed=json.loads((out/'sources.json').read_text())
    changed['lines']['l']['text']='a changed source'
    (out/'sources.json').write_text(json.dumps(changed))
    with pytest.raises(ValueError,match='snapshot changed'):
        mod.validate(out)


def test_length_advantage_alone_cannot_create_a_preference_pair():
    row=pair()
    row['candidates'][1]['response']='x'
    with pytest.raises(ValueError,match='Length-confounded'):
        validate_pair_input(row,'a'*64)


def test_teacher_repair_remains_unlabelled_until_independent_audit(tmp_path, monkeypatch):
    import json
    import persona_data.preference_repair as mod
    monkeypatch.setattr(mod,'load_recipe',lambda p:{'teacher':{'model':'test-teacher'}})
    monkeypatch.setattr(mod,'preference_sources',lambda recipe:{'cards':{'e':{}},'bank':{'lines':[]}})
    class Teacher:
        def generate(self,prompt,schema):
            return schema(response='fixed grounded answer',repair_reason='proposal needing verification')
    monkeypatch.setattr(mod,'CodexCLI',lambda config,root:Teacher())
    raw=pair()
    p=tmp_path/'input.jsonl'
    p.write_text(json.dumps(raw)+'\n')
    out=tmp_path/'repairs'
    report=mod.propose(p,tmp_path/'recipe',out,'a'*64)
    result=json.loads((out/'proposals.jsonl').read_text())
    assert result['proposal_only'] and 'chosen' not in result
    repair=next(c for c in result['candidates'] if c.get('origin')=='teacher_repair')
    original=next(c for c in result['candidates'] if c.get('origin')!='teacher_repair')
    assert repair['parent_response_sha256']==digest(original['response'])
    assert result['candidate_order_policy'].startswith('sha256')
    assert not report['training_ready'] and report['requires_independent_preferences_build']
