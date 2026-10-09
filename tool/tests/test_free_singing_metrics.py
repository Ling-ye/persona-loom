import pytest

from persona_data.free_singing_metrics import LyricCatalog, score_responses


def catalog():
    return {'songs': [{'work_id': 'a', 'title': '原创甲', 'version_id': 'va',
                       'full_text': '窗边亮起一盏灯。\n一起慢慢走'},
                      {'work_id': 'b', 'title': '原创乙', 'version_id': 'vb',
                       'full_text': '把颜色留在纸上\n一起慢慢走'}]}


def test_any_full_line_not_a_reference_or_training_whitelist():
    index = LyricCatalog(catalog())
    assert index.assess('先回答问题。\n♪ 把颜色留在纸上')['strict_valid']
    assert index.assess('先回答问题。\n♫ 窗边亮起一盏灯。')['strict_valid']


@pytest.mark.parametrize('text', ['♪ 亮起一盏灯', '♪ 窗边亮起一盏花。',
                                 '♪ 把颜色留在纸上一起慢慢走', '一起慢慢走'])
def test_fragments_edits_splices_and_unmarked_lines_fail(text):
    assert not LyricCatalog(catalog()).assess(text)['normalized_valid']


def test_normalization_does_not_change_lexical_content():
    value = LyricCatalog(catalog()).assess('好的。\n♪ 窗 边亮起一盏灯！')
    assert value['normalized_valid'] and not value['strict_valid']
    assert not LyricCatalog(catalog()).assess('♪ 窗边亮起两盏灯。')['normalized_valid']


def test_multiple_sung_lines_cannot_hide_an_invalid_first_line():
    value = LyricCatalog(catalog()).assess('♪ 编造第一句\n♪ 把颜色留在纸上')
    assert value['singing_present'] and not value['normalized_valid']
    assert value['marked_line_count'] == 2


def test_common_line_is_ambiguous_not_two_confirmed_songs():
    value = LyricCatalog(catalog()).assess('♪ 一起慢慢走')
    assert value['strict_valid'] and value['attributable_song'] is None
    assert value['ambiguous_song_ids'] == ['a', 'b']


def test_collector_versioned_library_uses_stable_document_identity():
    library = {'songs': [{'document_id': 'stable-song', 'version_id': 'v1'}],
               'lines': [{'version_id': 'v1', 'line_number': 3, 'text': '给风留一道门'}]}
    assert LyricCatalog(library).assess('♪ 给风留一道门')['attributable_song'] == 'stable-song'


def test_metadata_only_and_unattributable_library_refused():
    with pytest.raises(ValueError, match='full_text'):
        LyricCatalog({'songs': [{'work_id': 'x', 'title': '只有元数据'}]})
    with pytest.raises(ValueError, match='identity'):
        LyricCatalog({'lines': [{'text': '不知道歌曲是谁'}]})


def test_primary_denominator_contains_every_answer_not_only_singing():
    cases = [{'id': 'x', 'system': '', 'users': ['甲', '乙']}]
    first = {'id': 'x-t1', 'case_id': 'x', 'turn': 1, 'response': '♪ 把颜色留在纸上',
             'system': '', 'history': [{'role': 'user', 'content': '甲'}], 'finish_reason': 'stop'}
    second = {'id': 'x-t2', 'case_id': 'x', 'turn': 2, 'response': '只有正文', 'system': '',
              'history': first['history'] + [{'role': 'assistant', 'content': first['response']},
                                           {'role': 'user', 'content': '乙'}]}
    result = score_responses([first, second], catalog(), cases)
    summary = result['summary']['all']
    assert summary['count'] == 2 and summary['normalized_valid_rate'] == .5
    assert summary['most_used_line_share'] == 1 and summary['most_used_line_all_responses_share'] == .5
    assert summary['finish_reason_known_count'] == 1
    second['history'][1]['content'] = '参考标准答案'
    with pytest.raises(ValueError, match='history'):
        score_responses([first, second], catalog(), cases)
