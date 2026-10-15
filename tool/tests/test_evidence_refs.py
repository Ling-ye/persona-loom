import pytest

from persona_data.evidence_refs import bind_literal_fragments, resolve_evidence_ids


def test_reference_resolves_only_existing_visible_witnesses():
    cards={'experience-a':{'source_witnesses':[{'evidence_id':'original-fragment'}]},
           'experience-b':{'source_witnesses':[{'evidence_id':'original-fragment'}]}}
    ids,bindings=resolve_evidence_ids(['original-fragment'],cards)
    assert ids==['experience-a','experience-b']
    assert bindings[0]['kind']=='source_witness'
    assert resolve_evidence_ids(['original-fragment'],cards,allowed={'experience-b'})[0]==['experience-b']
    with pytest.raises(ValueError,match='unavailable'):
        resolve_evidence_ids(['made-up-id'],cards)
    with pytest.raises(ValueError,match='unavailable'):
        resolve_evidence_ids(['experience-a'],cards,allowed={'experience-b'})


def test_literal_lyric_fragments_can_be_separated_by_prose_or_music_markers():
    answer='我记得“原创测试第一行”。这里回应用户的话。\n♪ 原创测试第二行'
    spans=bind_literal_fragments(answer,'原创测试第一行\n原创测试第二行')
    assert [answer[s['start']:s['end']] for s in spans]==['原创测试第一行','原创测试第二行']
    assert bind_literal_fragments(answer,'原创测试第二行')[0]['text']=='原创测试第二行'


def test_fragment_binding_never_repairs_changed_words_or_order():
    for quote in ('不存在的测试歌词','原创测试第二行\n原创测试第一行','原创测试第一行\n篡改了词语'):
        with pytest.raises(ValueError):
            bind_literal_fragments('原创测试第一行。♪ 原创测试第二行',quote)
