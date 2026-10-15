import copy

from persona_data.preferences import prompt_overlap_audit


def row(key, split='train'):
    return {'pair_id':key,'split':split,'prompt':[
        {'role':'system','content':''},
        {'role':'user','content':'我在虚构的山谷里设计一间只有蓝色门的小书店，请帮忙安排入口。'},
        {'role':'assistant','content':'旧模型认为入口要朝向北侧。'},
        {'role':'user','content':'补充一下，门外其实是一面山壁，请重新考虑入口朝向。'}]}


def test_system_change_cannot_disguise_a_duplicate():
    a,b=row('a'),row('b')
    b['prompt'][0]['content']='a different role system'
    result=prompt_overlap_audit([a,b])
    assert not result['passed']
    assert result['findings'][0]['reason']=='duplicate_dialogue'


def test_same_opening_cannot_cross_splits_with_different_followups():
    a,b=row('a'),row('b','validation')
    b['prompt'][-1]['content']='现在请安排一张能够放在窗边的阅读桌。'
    assert not prompt_overlap_audit([a,b])['passed']


def test_near_duplicate_user_contexts_cannot_cross_splits():
    a,b=row('a'),row('b','validation')
    b['prompt'][1]['content']=b['prompt'][1]['content'].replace('蓝色','绿色')
    b['prompt'][2]['content']='another generated history'
    assert not prompt_overlap_audit([a,b])['passed']


def test_actual_history_variants_can_stay_together_in_train():
    a,b=row('a'),row('b')
    b['prompt'][2]['content']='另一段旧回答把入口安排在西侧。'
    result=prompt_overlap_audit([a,b])
    assert result['passed'] and len(result['related_same_split_variants'])==1


def test_history_variants_cannot_cross_splits():
    a,b=row('a'),row('b','validation')
    b['prompt'][2]['content']='another generated history'
    assert not prompt_overlap_audit([a,b])['passed']


def test_distinct_scenarios_pass():
    a=row('a')
    b=copy.deepcopy(a)
    b.update(pair_id='b',split='validation')
    b['prompt']=[b['prompt'][0],{'role':'user','content':'原创测试歌手公开参加的首次录音是哪次活动？'}]
    assert prompt_overlap_audit([a,b])['passed']
