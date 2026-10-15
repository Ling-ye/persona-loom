import json

import yaml

from test_curriculum import recipe_path  # noqa: F401
from persona_data.curriculum import (CurriculumCandidate, CurriculumTurn, assemble,
                                    load_recipe, load_sources, make_plan, validate_candidate)
from persona_data.models import digest
from persona_data.supervision import supervised_indices


def test_six_turns_and_frozen_failure_context(recipe_path):
    r = yaml.safe_load(recipe_path.read_text())
    root = recipe_path.parent
    bank = json.loads((root/'bank.json').read_text())
    bank['lines'] += [{'id':f'l{i}', 'text':f'原创测试歌第{i}句', 'title':f'歌曲{i}'} for i in (4,5)]
    (root/'bank.json').write_text(json.dumps(bank))
    r['splits']['train'][0]['turns'] = 6
    history = [{'role':'user','content':'我选蓝色。'}, {'role':'assistant','content':'你选红色。'}]
    case = {'case_id':'case', 'model_id':'policy', 'model_sha256':'a'*64,
            'source_file_sha256':'b'*64, 'generation':{'seed':42}, 'history':history,
            'user':'纠正你刚才的记录。', 'response':'仍是红色。', 'failure_reason':'history contradiction',
            'evidence_ids':['fact1']}
    (root/'cases.jsonl').write_text(json.dumps(case)+'\n')
    r['sources']['response_cases'] = 'cases.jsonl'
    r['splits']['train'].append({'topic':'repair', 'conversations':1, 'turns':1,
        'scenario_family':'repair-family', 'scenario_brief':'修正冻结错误', 'response_case_ids':['case']})
    recipe_path.write_text(yaml.safe_dump(r))
    recipe = load_recipe(recipe_path)
    sources = load_sources(recipe)
    plan = make_plan(recipe, sources)
    assert plan['slots'][0]['turns'] == 6
    slot = next(s for s in plan['slots'] if s.get('frozen_case'))
    turn = CurriculumTurn(user=case['user'], body='我刚才记错了，你选的是蓝色。',
        lyric_id=slot['lyric_ids'][0], evidence_ids=[], style_ids=[])
    c = CurriculumCandidate(slot_id=slot['slot_id'], scenario_summary='修正颜色记录', turns=[turn])
    assert not validate_candidate(c,slot,recipe,sources)
    row = assemble(c,slot,recipe,sources,{}, {})
    assert row['messages'][1:3] == history
    assert supervised_indices(row) == [4]
    assert row['lyrics'][0]['message_index'] == 4
    assert digest(row['failure_case']) == digest(case)
    c.turns[0].user = '偷偷替换测试问题'
    assert 'frozen_case_user_changed' in validate_candidate(c,slot,recipe,sources)
