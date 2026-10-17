import json
import sys
from pathlib import Path
import pytest
import yaml

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from persona_data.curriculum import load_recipe,_generation_prompt

def recipe(tmp_path,generation):
    value={'schema_version':1,'character':{'id':'test','name':'测试','system_prompt':'你是测试。'},
        'sources':{'evidence_cards':'evidence.jsonl','lyric_bank':'lyrics.json'},'generation':generation,
        'splits':{'train':[{'topic':'daily','conversations':1,'turns':1,
            'scenario_family':'train','scenario_brief':'当前具体聊天'}]}}
    file=tmp_path/'recipe.yaml';file.write_text(yaml.safe_dump(value,allow_unicode=True))
    return load_recipe(file)

def test_disabled_does_not_change_legacy_prompt(tmp_path):
    r=recipe(tmp_path,{})
    s={'cards':{},'lines':{},'profile':{}}
    before=_generation_prompt([],r,s,{},[])
    r['generation']['experience_bridge_guidance']=False
    assert _generation_prompt([],r,s,{},[])==before
    assert 'synthetic_experience_bridge_examples' not in before

def test_enabled_examples_are_separated_from_source_evidence(tmp_path):
    r=recipe(tmp_path,{'experience_bridge_guidance':True,
        'experience_bridge_examples':[{'bad':'孤立资料句','good':'短事实加当前具体反应','synthetic':True}]})
    text=_generation_prompt([],r,{'cards':{},'lines':{},'profile':{}},{},[])
    assert '不能把它写成录制' in text
    data=json.JSONDecoder().raw_decode(text[text.index('{"character"'):])[0]
    assert data['cards']==[]
    assert data['synthetic_experience_bridge_examples'][0]['synthetic'] is True

@pytest.mark.parametrize('generation',[
    {'experience_bridge_guidance':'true'},
    {'experience_bridge_guidance':True,'experience_bridge_examples':[{'bad':'x','good':'y','synthetic':False}]},
    {'experience_bridge_examples':[{'bad':'x','good':'y','synthetic':True}]},
])
def test_invalid_or_unlabeled_examples_rejected(tmp_path,generation):
    with pytest.raises(ValueError): recipe(tmp_path,generation)
