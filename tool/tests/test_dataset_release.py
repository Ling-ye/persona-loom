import copy
import json

import pytest

from persona_data.dataset_release import finalize, overlap_audit, same_specific_opening
from persona_data.models import digest


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')


def fixture(root):
    witness={'version_id':'v1','offset':0,'end':4,'quote':'画过封面','text_sha256':digest('画过封面')}
    message='ヰヰ画过封面。♪原创测试句'
    original={'sample_id':'old','messages':[{'role':'system','content':'original'},
        {'role':'user','content':'说说之前画画的公开经历'}, {'role':'assistant','content':message}],
        'reply_reviews':[{'accepted':True,'self_reference_accepted':True,'experience_supported':True,
            'original_lyric':True,'assistant_content_sha256':digest(message),'witnesses':[
            {'version_id':'v1','start':0,'end':4,'quote':'画过封面','version_sha256':digest('画过封面')}]}]}
    generated={'sample_id':'new','topic':'facts','split':'train','supervision':'all_assistant',
        'messages':[{'role':'system','content':''},{'role':'user','content':'封面设计是否是你的公开作品'},
                    {'role':'assistant','content':message}],
        'review':{'accepted':True,'role_review':{'accepted':True}},
        'experience_claims':[{'message_index':2,'claim_text':'ヰヰ画过封面','source_witnesses':[witness]}],
        'lyrics':[{'message_index':2,'id':'line','song_id':'song','text':'原创测试句'}]}
    write(root/'inputs/replay.json',[original])
    write(root/'inputs/source-snapshot.json',{'versions':{'v1':{'document':{'text':'画过封面'}}}})
    write(root/'generated/review.json',[generated])
    write(root/'generated/recipe.json',{'character':{'system_prompt':'short'}})
    write(root/'generated/input_snapshot.json',{'lines':{'line':{'text':'原创测试句','song_id':'song'}}})
    write(root/'generated/manifest.json',{'status':'complete','build_hash':'a'*64,
        'files':{p.name:digest(p.read_bytes()) for p in (root/'generated').iterdir()}})
    write(root/'input-receipt.json',{'parent':{'adapter_sha256':'b'*64},
        'source_files':{p.name:digest(p.read_bytes()) for p in (root/'inputs').iterdir()}})
    return original


def test_release_binds_frozen_inputs_and_preserves_replay(tmp_path):
    old=fixture(tmp_path)
    result=finalize(tmp_path,tmp_path/'release',train_target=2,validation_target=0,empty_target=1)
    records=[json.loads(s) for s in (tmp_path/'release/records.jsonl').read_text().splitlines()]
    replay=next(r for r in records if r['origin']=='unchanged_replay')
    assert replay['messages'][1:]==old['messages'][1:]
    assert result['system_counts']=={'empty':1,'short':1}
    assert not result['training_ready'] and result['requires_prepare_factory']
    changed=copy.deepcopy(old)
    changed['messages'][-1]['content']='changed after review'
    write(tmp_path/'inputs/replay.json',[changed])
    with pytest.raises(ValueError,match='Frozen release input changed'):
        finalize(tmp_path,tmp_path/'other',train_target=2,validation_target=0,empty_target=1)


def test_legacy_receipt_still_requires_every_replay_reply_review(tmp_path):
    old=fixture(tmp_path)
    write(tmp_path/'input-receipt.json',{'parent':{'adapter_sha256':'b'*64}})
    old['reply_reviews']=[]
    write(tmp_path/'inputs/replay.json',[old])
    with pytest.raises(ValueError,match='one audit per supervised reply'):
        finalize(tmp_path,tmp_path/'release',train_target=2,validation_target=0,empty_target=1)


def test_changed_followups_do_not_hide_a_shared_scene_across_splits():
    def conversation(followup):
        return [{'role':'system','content':''},
            {'role':'user','content':'我和朋友正在给学校合唱节做一张猫咪海报'},
            {'role':'assistant','content':'原创测试回复'},
            {'role':'user','content':followup},{'role':'assistant','content':'第二次回复'}]
    a={'sample_id':'train','split':'train','messages':conversation('预算改为五十元，请计算打印张数和邮寄份数')}
    b={'sample_id':'dev','split':'validation','messages':conversation('现在改画一架钢琴，配色只要蓝色和白色')}
    report=overlap_audit([a,b])
    assert not report['passed'] and report['findings'][0]['shared_specific_opening']
    assert not overlap_audit([b],[a])['passed']
    assert not same_specific_opening('你好\n聊聊画画','你好\n唱一首歌')
