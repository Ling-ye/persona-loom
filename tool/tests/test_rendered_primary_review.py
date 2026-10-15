import json
import yaml
from persona_data.curriculum import CurriculumReviews,run_curriculum
from test_curriculum import recipe_path as recipe_path,FakeTeacher

def test_primary_sees_every_real_assembled_reply_including_original_lyric(recipe_path,tmp_path):
    value=yaml.safe_load(recipe_path.read_text());value['generation']['review_rendered_dialogues']=True
    recipe_path.write_text(yaml.safe_dump(value,allow_unicode=True))
    class Teacher(FakeTeacher):
        def __init__(self):super().__init__();self.packets=[]
        def generate(self,prompt,schema):
            if schema is CurriculumReviews:
                data=json.loads(prompt.split('\n',1)[1]);self.packets.append(data)
                assert '不能因body字段没有歌词就判缺少演唱' in prompt
                lines={l['id']:l['text'] for l in data['lyrics']}
                candidates={c['slot_id']:c for c in data['candidates']}
                for view in data['rendered_previews']:
                    turns=candidates[view['slot_id']]['turns']
                    replies=[m['content'] for m in view['messages'] if m['role']=='assistant']
                    assert replies==[t['body'].rstrip()+'\n♪ '+lines[t['lyric_id']] for t in turns]
                    assert all('♪' not in t['body'] for t in turns)
            return super().generate(prompt,schema)
    teacher=Teacher();report=run_curriculum(recipe_path,tmp_path/'result',teacher=teacher)
    assert report['status']=='complete' and teacher.packets
    assert any(len(c['turns'])==3 for p in teacher.packets for c in p['candidates'])

def test_render_review_disabled_keeps_legacy_primary_packet(recipe_path,tmp_path):
    teacher=FakeTeacher();run_curriculum(recipe_path,tmp_path/'result',teacher=teacher)
    assert all('rendered_previews' not in json.loads(p.split('\n',1)[1])
        for p,s in teacher.calls if s=='CurriculumReviews')
