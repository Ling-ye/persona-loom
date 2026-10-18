import json
import threading
import time

import pytest

from persona_data.models import digest
from persona_data.preference_lyrics import compact_lyric_catalog, lyric_aliases, resolve_lyric_ids


def test_compact_catalog_retains_every_line_song_and_title():
    sources={'lines':{'b':{'text':'原创第二句','song_id':'s','title':'原创歌'},
        'a':{'text':'原创第一句','song_id':'s','title':'原创歌'},
        'c':{'text':'原创第一句','song_id':'t','title':'另一首原创歌'}}}
    payload=compact_lyric_catalog(sources)
    restored={}
    for song in payload:
        for alias,text in song['lines']:
            key=resolve_lyric_ids([alias],sources)[0]
            restored[key]={'text':text,'song_id':song['song_id'],'title':song['title']}
    assert restored==sources['lines']
    assert lyric_aliases(sources)==lyric_aliases({'lines':dict(reversed(list(sources['lines'].items())))})
    assert resolve_lyric_ids(['a','lyr:0002'],sources)==['a','b']
    with pytest.raises(ValueError,match='Unknown lyric'):
        resolve_lyric_ids(['lyr:9999'],sources)
    with pytest.raises(ValueError,match='collide'):
        compact_lyric_catalog({'lines':{'lyr:0001':{'text':'fixture'}}})


def test_transport_failure_cancels_waiting_reviews(tmp_path,monkeypatch):
    import persona_data.preferences as mod
    from persona_data.models import AdapterError
    source={'cards':{'e':{'kind':'experience','source_binding_verified':True}},
        'lines':{'l':{'text':'answer','song_id':'fixture'}},'input_hashes':{}}
    monkeypatch.setattr(mod,'load_recipe',lambda p:{'generation':{'parallel_batches':2}})
    monkeypatch.setattr(mod,'preference_sources',lambda r:source)
    calls=[]
    lock=threading.Lock()
    class Teacher:
        def generate(self,prompt,schema):
            with lock:
                calls.append(prompt)
                first=len(calls)==1
            time.sleep(.05 if first else .15)
            if first: raise AdapterError('teacher_timeout','original transport failure',True)
            return schema(chosen_index=0,reason='fixture',rejected_error='invented',
                error_category='facts',rejected_quote='invented',task_score=4,
                supported_claims=[{'text':'grounded','evidence_ids':['e']}],unsupported_claims=[],
                nickname_self_reference=True,recognizable_lyrics=True,lyric_source_ids=['lyr:0001'],
                lyric_rendered_text='answer',lyric_reason='fixture')
    monkeypatch.setattr(mod,'CodexCLI',lambda *args:Teacher())
    rows=[]
    for i in range(20):
        prompt=[{'role':'system','content':''},{'role':'user','content':digest(['unique scenario',i])}]
        rows.append({'pair_id':str(i),'split':'train','category':'facts','prompt':prompt,'evidence_ids':['e'],
            'candidates':[{'response':s,'prompt_sha256':digest(prompt),'model_sha256':'a'*64,
                'generation':{'seed':42}} for s in ('grounded answer','invented answer')]})
    path=tmp_path/'input.jsonl'
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(AdapterError,match='original transport failure'):
        mod.build(path,'recipe',tmp_path/'out','a'*64)
    assert len(calls)<=4  # At most the active workers/race, never the queued dataset.
