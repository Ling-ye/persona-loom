"""Finalize mixed-supervision SFT records without weakening review or quota gates."""
import json
import re
from collections import Counter
from pathlib import Path

from .models import digest
from .quality import atomic_json
from .supervision import supervised_indices, validate_lyric_reference, verify_witness


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def user_text(row):
    return '\n'.join(m['content'] for m in row['messages'] if m['role'] == 'user')


def grams(text):
    text = re.sub(r'\W+', '', text).lower()
    return {text[i:i+4] for i in range(max(1, len(text)-3))}


def opening(text):
    return text.split('\n',1)[0]


def same_specific_opening(left, right):
    """Do not treat short greetings/identity prompts as a complete scene."""
    a,b=opening(left),opening(right)
    if min(len(re.sub(r'\W+','',s)) for s in (a,b))<12:
        return False
    ag,bg=grams(a),grams(b)
    return a==b or len(ag&bg)/max(1,len(ag|bg))>=.85


def overlap_audit(records, historical=()):
    findings = []
    failure_variants = []
    prepared = [(r, user_text(r), grams(user_text(r))) for r in records]
    for i, (left, text, left_g) in enumerate(prepared):
        for right, other, right_g in prepared[:i]:
            score = len(left_g & right_g)/max(1, len(left_g | right_g))
            shared_opening = left['split']!=right['split'] and same_specific_opening(text,other)
            if text == other or score >= .85 or shared_opening:
                # A real failure context includes the erroneous assistant history.
                # Keep related repair variants together in TRAIN; never exempt
                # cross-split overlap or two copies of the same actual history.
                lc, rc = left.get('failure_case', {}), right.get('failure_case', {})
                if (text == other and left.get('origin') == right.get('origin') == 'failure_repair'
                        and left['split'] == right['split'] == 'train'
                        and lc.get('history') and rc.get('history')
                        and digest(lc['history']) != digest(rc['history'])
                        and lc.get('source_file_sha256') and rc.get('source_file_sha256')):
                    failure_variants.append({'left':left['sample_id'],'right':right['sample_id'],
                        'scenario_group_sha256':digest(text),'reason':'Same user scenario, distinct recorded erroneous histories; both training only'})
                    continue
                findings.append({'left': left['sample_id'], 'right': right['sample_id'],
                    'cross_split': left['split'] != right['split'], 'similarity': score,
                    'shared_specific_opening':shared_opening})
    prior = [(r, user_text(r), grams(user_text(r))) for r in historical]
    for row, text, row_g in prepared:
        if row.get('origin') in ('unchanged_replay', 'failure_repair'):
            continue
        for old, other, old_g in prior:
            score = len(row_g & old_g)/max(1, len(row_g | old_g))
            shared_opening=same_specific_opening(text,other)
            if text == other or score >= .85 or shared_opening:
                findings.append({'left': row['sample_id'], 'right': old.get('sample_id', digest(other)),
                    'historical_overlap': True, 'cross_split': row['split'] != 'train', 'similarity': score,
                    'shared_specific_opening':shared_opening})
    return {'passed': not findings, 'threshold': .85, 'findings': findings,
            'related_failure_variants':failure_variants,
            'policy': 'Complete user contexts and specific opening contexts across splits/history; shared facts or lyrics alone are allowed; explicit replay/repair lineage retained.'}


def finalize(workspace, output, historical_path=None, *, train_target=400,
             validation_target=40, empty_target=300, short_prompt=None, generated_directory='generated'):
    root, out = Path(workspace), Path(output)
    receipt = read(root/'input-receipt.json')
    for name, expected in receipt.get('source_files', {}).items():
        if Path(name).name != name or digest((root/'inputs'/name).read_bytes()) != expected:
            raise ValueError('Frozen release input changed: '+name)
    generated = root/generated_directory
    manifest = read(generated/'manifest.json')
    if manifest['status'] != 'complete':
        raise ValueError('Curriculum still has gaps; cannot release a partial training set')
    for name, expected in manifest['files'].items():
        if digest((generated/name).read_bytes()) != expected:
            raise ValueError(f'Generated artifact changed: {name}')
    records = read(generated/'review.json')
    recipe = read(generated/'recipe.json')
    short_prompt = short_prompt or recipe.get('system_prompt', {}).get('short_prompt') or recipe['character'].get('system_prompt')
    if not short_prompt or not 0 <= empty_target <= train_target or train_target <= 0:
        raise ValueError('Specify a short persona prompt and consistent release quotas')
    sources = read(generated/'input_snapshot.json')
    snapshot = read(root/'inputs/source-snapshot.json')
    docs = {k: v['document'] for k,v in snapshot['versions'].items()}
    for row in records:
        row['category'] = row.get('category') or row['topic']
        row['origin'] = 'failure_repair' if row.get('failure_case') else 'new_synthetic'
        if not row['review']['accepted'] or not row['review']['role_review']['accepted']:
            raise ValueError('Unreviewed generated row')
        indices = supervised_indices(row)
        for claim in row['experience_claims']:
            index = claim['message_index']
            if index not in indices or claim['claim_text'] not in row['messages'][index]['content']:
                raise ValueError('Claim bound to wrong supervised reply')
            for witness in claim['source_witnesses']:
                verify_witness(witness, docs)
        for index in indices:
            claims = [c for c in row['experience_claims'] if c['message_index'] == index]
            refs = [r for r in row['lyrics'] if r['message_index'] == index]
            if not claims or not refs:
                raise ValueError('Missing per-supervised-reply experience/lyric provenance')
            for ref in refs:
                validate_lyric_reference(row['messages'][index]['content'], ref, sources['lines'])
    replay = read(root/'inputs/replay.json')
    ordered = sorted(replay, key=lambda r: digest(['v10-replay-system', r['sample_id']]))
    for i, original in enumerate(ordered):
        row = json.loads(json.dumps(original))
        row.update(origin='unchanged_replay', split='train', supervision='all_assistant',
                   historical_sample_id=row['sample_id'], sample_id='replay:'+row['sample_id'])
        original_dialogue_hash = digest(row['messages'][1:])
        row['messages'][0]['content'] = '' if i < round(len(ordered)*empty_target/train_target) else short_prompt
        if digest(row['messages'][1:]) != original_dialogue_hash:
            raise ValueError('Replay dialogue changed')
        row['inherited_dialogue_sha256'] = original_dialogue_hash
        indices = supervised_indices(row)
        if len(indices) != len(row['reply_reviews']):
            raise ValueError('Replay requires one audit per supervised reply')
        for index, review in zip(indices, row['reply_reviews'], strict=True):
            if not all(review.get(k) for k in ('accepted', 'self_reference_accepted',
                                               'experience_supported', 'original_lyric')):
                raise ValueError('Replay reply lacks accepted source and persona review')
            if digest(row['messages'][index]['content']) != review['assistant_content_sha256']:
                raise ValueError('Replay changed after its source review')
            for w in review['witnesses']:
                verify_witness({'version_id': w['version_id'], 'offset': w['start'], 'end': w['end'],
                    'quote': w['quote'], 'text_sha256': w['version_sha256']}, docs)
        records.append(row)
    counts = Counter(r['split'] for r in records)
    systems = Counter('empty' if not r['messages'][0]['content'] else 'short' for r in records if r['split']=='train')
    expected_systems = {k:v for k,v in {'empty':empty_target,'short':train_target-empty_target}.items() if v}
    expected_counts = {k:v for k,v in {'train':train_target,'validation':validation_target}.items() if v}
    if counts != expected_counts or systems != expected_systems:
        raise ValueError(f'Wrong final quota/system mix: {counts}, {systems}')
    historical = read(historical_path) if historical_path else []
    audit = overlap_audit(records, historical)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Use an empty release directory')
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out/'overlap-audit.json', audit)
    if not audit['passed']:
        raise ValueError('Unresolved duplicate contexts; see overlap-audit.json')
    text = ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in records)
    (out/'records.jsonl').write_text(text, encoding='utf-8')
    partitions = {s: [r for r in records if r['split']==s] for s in ('train','validation')}
    partitions.update(train_all_assistant=[r for r in partitions['train'] if r.get('supervision')!='last_assistant'],
                      train_last_assistant=[r for r in partitions['train'] if r.get('supervision')=='last_assistant'])
    for name, subset in partitions.items():
        (out/f'{name}.jsonl').write_text(''.join(json.dumps({'messages':r['messages']}, ensure_ascii=False)+'\n' for r in subset), encoding='utf-8')
    tags = {'role_tag':'role','content_tag':'content','user_tag':'user','assistant_tag':'assistant','system_tag':'system'}
    atomic_json(out/'dataset_info.json', {f'persona_{name}': {'file_name':name+'.jsonl','formatting':'sharegpt',
        'columns':{'messages':'messages'}, 'tags':tags} for name in ('train_all_assistant','train_last_assistant','validation')})
    result = {'schema_version':3, 'build_id':digest(text), 'counts':dict(counts), 'system_counts':dict(systems),
        'finalizer_sha256':digest(Path(__file__).read_bytes()),
        'parent_model_sha256':receipt['parent']['adapter_sha256'],
        'input_receipt_sha256':digest((root/'input-receipt.json').read_bytes()),
        'curriculum_build_hash':manifest['build_hash'], 'replay_count':len(replay),
        'supervision_counts':dict(Counter(r.get('supervision','all_assistant') for r in partitions['train'])),
        'training_ready':False, 'requires_prepare_factory':True,
        'generic_messages_warning':'Mixed train.jsonl is archival; plain Factory loading loses per-record loss masks.',
        'files':{p.name:digest(p.read_bytes()) for p in out.iterdir() if p.is_file()}}
    atomic_json(out/'manifest.json', result)
    return result
