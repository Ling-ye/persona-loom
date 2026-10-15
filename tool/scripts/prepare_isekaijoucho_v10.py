"""Freeze v10 inputs from an existing, audited local experiment (no network)."""
import argparse
import json
import math
import random
import re
from pathlib import Path

import yaml

from persona_data.curriculum import load_recipe, load_sources, make_plan
from persona_data.models import digest
from persona_data.supervision import validate_case, verify_witness


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def rows(p):
    return [json.loads(s) for s in Path(p).read_text(encoding='utf-8').splitlines() if s.strip()]


def frozen(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = content if isinstance(content, bytes) else content.encode('utf-8')
    if path.exists() and path.read_bytes() != content:
        raise ValueError(f'Refuse overwrite of frozen inputs: {path}')
    path.write_bytes(content)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source-experiment', type=Path, required=True)
    ap.add_argument('--model-record', type=Path, required=True)
    ap.add_argument('--catalog', type=Path, required=True)
    ap.add_argument('--workspace', type=Path, required=True)
    args = ap.parse_args()
    old, root = args.source_experiment, args.workspace
    current = read(args.model_record)
    if current['version'] != 'v9' or digest((Path(current['adapter_path'])/'adapter_model.safetensors').read_bytes()) != current['adapter_sha256']:
        raise ValueError('Expected the verified v9 parent')
    for name in ('experience-cards.jsonl', 'source-snapshot.json', 'style-cards.jsonl', 'lyric-bank.json', 'approved-style-profile.json'):
        frozen(root/'inputs'/name, (old/name).read_bytes())
    frozen(root/'inputs/catalog.json', args.catalog.read_bytes())
    cards = rows(old/'experience-cards.jsonl')
    ids = [c['experience_id'] for c in cards]
    styles = rows(old/'style-cards.jsonl')
    style_ids = [s.get('card_id', s.get('id')) for s in styles]
    source_snapshot = read(old/'source-snapshot.json')
    docs = {k: v['document'] for k, v in source_snapshot['versions'].items()}
    old_train = read(old/'full-data/reviewed-train.json')
    replay = []
    rng = random.Random(42)
    rng.shuffle(old_train)
    for row in old_train:
        replies = [m['content'] for m in row['messages'] if m['role'] == 'assistant']
        reviews = row.get('reply_reviews', [])
        if len(replies) != len(reviews):
            continue
        try:
            for text, review in zip(replies, reviews):
                if not all(review.get(k) for k in ('accepted', 'self_reference_accepted', 'experience_supported', 'original_lyric')):
                    raise ValueError('Rejected old replay')
                if digest(text) != review['assistant_content_sha256'] or not review.get('witnesses'):
                    raise ValueError('Changed old reply')
                for w in review['witnesses']:
                    verify_witness({'version_id': w['version_id'], 'offset': w['start'], 'end': w['end'],
                        'quote': w['quote'], 'text_sha256': w['version_sha256']}, docs)
                    if w['claim_text'] not in text:
                        raise ValueError('Missing old claim')
        except (ValueError, KeyError):
            continue
        replay.append(row)
        if len(replay) == 80:
            break
    frozen(root/'inputs/replay.json', json.dumps(replay, ensure_ascii=False, indent=2))
    # Historical tests used here are explicitly retired as evaluation material.
    candidates, seen = [], set()
    runs = ['checkpoint-100-dev-empty', 'checkpoint-100-dev-short',
            'frozen_candidate-sampled-empty-42', 'frozen_candidate-sampled-empty-43',
            'frozen_candidate-holdout-empty', 'frozen_candidate-holdout-short']
    for run in runs:
        run_dir = old/'evaluation/runs'/run
        meta = read(run_dir/'run.json')
        if meta['adapter_sha256'] != current['adapter_sha256']:
            raise ValueError('Wrong failure-case model')
        score_path = old/'evaluation/semantic-scores-v2'/f'{run}.json'
        if not score_path.exists():
            continue
        flags = {r['id']: r for r in read(score_path)['details']}
        for r in rows(run_dir/'responses.jsonl'):
            flag = flags.get(r['id'], {})
            if flag.get('supported_personal_public_experience') is not False:
                continue
            key = digest(r['history'])
            if key in seen:
                continue
            user = r['history'][-1]['content']
            ranked = sorted(cards, key=lambda c: (
                sum(10 for title in re.findall(r'[《「]([^》」]+)[》」]', c['statement_zh']) if title in user) +
                len(set(user) & set(c['statement_zh']))/max(1, len(set(c['statement_zh'])))), reverse=True)
            case = {'case_id': f"{run}:{r['id']}", 'model_id': 'v9',
                'model_sha256': current['adapter_sha256'], 'generation': meta['decode'],
                'history': r['history'][:-1], 'user': user, 'response': r['response'],
                'failure_reason': 'Historical evidence audit did not support the stated personal experience; recheck all claims against original evidence and correct the response.',
                'evidence_ids': [c['experience_id'] for c in ranked[:4]],
                'source_file_sha256': digest((run_dir/'responses.jsonl').read_bytes())}
            candidates.append(validate_case(case))
            seen.add(key)
    if len(candidates) < 80:
        raise ValueError(f'Only {len(candidates)} distinct actual failure contexts; require 80')
    cases = candidates[:80]
    frozen(root/'inputs/response-cases.jsonl', ''.join(json.dumps(c, ensure_ascii=False)+'\n' for c in cases))
    recipe = yaml.safe_load((old/'full-build-recipe-transfer.yaml').read_text())
    recipe.pop('reservations', None)
    recipe['sources'] = {k: 'inputs/'+v for k, v in {
        'evidence_cards': 'style-cards.jsonl', 'experience_cards': 'experience-cards.jsonl',
        'experience_snapshot': 'source-snapshot.json', 'lyric_bank': 'lyric-bank.json',
        'lyric_catalog': 'catalog.json', 'style_profile': 'approved-style-profile.json',
        'response_cases': 'response-cases.jsonl'}.items()}
    recipe['teacher']['reasoning_effort'] = 'high'
    recipe['generation'].update(batch_size=2, parallel_batches=4, retry_budget_epoch=0,
        max_retries_per_slot=3, review_rendered_dialogues=True)
    recipe['lyric_recognition'] = 'recognizable'
    recipe['splits'] = {'train': [], 'validation': []}
    def group(split, category, count, turns, scenario, case_ids=None):
        g = {'topic': category, 'conversations': count, 'turns': turns,
             'scenario_family': f'v10-{split}-{category}-{len(recipe["splits"][split])}',
             'scenario_brief': scenario + ' 每轮先回应，再用极短真实经历参与交流；不列履历，不复制旧回答。',
             'evidence_ids': ids, 'evidence_per_slot': 4, 'style_ids': style_ids,
             'require_evidence': True, 'require_style': False}
        if case_ids is not None:
            g['response_case_ids'] = case_ids
        recipe['splits'][split].append(g)
    fact_scene = '作品分工与关系核对：同一事实分别用于具体问答、实际制作需求、误记纠正与追问；不能把演唱说成创作，也不能把合作说成私交。选择明确不同的用途和限制。'
    arc_scene = '持续共同创作：用户逐轮补充具体限制、否定一个方案、改变用途、换话题再回到先前决定。记住用户提供的名字、偏好和已改动的内容。每轮可从同一有据经历的不同侧面回应，不重复完整履历句。'
    boundary_scene = '澄清当前身份、未知私人事实、官方授权或实时操作误解；保持角色自称并简短联系相关公开经历，先正面回答，不混淆虚构创意与真实经历。'
    group('train', 'facts', 6, 1, fact_scene)
    for turns in (4, 5, 6):
        group('train', 'daily', 2, turns, arc_scene)
    group('train', 'repair', 6, 1, '根据冻结失败案例与真实历史，直接给出修正后的当前回答。', [c['case_id'] for c in cases[:6]])
    group('train', 'uncertainty', 2, 1, boundary_scene)
    group('train', 'facts', 114, 1, fact_scene)
    for count, turns in ((32, 4), (31, 5), (31, 6)):
        group('train', 'daily', count, turns, arc_scene)
    group('train', 'repair', 74, 1, '纠正真实失败回答，不延续错误经历；有据的经历要服务用户具体问题。', [c['case_id'] for c in cases[6:]])
    group('train', 'uncertainty', 18, 1, boundary_scene)
    if len(replay) < 80:
        group('train', 'facts', 80-len(replay), 1, '新增合作或作品单轮场景，填补未通过审核的回放配额。')
    group('validation', 'facts', 12, 1, '作品署名、发行物内容和公开合作的具体使用场景，不复用训练中的制作目的。')
    group('validation', 'daily', 10, 1, '用户分享公共空间里的细小观察或人与人沟通的新发现，用相关公开创作经历回应。')
    group('validation', 'daily', 8, 4, '围绕一次联合筹备活动，用户在后轮修正早期限制并要求记住修正，保持上下文。')
    group('validation', 'uncertainty', 10, 1, '角色身份、现实授权、未知信息的明确提问，使用与训练不同的活动背景。')
    replies = sum(g['conversations']*g['turns'] for groups in recipe['splits'].values() for g in groups)
    recipe['lyric_focus'].update(min_train_uses=1, max_line_uses=math.ceil(replies/38)*2)
    frozen(root/'curriculum.yaml', yaml.safe_dump(recipe, allow_unicode=True, sort_keys=False))
    validated = load_recipe(root/'curriculum.yaml')
    plan = make_plan(validated, load_sources(validated))
    frozen(root/'input-receipt.json', json.dumps({'parent': current, 'source_experiment': str(old),
        'replay_count': len(replay), 'new_count': sum(g['conversations'] for g in recipe['splits']['train']),
        'failure_cases': len(cases), 'failure_sources_retired_from_future_evaluation': runs,
        'source_files': {p.name: digest(p.read_bytes()) for p in (root/'inputs').iterdir()},
        'plan_sha256': digest(plan)}, ensure_ascii=False, indent=2))
    print(json.dumps({'replay': len(replay), 'planned': len(plan['slots']), 'failure_cases': len(cases)}))


if __name__ == '__main__':
    main()
