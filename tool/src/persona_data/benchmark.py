"""Offline benchmark freezing, scoring and paired reports; no GPU or teacher invocation."""
from __future__ import annotations

import copy
import hashlib
import html
import json
from datetime import UTC, datetime
from pathlib import Path

import yaml

from . import free_singing_metrics as metrics
from .experiment_store import ExperimentStore

VERSION = 'free-singing-benchmark-1'


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode()


def write_once(path, data):
    path = Path(path)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'Immutable artifact differs: {path}')
        return
    with path.open('xb') as stream:
        stream.write(data)


def code_hashes():
    return {'benchmark': file_sha(__file__), 'metrics': file_sha(metrics.__file__)}


def _sha(value, label):
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError(f'{label} must be a SHA256 hex string')


def run_conditions(metadata):
    """Paths and the trained adapter are variables; inference conditions are fixed."""
    required = ('settings', 'decode', 'versions', 'source_script_sha256', 'model_config_sha256',
                'model_files_sha256', 'retrieval', 'suffix_repair', 'agent', 'history_policy')
    if any(key not in metadata for key in required):
        raise ValueError('Inference metadata is missing explicit execution conditions')
    for key in ('retrieval', 'suffix_repair', 'agent'):
        if metadata[key] is not False:
            raise ValueError('Standalone benchmark requires retrieval, suffix_repair and agent to be false')
    for key in ('source_script_sha256', 'model_config_sha256'):
        _sha(metadata[key], key)
    settings = metadata['settings']
    if not isinstance(settings, dict) or any(key not in settings for key in
                                           ('infer_dtype', 'infer_backend', 'template', 'enable_thinking')):
        raise ValueError('Metadata must declare precision, inference backend, template and thinking mode')
    decode = metadata['decode']
    if not isinstance(decode, dict) or any(key not in decode for key in
                                         ('do_sample', 'max_new_tokens', 'seed', 'num_beams', 'repetition_penalty')):
        raise ValueError('Decode settings must declare sampling, token limit, seed, beams and repetition penalty')
    if type(decode['seed']) is not int or type(decode['do_sample']) is not bool:
        raise ValueError('Seed must be an integer and do_sample a boolean')
    if type(decode['max_new_tokens']) is not int or decode['max_new_tokens'] < 1:
        raise ValueError('Token limit must be a positive integer')
    if decode['do_sample'] and any(key not in decode for key in ('temperature', 'top_p', 'top_k')):
        raise ValueError('Sampling needs explicit temperature, top_p and top_k')
    files = metadata['model_files_sha256']
    if not isinstance(files, dict) or not files:
        raise ValueError('Model file hashes are required')
    for name, checksum in files.items():
        _sha(checksum, name)
    if metadata.get('adapter_sha256'):
        _sha(metadata['adapter_sha256'], 'adapter_sha256')
        _sha(metadata.get('adapter_config_sha256'), 'adapter_config_sha256')
    if not isinstance(metadata['versions'], dict) or not metadata['versions']:
        raise ValueError('Runtime versions must be recorded')
    return {'settings': {key: value for key, value in settings.items()
                         if key not in ('model_name_or_path', 'adapter_name_or_path')},
            'decode': decode, 'versions': metadata['versions'],
            'source_script_sha256': metadata['source_script_sha256'],
            'model_config_sha256': metadata['model_config_sha256'],
            'tokenizer_files_sha256': {key: value for key, value in files.items()
                                      if any(word in key.lower() for word in ('token', 'vocab', 'merges', 'processor'))},
            'base_model_files_sha256': files if metadata.get('adapter_sha256') else None,
            'history_policy': metadata['history_policy'], 'retrieval': False, 'suffix_repair': False, 'agent': False}


def _mismatches(left, right, prefix=''):
    if isinstance(left, dict) and isinstance(right, dict):
        return [item for key in sorted(set(left) | set(right))
                for item in ([prefix + key] if key not in left or key not in right
                             else _mismatches(left[key], right[key], prefix + key + '.'))]
    return [] if left == right else [prefix.rstrip('.')]


def _case_validation(cases):
    if not isinstance(cases, list) or not cases:
        raise ValueError('Cases must be a nonempty list')
    rows = []
    for case in cases:
        if not isinstance(case, dict) or not isinstance(case.get('users'), list):
            raise ValueError('Every case requires users')
        history = []
        for turn, user in enumerate(case['users'], 1):
            history.append({'role': 'user', 'content': user})
            rows.append({'id': f'{case.get("id")}-t{turn}', 'case_id': case.get('id'), 'turn': turn,
                         'system': case.get('system', ''), 'history': copy.deepcopy(history), 'response': ''})
            history.append({'role': 'assistant', 'content': ''})
    metrics.validate_responses(rows, cases)


def freeze(recipe, output):
    recipe, output = Path(recipe).resolve(), Path(output).resolve()
    cfg = yaml.safe_load(recipe.read_text(encoding='utf-8-sig'))
    allowed = {'version', 'character', 'library', 'cases', 'reference_run', 'purpose', 'verify_history'}
    if not isinstance(cfg, dict) or set(cfg) - allowed or cfg.get('version') != 1:
        raise ValueError('Benchmark recipe version 1 has unknown or invalid fields')
    if cfg.get('purpose') not in ('prospective', 'retrospective'):
        raise ValueError('Explicitly choose prospective or retrospective; existing runs are retrospective')
    if not isinstance(cfg.get('character'), str) or not cfg['character'].strip():
        raise ValueError('A character identifier is required')
    if type(cfg.get('verify_history', True)) is not bool:
        raise ValueError('verify_history must be a boolean')
    inputs = {}
    for name in ('library', 'cases', 'reference_run'):
        if not isinstance(cfg.get(name), str) or not cfg[name]:
            raise ValueError(f'Recipe requires {name}')
        inputs[name] = (recipe.parent / cfg[name]).resolve()
    library, cases, reference = (read_json(inputs[name]) for name in ('library', 'cases', 'reference_run'))
    catalog = metrics.LyricCatalog(library)
    if library.get('character') is not None and library['character'] != cfg['character']:
        raise ValueError('Library belongs to another character')
    _case_validation(cases)
    conditions = run_conditions(reference)
    if reference.get('cases_sha256') not in (None, file_sha(inputs['cases'])):
        raise ValueError('Reference run used a different case file')
    # Exclusive directory creation protects all previously frozen protocol versions.
    output.mkdir(parents=True, exist_ok=False)
    filenames = {'library': 'library.json', 'cases': 'cases.json', 'reference_run': 'reference-run.json'}
    for name, filename in filenames.items():
        write_once(output / filename, inputs[name].read_bytes())
    write_once(output / 'recipe.yaml', recipe.read_bytes())
    protocol = {'version': VERSION, 'created_at': datetime.now(UTC).isoformat(),
                'character': cfg['character'], 'purpose': cfg['purpose'],
                'verify_history': cfg.get('verify_history', True), 'conditions': conditions,
                'example_only': reference.get('example_only', False),
                'code_sha256': code_hashes(), 'metric_version': metrics.VERSION,
                'files_sha256': {filename: file_sha(output / filename)
                                 for filename in [*filenames.values(), 'recipe.yaml']},
                'catalog': {'songs': catalog.song_count, 'nonempty_lines': catalog.line_count},
                'interpretation': 'Retrospective scoring is not preregistered or a new unseen test.'
                                  if cfg['purpose'] == 'retrospective' else 'Freeze before all runs in this protocol.'}
    write_once(output / 'protocol.json', json_bytes(protocol))
    write_once(output / 'protocol.sha256', (file_sha(output / 'protocol.json') + '\n').encode())
    return {'status': 'frozen', 'output': str(output), 'protocol_sha256': file_sha(output / 'protocol.json'),
            'purpose': cfg['purpose'], 'catalog': protocol['catalog']}


def load_protocol(workspace):
    workspace = Path(workspace).resolve()
    if (workspace / 'protocol.sha256').read_text().strip() != file_sha(workspace / 'protocol.json'):
        raise ValueError('Frozen protocol hash changed; use a new benchmark directory')
    protocol = read_json(workspace / 'protocol.json')
    if protocol.get('version') != VERSION or protocol.get('code_sha256') != code_hashes():
        raise ValueError('Protocol/scoring code changed; freeze a new benchmark instead of overwriting history')
    expected_names = {'library.json', 'cases.json', 'reference-run.json', 'recipe.yaml'}
    if set(protocol.get('files_sha256', {})) != expected_names:
        raise ValueError('Frozen input file manifest is incomplete')
    for name, checksum in protocol['files_sha256'].items():
        if file_sha(workspace / name) != checksum:
            raise ValueError(f'Frozen input hash changed: {name}')
    return protocol, read_json(workspace / 'library.json'), read_json(workspace / 'cases.json')


def read_completed_run(directory):
    directory = Path(directory)
    before = (directory / 'run.json').read_bytes()
    metadata = json.loads(before.decode('utf-8-sig'))
    raw = (directory / 'responses.jsonl').read_bytes()
    if (directory / 'run.json').read_bytes() != before:
        raise ValueError('Run metadata changed during read; retry after completion')
    if metadata.get('status') != 'completed':
        raise ValueError('Only completed inference runs can be scored')
    if metadata.get('responses_sha256') != hashlib.sha256(raw).hexdigest():
        raise ValueError('Response checksum differs from completed run metadata')
    rows = [json.loads(line) for line in raw.decode('utf-8-sig').splitlines() if line.strip()]
    if metadata.get('count') != len(rows):
        raise ValueError('Response count differs from completed run metadata')
    return metadata, rows, before, raw


def _check_run(protocol, workspace, metadata):
    if protocol.get('example_only'):
        raise ValueError('The shipped placeholder protocol is example-only; replace execution metadata before scoring')
    if metadata.get('cases_sha256') != protocol['files_sha256']['cases.json']:
        raise ValueError('Case hash differs: changed datasets require a new protocol and a matched baseline')
    if differences := _mismatches(protocol['conditions'], run_conditions(metadata)):
        raise ValueError('Inference condition mismatch: ' + ', '.join(differences))
    if protocol['purpose'] == 'prospective':
        try:
            started = datetime.fromisoformat(metadata['started_at'])
            frozen = datetime.fromisoformat(protocol['created_at'])
            if started < frozen:
                raise ValueError('Run began before this prospective protocol was frozen; use retrospective analysis')
        except (KeyError, TypeError) as exc:
            raise ValueError('Prospective runs require a timezone-aware started_at') from exc


def score(workspace, run):
    workspace, run = Path(workspace).resolve(), Path(run).resolve()
    protocol, library, cases = load_protocol(workspace)
    metadata, rows, meta_bytes, response_bytes = read_completed_run(run)
    _check_run(protocol, workspace, metadata)
    result = metrics.score_responses(rows, library, cases, protocol['verify_history'])
    result.update({'protocol_sha256': file_sha(workspace / 'protocol.json'),
                   'conditions_sha256': metrics.digest(protocol['conditions']), 'purpose': protocol['purpose'],
                   'file_provenance': {'cases': {'sha256': protocol['files_sha256']['cases.json']},
                                       'library': {'sha256': protocol['files_sha256']['library.json']},
                                       'run': {'sha256': hashlib.sha256(meta_bytes).hexdigest()},
                                       'responses': {'sha256': hashlib.sha256(response_bytes).hexdigest()}},
                   'code_sha256': protocol['code_sha256']})
    identity = metrics.digest([result['file_provenance']['run'], result['file_provenance']['responses']])
    destination = workspace / 'runs' / identity
    destination.mkdir(parents=True, exist_ok=True)
    write_once(destination / 'run.json', meta_bytes)
    write_once(destination / 'responses.jsonl', response_bytes)
    write_once(destination / 'score.json', json_bytes(result))
    with ExperimentStore(workspace / 'experiments.sqlite') as store:
        checksum = store.import_protocol(workspace / 'protocol.json')
        run_id = store.import_inference(destination, checksum)
        store.import_metrics(run_id, destination / 'score.json')
    return {'status': 'scored', 'output': str(destination), 'run_id': run_id, 'summary': result['summary']['all']}


def _load_score(path):
    directory = Path(path).resolve()
    if directory.is_file():
        directory = directory.parent
    workspace = directory.parent.parent
    protocol, library, cases = load_protocol(workspace)
    metadata, rows, meta_bytes, raw = read_completed_run(directory)
    _check_run(protocol, workspace, metadata)
    score = read_json(directory / 'score.json')
    expected = metrics.score_responses(rows, library, cases, protocol['verify_history'])
    if any(score.get(key) != value for key, value in expected.items()):
        raise ValueError('Stored score differs from the frozen raw answers')
    provenance = score.get('file_provenance', {})
    checks = {'run': hashlib.sha256(meta_bytes).hexdigest(), 'responses': hashlib.sha256(raw).hexdigest(),
              'cases': protocol['files_sha256']['cases.json'], 'library': protocol['files_sha256']['library.json']}
    if any(provenance.get(key, {}).get('sha256') != value for key, value in checks.items()):
        raise ValueError('Score input provenance changed')
    if (score.get('protocol_sha256') != file_sha(workspace / 'protocol.json')
            or score.get('conditions_sha256') != metrics.digest(protocol['conditions'])
            or score.get('code_sha256') != protocol['code_sha256']
            or score.get('purpose') != protocol['purpose']):
        raise ValueError('Score protocol binding changed')
    return {'directory': str(directory), 'protocol': protocol, 'score': score,
            'metadata': metadata, 'rows': rows, 'cases': cases}


def _cohort_key(item):
    conditions = copy.deepcopy(item['protocol']['conditions'])
    conditions['decode'].pop('seed', None)
    return metrics.digest({'cases': item['protocol']['files_sha256']['cases.json'],
                           'library': item['protocol']['files_sha256']['library.json'],
                           'character': item['protocol']['character'], 'conditions': conditions,
                           'code': item['protocol']['code_sha256'],
                           'verify_history': item['protocol']['verify_history']})


def compare(left, right, output):
    a, b = [_load_score(path) for path in left], [_load_score(path) for path in right]
    if not a or not b:
        raise ValueError('Both model groups need scored runs')
    if len({_cohort_key(item) for item in a + b}) != 1:
        raise ValueError('Cannot pool changed datasets, prompts, precision or execution conditions')
    def group(items):
        indexed = {item['score']['conditions_sha256']: item for item in items}
        if len(indexed) != len(items):
            raise ValueError('Duplicate conditions/seed within a model group')
        identities = {(item['metadata'].get('adapter_sha256'), item['metadata'].get('adapter_config_sha256'),
                       metrics.digest(item['metadata']['model_files_sha256'])) for item in items}
        if len(identities) != 1:
            raise ValueError('A pooled model group cannot contain different checkpoints or model weights')
        return indexed
    aa, bb = group(a), group(b)
    if set(aa) != set(bb):
        raise ValueError('Pairing requires exactly matching conditions and seeds')
    pairs = []
    for key in sorted(aa):
        first, second = aa[key], bb[key]
        if first['score']['protocol_sha256'] != second['score']['protocol_sha256']:
            raise ValueError('Each pair must use the same frozen protocol')
        first_rows = {row['id']: row for row in first['rows']}
        second_rows = {row['id']: row for row in second['rows']}
        first_scores = {row['id']: row for row in first['score']['details']}
        second_scores = {row['id']: row for row in second['score']['details']}
        cases = {case['id']: case for case in first['cases']}
        for identity, row in first_rows.items():
            pairs.append({'conditions_sha256': key, 'seed': first['metadata']['decode']['seed'],
                          'id': identity, 'case_id': row['case_id'], 'turn': row['turn'],
                          'user': cases[row['case_id']]['users'][row['turn'] - 1],
                          'system': cases[row['case_id']].get('system', ''),
                          'left': row, 'right': second_rows[identity],
                          'left_metric': first_scores[identity], 'right_metric': second_scores[identity]})
    result = {'version': VERSION, 'metric_version': metrics.VERSION,
              'purpose': sorted({item['protocol']['purpose'] for item in a + b}),
              'character': a[0]['protocol']['character'], 'matched_conditions': len(aa),
              'left': metrics.aggregate([{**item['left_metric'], 'id': f"seed-{item['seed']}:{item['id']}"}
                                         for item in pairs]),
              'right': metrics.aggregate([{**item['right_metric'], 'id': f"seed-{item['seed']}:{item['id']}"}
                                          for item in pairs]), 'pairs': pairs,
              'sources': {'left': [{'score_path': item['directory'], 'score_sha256': file_sha(Path(item['directory']) / 'score.json')}
                                  for item in a],
                          'right': [{'score_path': item['directory'], 'score_sha256': file_sha(Path(item['directory']) / 'score.json')}
                                   for item in b]},
              'limitations': ['Different seeds are repeated measurements of the same scenes, not independent new scenes.',
                              'No persona, factuality or naturalness score is inferred from lyric matches.',
                              'No automatic production checkpoint promotion is performed.',
                              'Retrospective comparisons do not establish an untouched test or preregistration.']}
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_once(output / 'comparison.json', json_bytes(result))
    write_once(output / 'comparison.html', render_comparison(result).encode())
    write_once(output / 'manifest.json', json_bytes({'files_sha256': {
        name: file_sha(output / name) for name in ('comparison.json', 'comparison.html')}}))
    return {'status': 'compared', 'output': str(output), 'matched_conditions': len(aa),
            'left': result['left'], 'right': result['right']}


def render_comparison(report):
    def esc(value):
        return html.escape(str(value), quote=True)
    labels = [('count', '回复数'), ('singing_rate', '结尾演唱率'), ('strict_valid_rate', '歌词逐字有效率'),
              ('normalized_valid_rate', '歌词文字有效率'), ('unique_valid_lines', '有效歌词种类'),
              ('confirmed_songs', '可确认歌曲数'), ('most_used_line_share', '最常用句占有效歌词比例'),
              ('truncated', '截断数'), ('repeated_to_truncation', '重复至截断数')]
    cells = ''.join('<tr><th>' + esc(label) + '</th><td>' + esc(report['left'][key])
                    + '</td><td>' + esc(report['right'][key]) + '</td></tr>' for key, label in labels)
    blocks = []
    for pair in report['pairs']:
        blocks.append('<details><summary>' + esc(pair['id']) + ' · seed ' + esc(pair['seed']) + ' · '
                      + esc(pair['user']) + '</summary><p>系统提示词：' + esc(pair['system'] or '（空）')
                      + '</p><div class="pair"><section><h3>基准</h3><pre>' + esc(pair['left']['response'])
                      + '</pre><small>歌词有效：' + esc(pair['left_metric']['normalized_valid'])
                      + '</small></section><section><h3>候选</h3><pre>' + esc(pair['right']['response'])
                      + '</pre><small>歌词有效：' + esc(pair['right_metric']['normalized_valid'])
                      + '</small></section></div></details>')
    return ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" '
            'content="width=device-width,initial-scale=1"><title>Persona Loom · 自由演唱对比</title>'
            '<style>body{max-width:1100px;margin:36px auto;padding:0 20px;font-family:system-ui;line-height:1.6;'
            'background:#f6f8fc;color:#172033}table{border-collapse:collapse;width:100%;background:white}'
            'th,td{border:1px solid #dde3ee;padding:10px;text-align:left}details{background:white;margin:14px 0;'
            'padding:14px;border:1px solid #dde3ee;border-radius:8px}summary{cursor:pointer}.pair{display:grid;'
            'grid-template-columns:1fr 1fr;gap:20px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit}'
            '@media(max-width:700px){.pair{grid-template-columns:1fr}}</style><body><h1>Persona Loom · 自由演唱对比</h1>'
            '<p>人物：' + esc(report['character']) + '；成对条件：' + esc(report['matched_conditions'])
            + '；用途：' + esc(', '.join(report['purpose']))
            + '。文字有效率仅忽略 Unicode 标点与空白，不接受改词、拼接或片段。歌曲与原句均允许自由选择。</p>'
            '<table><tr><th>指标</th><th>基准</th><th>候选</th></tr>' + cells + '</table>'
            '<p>多样性为描述指标；正常回答、事实、角色身份和自然度须另外审核。重复抽样不等于新增独立测试场景。</p>'
            + ''.join(blocks) + '</body></html>')


def status(workspace):
    workspace = Path(workspace).resolve()
    protocol, _, _ = load_protocol(workspace)
    database = workspace / 'experiments.sqlite'
    if not database.exists():
        return {'status': 'frozen_no_runs', 'purpose': protocol['purpose'], 'database': str(database)}
    with ExperimentStore(database) as store:
        return {'status': 'recorded', 'purpose': protocol['purpose'], 'database': str(database), **store.integrity()}
