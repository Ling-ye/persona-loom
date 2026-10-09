import copy
import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from persona_data import benchmark
from persona_data.cli import app


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def metadata():
    return {'settings': {'model_name_or_path': '/model', 'adapter_name_or_path': '/adapter',
                         'infer_dtype': 'bfloat16', 'infer_backend': 'huggingface',
                         'template': 'example', 'enable_thinking': False},
            'decode': {'do_sample': True, 'temperature': .7, 'top_p': .9, 'top_k': 50,
                       'seed': 42, 'seed_policy': 'per_case_turn', 'max_new_tokens': 384,
                       'num_beams': 1, 'repetition_penalty': 1.0},
            'versions': {'runtime': 'fixture'}, 'source_script_sha256': 'a' * 64,
            'model_config_sha256': 'b' * 64,
            'model_files_sha256': {'model.safetensors': 'c' * 64, 'tokenizer.json': 'd' * 64},
            'adapter_sha256': 'e' * 64, 'adapter_config_sha256': 'f' * 64,
            'retrieval': False, 'suffix_repair': False, 'agent': False,
            'history_policy': 'generated_previous_assistant_only'}


def fixture(tmp_path, purpose='retrospective', seed=42):
    tmp_path.mkdir(parents=True, exist_ok=True)
    library = {'character': 'demo', 'songs': [{'work_id': 'song', 'title': '原创小灯',
                                            'version_id': 'v1', 'full_text': '我为小灯留一道门\n把颜色留在纸上'}]}
    cases = [{'id': 'c', 'system': '', 'users': ['你好', '再说一句']}]
    write(tmp_path / 'library.json', library)
    write(tmp_path / 'cases.json', cases)
    meta = metadata()
    meta['decode']['seed'] = seed
    write(tmp_path / 'reference.json', meta)
    recipe = {'version': 1, 'character': 'demo', 'purpose': purpose, 'library': 'library.json',
              'cases': 'cases.json', 'reference_run': 'reference.json'}
    (tmp_path / 'recipe.yaml').write_text(yaml.safe_dump(recipe, allow_unicode=True))
    benchmark.freeze(tmp_path / 'recipe.yaml', tmp_path / 'frozen')
    return tmp_path / 'frozen', meta, cases


def run(tmp_path, frozen, meta, cases, second_valid=False):
    tmp_path.mkdir()
    meta = copy.deepcopy(meta)
    rows, history = [], []
    for turn, user in enumerate(cases[0]['users'], 1):
        history.append({'role': 'user', 'content': user})
        response = '自然回答。\n♪ ' + ('我为小灯留一道门' if turn == 1 or second_valid else '随意编造的句子')
        rows.append({'id': f'c-t{turn}', 'case_id': 'c', 'turn': turn, 'response': response,
                     'system': '', 'history': copy.deepcopy(history), 'finish_reason': 'stop'})
        history.append({'role': 'assistant', 'content': response})
    raw = ('\n'.join(json.dumps(row, ensure_ascii=False) for row in rows) + '\n').encode()
    (tmp_path / 'responses.jsonl').write_bytes(raw)
    meta.update({'status': 'completed', 'count': len(rows),
                 'cases_sha256': benchmark.file_sha(frozen / 'cases.json'),
                 'responses_sha256': hashlib.sha256(raw).hexdigest(),
                 'started_at': datetime.now(UTC).isoformat()})
    write(tmp_path / 'run.json', meta)
    return tmp_path


def test_idempotent_database_and_immutable_raw_snapshot(tmp_path):
    frozen, meta, cases = fixture(tmp_path / 'inputs')
    source = run(tmp_path / 'source', frozen, meta, cases)
    first = benchmark.score(frozen, source)
    second = benchmark.score(frozen, source)
    assert first == second and first['summary']['normalized_valid_rate'] == .5
    result = benchmark.status(frozen)
    assert result['sqlite_integrity'] == 'ok'
    assert result['counts']['inference_runs'] == 1 and result['counts']['responses'] == 2
    assert result['counts']['metrics'] == 1
    frozen_raw = Path(first['output']) / 'responses.jsonl'
    assert frozen_raw.read_bytes() == (source / 'responses.jsonl').read_bytes()
    (source / 'responses.jsonl').write_text('changed')
    with pytest.raises(ValueError, match='checksum'):
        benchmark.score(frozen, source)
    assert benchmark.status(frozen)['counts']['metrics'] == 1


@pytest.mark.parametrize('field', ['cases', 'temperature', 'source_script', 'precision', 'base_weights', 'tokenizer'])
def test_changed_conditions_do_not_write_scores_or_database(tmp_path, field):
    frozen, meta, cases = fixture(tmp_path / 'inputs')
    source = run(tmp_path / 'source', frozen, meta, cases)
    value = json.loads((source / 'run.json').read_text())
    if field == 'cases':
        value['cases_sha256'] = '0' * 64
    elif field == 'temperature':
        value['decode']['temperature'] = .8
    elif field == 'source_script':
        value['source_script_sha256'] = '0' * 64
    elif field == 'precision':
        value['settings']['infer_dtype'] = 'float16'
    elif field == 'base_weights':
        value['model_files_sha256']['model.safetensors'] = '0' * 64
    else:
        value['model_files_sha256']['tokenizer.json'] = '0' * 64
    write(source / 'run.json', value)
    with pytest.raises(ValueError, match='differs|mismatch'):
        benchmark.score(frozen, source)
    assert not (frozen / 'experiments.sqlite').exists()
    assert not (frozen / 'runs').exists()


def test_foreign_character_changed_inputs_and_overwrite_refused(tmp_path):
    frozen, _, _ = fixture(tmp_path / 'inputs')
    with pytest.raises(FileExistsError):
        benchmark.freeze(tmp_path / 'inputs/recipe.yaml', frozen)
    (frozen / 'cases.json').write_text('[]')
    with pytest.raises(ValueError, match='hash changed'):
        benchmark.load_protocol(frozen)
    recipe = yaml.safe_load((tmp_path / 'inputs/recipe.yaml').read_text())
    recipe['character'] = 'another'
    (tmp_path / 'inputs/recipe.yaml').write_text(yaml.safe_dump(recipe))
    with pytest.raises(ValueError, match='another character'):
        benchmark.freeze(tmp_path / 'inputs/recipe.yaml', tmp_path / 'foreign')
    assert not (tmp_path / 'foreign').exists()


def test_prospective_protocol_rejects_preexisting_run(tmp_path):
    frozen, meta, cases = fixture(tmp_path / 'inputs', purpose='prospective')
    source = run(tmp_path / 'source', frozen, meta, cases)
    value = json.loads((source / 'run.json').read_text())
    value['started_at'] = (datetime.now(UTC) - timedelta(days=1)).isoformat()
    write(source / 'run.json', value)
    with pytest.raises(ValueError, match='before'):
        benchmark.score(frozen, source)


def test_pooled_seeds_are_matched_and_same_model_not_mixed(tmp_path):
    left, right = [], []
    for seed in (42, 43):
        frozen, meta, cases = fixture(tmp_path / f'inputs{seed}', seed=seed)
        left_run = run(tmp_path / f'left{seed}', frozen, meta, cases)
        alternate = copy.deepcopy(meta)
        alternate['adapter_sha256'] = '1' * 64
        r = run(tmp_path / f'right{seed}', frozen, alternate, cases, second_valid=True)
        left.append(benchmark.score(frozen, left_run)['output'])
        right.append(benchmark.score(frozen, r)['output'])
    report = benchmark.compare(left, right, tmp_path / 'comparison')
    assert report['matched_conditions'] == 2
    assert report['left']['count'] == 4 and report['right']['normalized_valid_rate'] == 1
    assert (tmp_path / 'comparison/comparison.html').exists()
    with pytest.raises(ValueError, match='matching conditions'):
        benchmark.compare(left, right[:1], tmp_path / 'bad')
    with pytest.raises(ValueError, match='Duplicate'):
        benchmark.compare(left + left[:1], right, tmp_path / 'bad')
    with pytest.raises(ValueError, match='different checkpoints'):
        benchmark.compare([left[0], right[1]], right, tmp_path / 'bad')
    assert not (tmp_path / 'bad').exists()


def test_changed_dataset_cannot_be_pooled_even_if_new_baseline_exists(tmp_path):
    frozen, meta, cases = fixture(tmp_path / 'one')
    left_score = benchmark.score(frozen, run(tmp_path / 'l', frozen, meta, cases))['output']
    other, meta, cases = fixture(tmp_path / 'two')
    original = json.loads((other / 'cases.json').read_text())
    original[0]['users'][0] = '新的问题'
    write(tmp_path / 'two/cases.json', original)
    new = tmp_path / 'two/new'
    benchmark.freeze(tmp_path / 'two/recipe.yaml', new)
    r = benchmark.score(new, run(tmp_path / 'r', new, meta, original))['output']
    with pytest.raises(ValueError, match='changed datasets'):
        benchmark.compare([left_score], [r], tmp_path / 'bad')


def test_tampered_saved_metrics_refused_before_report(tmp_path):
    frozen, meta, cases = fixture(tmp_path / 'inputs')
    result = benchmark.score(frozen, run(tmp_path / 'source', frozen, meta, cases))
    p = Path(result['output']) / 'score.json'
    value = json.loads(p.read_text())
    value['summary']['all']['normalized_valid_rate'] = 1
    write(p, value)
    with pytest.raises(ValueError, match='Stored score'):
        benchmark.compare([p], [p], tmp_path / 'bad')
    assert not (tmp_path / 'bad').exists()


def test_user_text_escaped_in_comparison_html(tmp_path):
    frozen, meta, cases = fixture(tmp_path / 'inputs')
    source = run(tmp_path / 'source', frozen, meta, cases)
    rows = [json.loads(line) for line in (source / 'responses.jsonl').read_text().splitlines()]
    rows[-1]['response'] = '<script>alert(1)</script>\n♪ 我为小灯留一道门'
    raw = ('\n'.join(json.dumps(row, ensure_ascii=False) for row in rows) + '\n').encode()
    (source / 'responses.jsonl').write_bytes(raw)
    value = json.loads((source / 'run.json').read_text())
    value['responses_sha256'] = hashlib.sha256(raw).hexdigest()
    write(source / 'run.json', value)
    result = benchmark.score(frozen, source)
    benchmark.compare([result['output']], [result['output']], tmp_path / 'comparison')
    text = (tmp_path / 'comparison/comparison.html').read_text()
    assert '<script>' not in text and '&lt;script&gt;' in text


def test_demo_cli_freeze_is_offline_and_status_does_not_create_db(tmp_path):
    recipe = Path(__file__).parents[1] / 'configs/free-singing-demo.yaml'
    runner = CliRunner()
    result = runner.invoke(app, ['benchmark', 'freeze', '--recipe', str(recipe), '--output', str(tmp_path / 'frozen')])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)['purpose'] == 'prospective'
    result = runner.invoke(app, ['benchmark', 'status', '--workspace', str(tmp_path / 'frozen')])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)['status'] == 'frozen_no_runs'
    assert not (tmp_path / 'frozen/experiments.sqlite').exists()


def test_incomplete_inference_and_prompt_injection_not_scored(tmp_path):
    frozen, meta, cases = fixture(tmp_path / 'inputs')
    source = run(tmp_path / 'source', frozen, meta, cases)
    value = json.loads((source / 'run.json').read_text())
    value['status'] = 'running'
    write(source / 'run.json', value)
    with pytest.raises(ValueError, match='completed'):
        benchmark.score(frozen, source)
    value['status'] = 'completed'
    write(source / 'run.json', value)
    rows = [json.loads(line) for line in (source / 'responses.jsonl').read_text().splitlines()]
    rows[-1]['system'] = '偷偷替模型增加角色提示'
    raw = ('\n'.join(json.dumps(row, ensure_ascii=False) for row in rows) + '\n').encode()
    (source / 'responses.jsonl').write_bytes(raw)
    value['responses_sha256'] = hashlib.sha256(raw).hexdigest()
    write(source / 'run.json', value)
    with pytest.raises(ValueError, match='history/system'):
        benchmark.score(frozen, source)
    assert not (frozen / 'experiments.sqlite').exists()



def test_protocol_edit_and_scoring_code_change_require_new_protocol(tmp_path, monkeypatch):
    frozen, _, _ = fixture(tmp_path / 'inputs')
    original = benchmark.code_hashes()
    monkeypatch.setattr(benchmark, 'code_hashes', lambda: {**original, 'metrics': '0' * 64})
    with pytest.raises(ValueError, match='code changed'):
        benchmark.load_protocol(frozen)
    monkeypatch.undo()
    value = json.loads((frozen / 'protocol.json').read_text())
    value['purpose'] = 'prospective'
    write(frozen / 'protocol.json', value)
    with pytest.raises(ValueError, match='protocol hash changed'):
        benchmark.load_protocol(frozen)
