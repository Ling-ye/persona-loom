"""Optional LLaMA-Factory bridge. Run inside the user's training environment."""
import json
from copy import deepcopy
from pathlib import Path

from .models import digest
from .quality import atomic_json
from .supervision import supervised_indices


def prepare(records_path, model_path, output, cutoff_len=2048, template_name='qwen3_5'):
    from datasets import Dataset, DatasetDict
    from llamafactory.data import get_template_and_fix_tokenizer
    from llamafactory.data.processor.supervised import SupervisedDatasetProcessor
    from llamafactory.hparams import DataArguments, ModelArguments
    from llamafactory.model import load_tokenizer

    output = Path(output)
    if output.exists():
        raise ValueError('Use a new tokenized output directory')
    records = [json.loads(s) for s in Path(records_path).read_text(encoding='utf-8').splitlines() if s.strip()]
    model_args = ModelArguments(model_name_or_path=str(model_path))
    bundle = load_tokenizer(model_args)
    args = DataArguments(template=template_name, cutoff_len=1_000_000, train_on_prompt=False,
                         enable_thinking=False, packing=False)
    template = get_template_and_fix_tokenizer(bundle['tokenizer'], args)
    data, audits = {}, []
    for record in records:
        targets = supervised_indices(record)
        local = deepcopy(args)
        local.mask_history = record.get('supervision') == 'last_assistant'
        encoder = SupervisedDatasetProcessor(template, bundle['tokenizer'], bundle.get('processor'), local)
        messages = record['messages']
        ids, labels = encoder._encode_data_example(messages[1:-1], messages[-1:], messages[0]['content'], '', [], [], [])
        if len(ids) > cutoff_len:
            raise ValueError(f"Overlength {record['sample_id']}: {len(ids)} > {cutoff_len}; no truncation allowed")
        pairs = list(template.encode_multiturn(bundle['tokenizer'], messages[1:], messages[0]['content'], '', local.mask_history))
        offset = 0
        for turn, (src, dst) in enumerate(pairs):
            message_index = 2 + turn*2
            span = labels[offset + len(src):offset + len(src) + len(dst)]
            if message_index in targets:
                if span != dst:
                    raise ValueError('Assistant supervision differs from exact Factory target tokens')
            elif any(t != -100 for t in span):
                raise ValueError('Failure history leaked into supervision')
            if any(t != -100 for t in labels[offset:offset+len(src)]):
                raise ValueError('Prompt tokens unexpectedly supervised')
            offset += len(src) + len(dst)
        if offset != len(ids) or not any(t != -100 for t in labels):
            raise ValueError('Encoding/token alignment mismatch')
        data.setdefault(record['split'], []).append({'input_ids': ids, 'labels': labels,
            'attention_mask': [1]*len(ids), 'images': None, 'videos': None, 'audios': None})
        audits.append({'sample_id': record['sample_id'], 'split': record['split'], 'tokens': len(ids),
            'supervised_message_indices': targets, 'input_sha256': digest(ids), 'labels_sha256': digest(labels)})
    DatasetDict({k: Dataset.from_list(v) for k, v in data.items()}).save_to_disk(str(output))
    report = {'passed': True, 'input_sha256': digest(Path(records_path).read_bytes()),
        'template': template_name, 'thinking': False, 'cutoff_len': cutoff_len,
        'counts': {k: len(v) for k, v in data.items()}, 'rows': audits,
        'max_tokens': max(a['tokens'] for a in audits), 'no_truncation': True}
    atomic_json(output.parent / (output.name + '-validation.json'), report)
    return report


if __name__ == '__main__':
    # The training environment can use this entry without loading channel adapters.
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--records', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--cutoff-len', type=int, default=2048)
    a = ap.parse_args()
    result = prepare(a.records, a.model, a.output, a.cutoff_len)
    print(json.dumps({k:v for k,v in result.items() if k!='rows'}, ensure_ascii=False))
