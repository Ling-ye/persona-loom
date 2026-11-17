"""Run with the user's LLaMA-Factory Python. Does not load model weights or train."""
import hashlib
import json
import sys
from pathlib import Path

from llamafactory.data.loader import _get_dataset_processor, _load_single_dataset
from llamafactory.data.parser import get_dataset_list
from llamafactory.data.template import get_template_and_fix_tokenizer
from llamafactory.hparams import DataArguments, ModelArguments
from transformers import AutoProcessor, AutoTokenizer, Seq2SeqTrainingArguments

root, model, cutoff = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
template_name = sys.argv[4] if len(sys.argv) > 4 else "qwen3_5_nothink"
report_path = root / "llamafactory_validation.json"
report_path.write_text(json.dumps({"passed": False, "status": "running"}), encoding="utf-8")
tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
model_args = ModelArguments(model_name_or_path=model)
multimodal_processor = AutoProcessor.from_pretrained(model, local_files_only=True, trust_remote_code=False)
training_args = Seq2SeqTrainingArguments(
    output_dir=str(root / "validation_cache"), use_cpu=True, report_to=[], disable_tqdm=True,
)
registry = json.loads((root / "dataset_info.json").read_text())
report = {"passed": True, "splits": {}, "template": template_name, "cutoff_len": cutoff,
          "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob("*.jsonl")}}
for split in ("train", "validation", "test"):
    name = "persona_" + split
    if name not in registry:
        continue
    data_args = DataArguments(
        dataset_dir=str(root), dataset=name, template=template_name,
        cutoff_len=1_000_000, preprocessing_num_workers=1,
    )
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    dataset = _load_single_dataset(get_dataset_list([name], str(root))[0],
                                   model_args, data_args, training_args)
    processor = _get_dataset_processor(data_args, "sft", template, tokenizer, multimodal_processor)
    maximum, total = 0, 0
    for offset in range(0, len(dataset), 32):
        result = processor.preprocess_dataset(dataset[offset:offset + 32])
        if len(result["input_ids"]) != min(32, len(dataset) - offset):
            raise ValueError("LLaMA-Factory dropped malformed samples")
        for ids, labels in zip(result["input_ids"], result["labels"]):
            if len(ids) > cutoff:
                raise ValueError(f"{split}: sample would be truncated ({len(ids)} > {cutoff})")
            if len(ids) != len(labels) or not any(t != -100 for t in labels) or not any(t == -100 for t in labels):
                raise ValueError("Missing assistant labels or prompt masking")
            total += 1
            maximum = max(maximum, len(ids))
    report["splits"][split] = {"count": total, "max_tokens": maximum}
(root / "llamafactory_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report))
