"""Export audience messages and their recorded answers from reviewed broadcast windows."""
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from persona_data.loom.store import file_hash, read_rows, write_json, write_rows
from persona_data.models import canonical, digest

from .dataset_versions import role_cases
from .datasets import checked_paths
from .media_capture import Asset, bilibili_part
from .media_dataset import source_turns
from .media_transcript import Draft
from .question_overlap import lexical_duplicate, normalized


def partition_keys(event, audio, url):
    try:
        source = bilibili_part(url)
    except ValueError:
        source = canonical(url)
    return (("event", event), ("audio", audio), ("url", source))


def claim_partition(owners, keys, split):
    for key in keys:
        if owners.setdefault(key, split) != split:
            raise ValueError("同一直播场次、音轨或来源地址跨分区。")


def index_speech(index, draft, split, *, check):
    # Different encodes and trims can share speech despite unrelated file hashes and titles.
    text = normalized("".join(segment.text for segment in draft.segments))
    for start in range(len(text) - 31):
        phrase = text[start:start + 32]
        if len(set(phrase)) < 10:
            continue
        splits = index.setdefault(phrase, set())
        if check and splits - {split}:
            raise ValueError("两个分区的近源录音有连续 32 字转写重合，请复核是否同场或转载。")
        splits.add(split)


def prior_exposure(work, role, dataset):
    owners, texts, speech = {}, [], {}
    indexed_audio = set()
    with checked_paths(work.catalog.dataset(role, dataset)) as paths:
        groups = json.loads(paths["splits"].read_bytes())
        docs = json.loads(paths["research"].read_bytes())["documents"]
        for doc in docs:
            if doc.get("media_event"):
                keys = partition_keys(doc["media_event"], doc["media_audio_sha256"], doc["url"])
                split = doc.get("source_split") or groups[doc["group"]]
                claim_partition(owners, keys, split)
                audio = doc["media_audio_sha256"]
                if audio not in indexed_audio and doc.get("media_origin") and doc.get("media_files"):
                    asset = Asset.model_validate(doc["media_files"]["draft"])
                    path = asset.resolve(Path(doc["media_origin"]).parent)
                    index_speech(speech, Draft.model_validate_json(path.read_bytes()), split, check=False)
                    indexed_audio.add(audio)
        for split in ("train", "validation"):
            for row in read_rows(paths[split]):
                texts.extend((split, msg["role"], msg["content"]) for msg in row["messages"]
                             if msg["role"] in ("user", "assistant"))
        ledger = json.loads(paths["receipts"].read_bytes())
        cases = [*read_rows(paths["development"]), *read_rows(paths["heldout"]),
                 *ledger.get("protected_cases", []), *role_cases(work.catalog, role)]
        texts.extend(("reserved", "user", q) for case in cases for q in case["users"])
        texts.extend(("withdrawn", "user", q) for q in ledger.get("removed_openings", []))
    missing_drafts = {value for kind, value in owners if kind == "audio"} - indexed_audio
    return owners, texts, speech, len(missing_drafts)


def collect_audience(manifests, speakers, owners, texts, speech=None):
    speech = {} if speech is None else speech
    train, prompts, audit = [], {"validation": [], "test": []}, []
    seen = set()
    exported_pairs = set()
    indexed = set()
    for manifest in manifests:
        manifest_sha = file_hash(manifest)
        transcripts = {}
        turns = source_turns(manifest, True, transcripts=transcripts)
        for audio, (split, draft) in transcripts.items():
            if (audio, split) not in indexed:
                index_speech(speech, draft, split, check=True)
                indexed.add((audio, split))
        for key, (turn, review, url, audio, origin) in turns.items():
            if review.speaker.strip().casefold() not in speakers:
                raise ValueError("核验记录与所选角色不符。")
            split = review.split
            claim_partition(owners, partition_keys(digest(["broadcast", review.event]), audio, url), split)
            sample = "aud-" + digest([audio, turn.reply_time.model_dump(), turn.reply])[:24]
            if sample in seen:
                raise ValueError("同一原答被重复选取，请只保留一次最终归因。")
            seen.add(sample)
            attribution = turn.audience
            row = {"id": sample, "split": split, "source": url, "event": review.event,
                   "audio_sha256": audio, "manifest_sha256": manifest_sha, "review_sha256": key[0],
                   "reviewer": review.reviewer, "cue_time": turn.cue_time.model_dump(),
                   "reply_time": turn.reply_time.model_dump(), "recorded_cue": turn.cue,
                   "reply": turn.reply, "cue_kind": turn.cue_kind, "origin": origin,
                   "attribution": attribution.model_dump() if attribution else None}
            audit.append(row)
            if not attribution or attribution.decision != "confirmed":
                row["status"] = attribution.decision if attribution else "unreviewed"
                continue
            if origin not in {"screen_chat", "host_readback"}:
                row["status"] = "unverified_readback"
                continue
            for previous_split, role, previous in texts:
                if split == previous_split:
                    continue
                if role == "user" and lexical_duplicate(turn.cue, previous):
                    raise ValueError(f"{sample} 的来话与 {previous_split} 重叠。")
                if role == "assistant" and len(normalized(turn.reply)) >= 12 and lexical_duplicate(turn.reply, previous):
                    raise ValueError(f"{sample} 的原答与 {previous_split} 重叠。")
            pair = (normalized(turn.cue), normalized(turn.reply))
            if pair in exported_pairs:
                row["status"] = "duplicate_pair"
                continue
            exported_pairs.add(pair)
            texts.extend([(split, "user", turn.cue), (split, "assistant", turn.reply)])
            row["status"] = "exported"
            if split == "train":
                train.append({"messages": [{"role": "user", "content": turn.cue},
                                           {"role": "assistant", "content": turn.reply}]})
            else:
                prompts[split].append({"id": sample, "users": [turn.cue]})
    return train, prompts, audit


def build_audience(work, role, dataset, manifests, directory):
    actor = work.catalog.role(role)
    speakers = {s.strip().casefold() for s in (actor["name"], *actor.get("aliases", []))}
    owners, texts, speech, missing = prior_exposure(work, role, dataset)
    train, prompts, audit = collect_audience(manifests, speakers, owners, texts, speech)
    if missing and prompts["test"]:
        raise ValueError(f"父版本有 {missing} 条录音缺少冻结转写，无法完成测试来源复核。")
    summary = {"parent": dataset, "train": len(train), **{s: len(rows) for s, rows in prompts.items()},
               "decisions": dict(Counter(row["status"] for row in audit)),
               "channels": dict(Counter(row["attribution"]["channel"] for row in audit if row["status"] == "exported"))}
    directory = Path(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        raise FileExistsError(f"导出目录已存在：{directory}")
    with TemporaryDirectory(dir=directory.parent) as tmp:
        stage = Path(tmp) / "export"
        write_rows(stage / "train.jsonl", train)
        write_json(stage / "dataset_info.json", {"audience_train": {
            "file_name": "train.jsonl", "formatting": "sharegpt", "columns": {"messages": "messages"},
            "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant"}}})
        for split, cases in prompts.items():
            write_json(stage / f"{split}-prompts.json", cases)
        write_rows(stage / "audit.jsonl", audit)
        write_json(stage / "summary.json", summary)
        stage.rename(directory)
    return summary
