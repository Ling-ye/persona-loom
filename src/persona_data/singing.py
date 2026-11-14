"""Explicit singing tasks with immutable source lines and shared-repertoire evaluation."""

from __future__ import annotations

from collections import Counter

from .models import AdapterError, digest
from .persona_policy import unquoted


def quota(weights, total):
    scale = sum(weights.values())
    counts = {k: total * v // scale for k, v in weights.items()}
    order = sorted(weights, key=lambda k: (-(total * weights[k] % scale), k))
    for key in order[:total - sum(counts.values())]:
        counts[key] += 1
    return counts


def topic_quotas(recipe, splits):
    result = {s: quota(recipe.topics, n) for s, n in splits.items()}
    if recipe.persona.intensity == "strong":
        totals = quota(recipe.topics, sum(splits.values()))
        actual = Counter({k: sum(row[k] for row in result.values()) for k in totals})
        for split in reversed(list(splits)):
            for surplus in totals:
                while actual[surplus] > totals[surplus] and result[split][surplus]:
                    deficit = next(k for k in totals if actual[k] < totals[k])
                    result[split][surplus] -= 1
                    result[split][deficit] += 1
                    actual[surplus] -= 1
                    actual[deficit] += 1
    return result


def task_slots(recipe, seed, splits):
    result = []
    split_topics = topic_quotas(recipe, splits)
    for split, count in splits.items():
        topics = split_topics[split].copy()
        tasks = quota(recipe.lyrics.task_weights, count)
        explicit = tasks.get("request_song", 0) + tasks.get("continue_song", 0)
        if explicit > topics.get("daily", 0):
            raise AdapterError("invalid_singing_quota", "Explicit singing tasks must fit daily slots")
        entries = []
        for task in ("request_song", "continue_song"):
            entries += [("daily", task)] * tasks.get(task, 0)
        for topic, n in topics.items():
            entries += [(topic, "contextual")] * (n - (explicit if topic == "daily" else 0))
        # Deterministic ordering preserves exact quotas and mixes the task types.
        entries.sort(key=lambda x: x)  # stable input for digest ordering
        entries = sorted(enumerate(entries), key=lambda x: digest([seed, split, x]))
        for i, (_, (topic, task)) in enumerate(entries):
            result.append({"slot_id": f"{split}:{i:06}", "split": split, "topic": topic,
                           "scene": recipe.scenes[i % len(recipe.scenes)],
                           "turns": recipe.turns[i % len(recipe.turns)], "kind": "synthetic",
                           "singing_task": task})
    return result


def pairs(lines):
    index = {(line["version_id"], line["line_number"]): line for line in lines}
    return [(a, index[(a["version_id"], a["line_number"] + 1)]) for a in lines
            if (a["version_id"], a["line_number"] + 1) in index]


def training_usage(previous):
    return Counter(r["text_key"] for row in previous for r in row["candidate"].get("resources", [])
                   if r.get("kind") == "lyrics")


def training_material(previous):
    rows = [r for r in previous if r["split"] == "train"]
    ids = {r["id"] for row in rows for r in row["candidate"].get("resources", [])}
    seen_pairs = []
    for row in rows:
        for pair in row["candidate"].get("singing_task", {}).get("continuations", []):
            ids.add(pair["prompt_line"]["id"])
            seen_pairs.append((pair["prompt_line"]["id"], pair["answer_line_id"]))
    return ids, sorted(set(seen_pairs))


def assign_training_songs(slots, library, recipe, seed):
    if not recipe.lyrics.enabled:
        return
    explicit = [s for s in slots if s["split"] == "train" and s.get("singing_task") != "contextual"
                and s.get("singing_task") is not None]
    songs = sorted(library["songs"], key=lambda s: digest([seed, s["version_id"]]))
    if recipe.lyrics.require_all_songs_in_train and len(explicit) < len(songs):
        raise AdapterError("insufficient_singing_tasks", "Need one explicit training task per song")
    for i, slot in enumerate(explicit):
        available = songs if recipe.lyrics.split_policy == "shared" else [
            s for s in songs if s["split"] == "train"]
        if not available:
            raise AdapterError("insufficient_lyrics", "No training songs available")
        slot["song_version_id"] = available[i % len(available)]["version_id"]


def plan_lyrics(slots, library, recipe, previous, key, split):
    lines = library["lines"]
    seen, seen_pairs = training_material(previous)
    if recipe.lyrics.split_policy == "shared":
        allowed = lines if split == "train" else [line for line in lines if line["id"] in seen]
    else:
        allowed = [line for line in lines if line["split"] == split]
    usage = training_usage(previous)
    usable = [line for line in allowed if usage[line["text_key"]] < recipe.lyrics.max_line_uses]
    usable.sort(key=lambda line: digest([key, line["id"]]))
    by_id = {line["id"]: line for line in lines}
    priority = {}
    all_pairs = pairs(lines)
    for slot in slots:
        task = slot.get("singing_task", "contextual")
        if task == "contextual":
            continue
        versions = sorted({line["version_id"] for line in usable},
                          key=lambda v: digest([key, slot["slot_id"], v]))
        version = slot.get("song_version_id") or (versions[0] if versions else None)
        slot["song_version_id"] = version
        song_lines = [line for line in usable if line["version_id"] == version]
        if not song_lines:
            raise AdapterError("insufficient_lyrics", "No usable requested-song lines")
        slot["song_title"] = song_lines[0]["title"]
        if task == "request_song":
            for line in song_lines[:max(8, slot["turns"])]:
                priority[line["id"]] = line
        else:
            choices = [(a, b) for a, b in all_pairs
                       if b["version_id"] == version and b in song_lines]
            if split != "train" and recipe.lyrics.split_policy == "shared":
                choices = [(by_id[a], by_id[b]) for a, b in seen_pairs
                           if by_id[b] in song_lines and by_id[b]["version_id"] == version]
                if len(choices) < slot["turns"]:
                    choices = [(by_id[a], by_id[b]) for a, b in seen_pairs if by_id[b] in usable]
            eligible = Counter(pair[1]["version_id"] for pair in choices)
            enough = [v for v, n in eligible.items() if n >= slot["turns"]]
            if enough:
                chosen = min(enough, key=lambda v: digest([key, slot["slot_id"], v]))
                choices = [pair for pair in choices if pair[1]["version_id"] == chosen]
            choices.sort(key=lambda pair: digest([key, slot["slot_id"], pair[1]["id"]]))
            if len(choices) < slot["turns"]:
                raise AdapterError("insufficient_continuations", "Need source-adjacent training-seen pairs")
            selected = choices[:slot["turns"]]
            slot["song_version_id"] = selected[0][1]["version_id"]
            slot["song_title"] = selected[0][1]["title"]
            # Keep all turns of a continuation task in one song.
            selected = [p for p in choices if p[1]["version_id"] == slot["song_version_id"]][:slot["turns"]]
            if len(selected) < slot["turns"]:
                raise AdapterError("insufficient_continuations", "Need enough adjacent pairs from one song")
            slot["continuations"] = [
                {"assistant_turn": i, "prompt_line": a, "answer_line_id": b["id"]}
                for i, (a, b) in enumerate(selected)
            ]
            priority.update({line["id"]: line for pair in selected for line in pair})
    # Explicit targets are never lost by truncating the optional selection pool.
    priority.update({line["id"]: line for line in usable[:100]})
    return priority


def singing_errors(messages, resources, task, lyrics, policy, split):
    if not policy.enabled:
        return []
    errors = []
    answers = [m for m in messages if m["role"] == "assistant"]
    users = [m["content"] for m in messages if m["role"] == "user"]
    if len(resources) != len(answers):
        errors.append("missing_lyric")
    for i, r in enumerate(resources):
        if r.get("kind") != "lyrics":
            errors.append("invalid_lyric_resource_kind")
        line = lyrics.get(r.get("id"))
        if not line or any(r.get(k) != line.get(k) for k in
                           ("version_id", "text", "line_number", "start", "end", "text_key")):
            errors.append("invalid_lyric_source")
        if policy.split_policy == "grouped" and r.get("split") != split:
            errors.append("cross_split_lyric")
        if policy.split_policy == "shared" and r.get("scope") != "shared":
            errors.append("missing_shared_lyric_scope")
        if i < len(answers) and not answers[i]["content"].endswith(policy.suffix + r["text"]):
            errors.append("invalid_lyric_suffix")
        if i < len(answers) and sum(line.strip().startswith("♪") for line in answers[i]["content"].splitlines()) != 1:
            errors.append("invalid_singing_line_count")
        if task.get("type") in {"request_song", "continue_song"} and r["version_id"] != task["song_version_id"]:
            errors.append("wrong_requested_song")
    if task.get("type") == "request_song" and (not users or task.get("title", "") not in users[0]):
        errors.append("missing_requested_song_title")
    if task.get("type") == "continue_song":
        continuations = task.get("continuations", [])
        if (len(continuations) != len(answers)
                or {p["assistant_turn"] for p in continuations} != set(range(len(answers)))):
            errors.append("missing_continuation")
        for pair in continuations:
            i, a = pair["assistant_turn"], pair["prompt_line"]
            b = lyrics.get(pair["answer_line_id"])
            if (not b or a["id"] not in lyrics or lyrics[a["id"]] != a
                    or i < 0 or i >= len(users) or a["text"] not in users[i] or i >= len(resources)
                    or resources[i]["id"] != b["id"] or a["version_id"] != b["version_id"]
                    or a["line_number"] + 1 != b["line_number"]):
                errors.append("invalid_continuation")
    return sorted(set(errors))


def behavior_report(records, recipe, markers):
    resources = [r for row in records for r in row.get("resources", []) if r.get("kind") == "lyrics"]
    turns = sum(sum(m["role"] == "assistant" for m in row["messages"]) for row in records)
    marker_counts = Counter(use["marker_id"] for row in records
                            for a in row.get("persona_annotations", []) for use in a["markers"])
    self_count = sum(len(row.get("persona_annotations", [])) for row in records)
    used_turns = sum(bool(a["markers"]) for row in records for a in row.get("persona_annotations", []))
    train_songs = Counter(r["version_id"] for row in records if row["split"] == "train"
                          for r in row.get("resources", []) if r.get("kind") == "lyrics")
    titles = {r["version_id"]: r["title"] for r in resources}
    body_answers = [
        m["content"].rsplit(recipe.lyrics.suffix, 1)[0] if recipe.lyrics.enabled else m["content"]
        for row in records for m in row["messages"] if m["role"] == "assistant"
    ]
    self_mentions = sum(unquoted(text).count(recipe.persona.self_reference) for text in body_answers) \
        if recipe.persona.enabled else 0
    two_markers = sum(len({use["marker_id"] for use in a["markers"]}) >= 2
                      for row in records for a in row.get("persona_annotations", []))
    distinctive = sum(a.get("distinctive_marker_id") in {use["marker_id"] for use in a["markers"]}
                      for row in records for a in row.get("persona_annotations", []))
    return {"intensity": recipe.persona.intensity, "assistant_turns": turns,
            "two_marker_turns": two_markers, "distinctive_expression_turns": distinctive,
            "two_marker_coverage": two_markers / turns if turns else 0,
            "distinctive_expression_coverage": distinctive / turns if turns else 0,
            "persona_enabled": recipe.persona.enabled, "singing_enabled": recipe.lyrics.enabled,
            "self_reference_turns": self_count, "self_reference_mentions": self_mentions,
            "extra_marker_turns": used_turns, "lyric_turns": len(resources),
            "training_song_coverage": [
                {"version_id": version, "title": titles[version], "assistant_uses": uses}
                for version, uses in sorted(train_songs.items(), key=lambda item: titles[item[0]])
            ],
            "markers": [{"id": marker["id"], "behavior": marker["behavior"],
                         "uses": marker_counts[marker["id"]], "frequency_basis": marker["frequency"]}
                        for marker in markers],
            "self_reference_coverage": self_count / turns if turns else 0,
            "extra_marker_coverage": used_turns / turns if turns else 0,
            "lyric_coverage": len(resources) / turns if turns else 0,
            "marker_counts": dict(marker_counts), "marker_pool_size": len(markers),
            "lyric_text_uses": dict(Counter(r["text_key"] for r in resources)),
            "training_song_uses": dict(train_songs),
            "training_songs": len(train_songs),
            "tasks_by_split": {s: dict(Counter(row.get("singing_task", {}).get("type", "contextual")
                                              for row in records if row["split"] == s))
                               for s in ("train", "validation", "test")},
            "evaluation_scope": "training-seen lyrics, independent dialogue contexts"
            if recipe.lyrics.split_policy == "shared" else "song-group isolation"}
