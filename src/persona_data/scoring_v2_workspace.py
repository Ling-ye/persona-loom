"""Offline review preparation, immutable provenance, human records and consent preview."""
from __future__ import annotations

import hashlib
import json
import random
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .scoring_v2 import RUBRIC, VERSION, WEIGHTS, GradeBatch, body_of
from .workspace_paths import archived_reference, history_path


def read(path):
    return json.loads(archived_reference(path).read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(archived_reference(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def frozen(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Refuse overwriting frozen artifact: {path}")
    else:
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def answer_payload(row):
    return {"body": body_of(row["response"]),
            "history": [{"role": m["role"], "content": body_of(m["content"]) if m["role"] == "assistant" else m["content"]}
                        for m in row["history"] if m["role"] in ("user", "assistant")]}


class Workspace:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.old = history_path(self.root, "persona-experience-v4-c611a8a")
        self.path = history_path(self.root, "persona-scoring-v2")
        self.db = self.path / "Isekaijoucho-scoring-v2.sqlite"

    def connect(self):
        con = sqlite3.connect(self.db)
        con.row_factory = sqlite3.Row
        return con

    def archive(self, files):
        with self.connect() as con:
            for path in files:
                path = Path(path)
                con.execute("INSERT OR IGNORE INTO v2_artifacts VALUES(?,?,?,?)",
                            (str(path.relative_to(self.path)), sha(path), datetime.now(timezone.utc).isoformat(), path.read_text(encoding="utf-8-sig")))
            assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"

    def verify_sources(self):
        manifest = read(self.path / "sources.json")
        for path, expected in manifest["hashes"].items():
            if sha(path) != expected:
                raise ValueError(f"Frozen source changed: {path}")
        latest = read(history_path(self.root, "current_model.json"))
        if latest["version"] != "v8":
            raise ValueError("This evaluation does not promote or replace v8")

    def initialize(self):
        if (self.path / "materials.json").exists():
            self.verify_sources()
            return self.status()
        self.path.mkdir(parents=True, exist_ok=True)
        old_eval = self.old / "evaluation"
        required = [self.old / "full-evaluation.json", self.old / "comparison.html",
                    self.old / "full-data/Isekaijoucho-experience-v4.sqlite", old_eval / "protocol.json",
                    old_eval / "human-review-10/human-choices.json", old_eval / "human-review-10/preview.json",
                    history_path(self.root, "current_model.json"), self.old / "source/Isekaijoucho.sqlite",
                    history_path(self.root, "persona-v8-500/catalog.json")]
        required += sorted((old_eval / "runs").glob("*/responses.jsonl"))
        required += sorted((old_eval / "fact-scores-v2").glob("*/ratings.json"))
        required += sorted((old_eval / "paired-scores").glob("*/*.json"))
        required += sorted((old_eval / "paired-scores").glob("*/private/orientation.json"))
        for name in ("dev-empty.json", "dev-short.json", "holdout-empty.json", "holdout-short.json"):
            required.append(old_eval / name)
        snapshot = {str(file): sha(file) for file in required}
        frozen(self.path / "sources.json", {"old_results_preserved": True, "hashes": snapshot})
        if not self.db.exists():
            with sqlite3.connect(f"file:{self.old}/full-data/Isekaijoucho-experience-v4.sqlite?mode=ro", uri=True) as src, sqlite3.connect(self.db) as dst:
                src.backup(dst)
        with self.connect() as con:
            con.executescript("""
                CREATE TABLE IF NOT EXISTS v2_artifacts(name TEXT,sha256 TEXT,recorded_at TEXT,payload TEXT,PRIMARY KEY(name,sha256));
                CREATE TABLE IF NOT EXISTS v2_human_labels(pair_id TEXT PRIMARY KEY,choice TEXT,winner TEXT,both_bad INTEGER,payload TEXT);
                CREATE TABLE IF NOT EXISTS v2_auto_ratings(pair_id TEXT,display_order INTEGER,sha256 TEXT,payload TEXT,PRIMARY KEY(pair_id,display_order,sha256));
                CREATE TABLE IF NOT EXISTS v2_tasks(task_id TEXT PRIMARY KEY,status TEXT,payload TEXT);
            """)
        raw, facts = {}, {}
        for model in ("v8", "checkpoint-50", "checkpoint-100"):
            for condition in ("empty", "short"):
                key = f"{model}-dev-{condition}"
                raw[model, condition] = {r["id"]: r for r in self.rows(old_eval / f"runs/{key}/responses.jsonl")}
                facts[model, condition] = {r["id"]: r for r in read(old_eval / f"fact-scores-v2/{key}/ratings.json")["ratings"]}
        cases = read(old_eval / "dev-empty.json")
        if len(cases) != 32:
            raise ValueError("Need the existing thirty-two development scenes")
        quotas = {"development": [3, 2, 1, 1, 1], "validation": [6, 3, 5, 1, 1]}
        categories = ["daily_single", "works_single", "three_turn", "identity_single", "boundary_single"]
        rng = random.Random(20261013)
        selected = {key: [] for key in quotas}
        for category, dev_count, val_count in zip(categories, quotas["development"], quotas["validation"]):
            pool = sorted((c for c in cases if c["category"] == category), key=lambda c: c["id"])
            rng.shuffle(pool)
            if len(pool) < dev_count + val_count:
                raise ValueError("Insufficient distinct real scenes; do not fabricate pairs")
            selected["development"] += pool[:dev_count]
            selected["validation"] += pool[dev_count:dev_count + val_count]
        materials, public, mapping = [], [], []
        display_sides = ["left"] * 12 + ["right"] * 12
        rng.shuffle(display_sides)
        number = 0
        for phase, scenes in selected.items():
            rng.shuffle(scenes)
            for local_index, case in enumerate(scenes):
                number += 1
                designated = local_index < (4 if phase == "development" else 8)
                candidates = [("checkpoint-50", "checkpoint-100", "short"), ("v8", "checkpoint-100", "short"),
                              ("checkpoint-50", "checkpoint-100", "empty")]
                if designated:
                    candidates = candidates[local_index % 2:] + candidates[:local_index % 2]
                else:
                    candidates = [("v8", "checkpoint-100", "empty")]
                pair = None
                for left, right, condition in candidates:
                    ids = [key for key in raw[left, condition] if raw[left, condition][key]["case_id"] == case["id"]]
                    response_id = max(ids, key=lambda key: raw[left, condition][key]["turn"])
                    if not designated or (facts[left, condition][response_id]["actual_body_self_reference"] and facts[right, condition][response_id]["actual_body_self_reference"]):
                        pair = (left, right, condition, response_id)
                        break
                if pair is None:
                    raise ValueError("Not enough real pairs where both self-reference")
                left, right, condition, response_id = pair
                row = {"id": f"human-{number:02d}", "phase": phase, "number": number, "case_id": case["id"],
                       "scene_id": case["scene_id"], "category": case["category"], "designated_same_name": designated,
                       "condition": condition, "question": case["users"][-1], "models": {"left": left, "right": right}}
                for side, model in (("left", left), ("right", right)):
                    row[side] = {**answer_payload(raw[model, condition][response_id]), "source_response": raw[model, condition][response_id],
                                 "fact": facts[model, condition][response_id]}
                materials.append(row)
                side_a = display_sides[number - 1]
                side_b = "right" if side_a == "left" else "left"
                public.append({"number": number, "question": row["question"], "A": row[side_a]["body"], "B": row[side_b]["body"],
                               "history_A": row[side_a]["history"][:-1], "history_B": row[side_b]["history"][:-1]})
                mapping.append({"number": number, "id": row["id"], "phase": phase, "A": side_a, "B": side_b})
        dev_scenes = {r["scene_id"] for r in materials if r["phase"] == "development"}
        val_scenes = {r["scene_id"] for r in materials if r["phase"] == "validation"}
        if dev_scenes & val_scenes or len(dev_scenes) != 8 or len(val_scenes) != 16:
            raise ValueError("Calibration scene leakage")
        final_cases = {c["id"]: c for c in read(old_eval / "holdout-empty.json")}
        for key, phase, seed in (("empty", "holdout", 42), ("short", "holdout", 42),
                                 ("empty-42", "sampled", 42), ("empty-43", "sampled", 43), ("empty-44", "sampled", 44)):
            folder = old_eval / f"paired-scores/frozen_candidate-{phase}-{key}"
            packet = read(folder / "pair-packets.json")
            orient = read(folder / "private/orientation.json")["mapping"]
            run_raw, run_facts = {}, {}
            for side, alias in (("left", "v8"), ("right", "frozen_candidate")):
                run = f"{alias}-{phase}-{key}"
                run_raw[side] = {r["id"]: r for r in self.rows(old_eval / f"runs/{run}/responses.jsonl")}
                run_facts[side] = {r["id"]: r for r in read(old_eval / f"fact-scores-v2/{run}/ratings.json")["ratings"]}
            for pair in packet["packets"]:
                response_id = pair["id"]
                case_id = run_raw["left"][response_id]["case_id"]
                case = final_cases[case_id]
                row = {"id": f"{phase}-{key}-{response_id}", "phase": "final", "suite": phase, "condition": key, "seed": seed,
                       "case_id": case_id, "scene_id": case["scene_id"], "category": case["category"], "question": pair["user"],
                       "models": {"left": "v8", "right": "checkpoint-100"}}
                for side in ("left", "right"):
                    original_side = next(k for k, v in orient[response_id].items() if v == side)
                    payload = answer_payload(run_raw[side][response_id])
                    if payload["body"] != pair[original_side]["response"]:
                        raise ValueError("Preserve the original lyric-stripped body")
                    row[side] = {**payload, "source_response": run_raw[side][response_id], "fact": run_facts[side][response_id]}
                materials.append(row)
        if sum(r["phase"] == "final" for r in materials) != 200:
            raise ValueError("Exactly two hundred final pairs required")
        frozen(self.path / "materials.json", {"version": VERSION, "pairs": materials})
        frozen(self.path / "human/preview.json", {"lyrics_removed": True, "bodies_rewritten": False, "items": public})
        frozen(self.path / "human/private-orientation.json", {"mapping": mapping})
        frozen(self.path / "selection-audit.json", {"seed": 20261013, "development": 8, "validation": 16,
                "distinct_scenes": 24, "scene_overlap": [], "same_name_designated_development": 4, "same_name_designated_validation": 8,
                "category_quotas": quotas, "categories": categories, "source_answers_regenerated": False})
        self.verify_sources()
        self.archive([self.path / name for name in ("sources.json", "materials.json", "human/preview.json", "human/private-orientation.json", "selection-audit.json")])
        return self.status()

    @staticmethod
    def rows(path):
        return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]

    def batch(self, start=1):
        if start not in (1, 7, 13, 19):
            raise ValueError("Four six-pair batches start at 1,7,13,19")
        return [r for r in read(self.path / "human/preview.json")["items"] if start <= r["number"] < start + 6]

    def labels(self, phase):
        pairs = [p for p in read(self.path / "materials.json")["pairs"] if p["phase"] == phase]
        with self.connect() as con:
            byid = {r["pair_id"]: json.loads(r["payload"]) for r in con.execute("SELECT * FROM v2_human_labels")}
        return {p["id"]: byid[p["id"]] for p in pairs if p["id"] in byid}

    def record_labels(self, start, choices):
        self.batch(start)
        self.verify_sources()
        normalized = choices.upper().replace("都不喜欢", "D").replace("相当", "T")
        normalized = re.sub(r"[\d\s,，、;；.。]", "", normalized)
        if len(normalized) != 6 or any(c not in "ABTD" for c in normalized):
            raise ValueError("Submit six choices: A/B/T(相当)/D(都不喜欢)")
        mapping = {r["number"]: r for r in read(self.path / "human/private-orientation.json")["mapping"]}
        for number, choice in zip(range(start, start + 6), normalized):
            m = mapping[number]
            if m["phase"] == "validation" and not (self.path / "protocol.json").exists():
                self.freeze_protocol()
            winner_ = m[choice] if choice in "AB" else "tie"
            value = {"id": m["id"], "number": number, "phase": m["phase"], "choice": choice, "winner": winner_,
                     "both_unsatisfactory": choice == "D", "reviewer_kind": "actual_user", "human_verified": True,
                     "verbatim_batch_answer": choices, "preview_sha256": sha(self.path / "human/preview.json")}
            with self.connect() as con:
                existing = con.execute("SELECT payload FROM v2_human_labels WHERE pair_id=?", (m["id"],)).fetchone()
                if existing and json.loads(existing[0]) != value:
                    raise ValueError("Cannot silently change a recorded/frozen human label")
                con.execute("INSERT OR IGNORE INTO v2_human_labels VALUES(?,?,?,?,?)",
                            (m["id"], choice, winner_, choice == "D", json.dumps(value, ensure_ascii=False)))
            if len(self.labels("development")) == 8 and not (self.path / "protocol.json").exists():
                self.freeze_protocol()
        self.export_labels()
        return self.status()

    def export_labels(self):
        for phase in ("development", "validation"):
            value = {"phase": phase, "labels": self.labels(phase), "reviewer_kind": "actual_user"}
            path = self.path / f"human/{phase}-labels.json"
            path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            self.archive([path])

    def freeze_protocol(self):
        from .scoring_v2_report import prepare_evidence

        prepare_evidence(self)
        labels = self.labels("development")
        if len(labels) != 8:
            raise ValueError("Eight development human choices needed before prompt freeze")
        examples = []
        public = read(self.path / "human/preview.json")["items"]
        for number in (1, 2, 4, 7):
            item = next(r for r in public if r["number"] == number)
            label = labels[f"human-{number:02d}"]
            examples.append({"question": item["question"], "A": item["A"], "B": item["B"],
                             "history_A": item["history_A"], "history_B": item["history_B"],
                             "actual_user_preference": label["choice"], "user_reason": None})
        profile = {"character": "ヰ世界情緒", "self_aliases": ["ヰヰ"], "role_features_first": True,
                   "voice": "亲近、温和、创作与自我表达；少量贴切的视觉/身体比喻，不强行诗化，不泛泛训导。",
                   "each_reply_self_reference": True, "each_reply_personal_experience_expression": True,
                   "examples": examples, "examples_do_not_certify_facts": True}
        frozen(self.path / "profile.json", profile)
        code_paths = [Path(__file__).with_name(name) for name in ("scoring_v2.py", "scoring_v2_workspace.py", "scoring_v2_runner.py", "scoring_v2_report.py", "scoring_v2_cli.py", "generator.py", "models.py", "free_singing_metrics.py")]
        code = {str(path): sha(path) for path in code_paths}
        protocol = {"version": VERSION, "frozen": True, "weights": WEIGHTS, "tie_margin": 5,
                    "judge_model": "gpt-6.1-sol", "reasoning_effort": "xhigh", "fallback_allowed": False,
                    "rubric": RUBRIC, "schema": GradeBatch.model_json_schema(), "code_sha256": code,
                    "evidence_sha256": sha(self.path / "evidence.json"), "profile_sha256": sha(self.path / "profile.json"), "materials_sha256": sha(self.path / "materials.json"),
                    "human_development_choices_sha256": digest(labels), "validation_gold_in_prompt": False,
                    "example_pair_ids": ["human-01", "human-02", "human-04", "human-07"],
                    "historical_ten_choices_usage": "standard_development_only_not_independent_validation_or_fewshot",
                    "validation_pairs": 16, "same_name_validation_pairs": 8,
                    "thresholds": {"human_matches": 14, "same_name_matches": 7, "order_consistent": 15},
                    "final_pairs": 200, "display_orders_per_pair": 2, "retries_same_input_max": 2,
                    "maximum_parallel_requests": 8, "case_generation": "reuse_original_only", "promote_model": False}
        frozen(self.path / "protocol.json", protocol)
        self.archive([self.path / "profile.json", self.path / "protocol.json"])

    def verify_protocol(self):
        self.verify_sources()
        p = read(self.path / "protocol.json")
        if p["version"] != VERSION or p["rubric"] != RUBRIC or p["weights"] != WEIGHTS:
            raise ValueError("Frozen rubric changed; use a new protocol and new validation")
        for path, expected in p["code_sha256"].items():
            if sha(path) != expected:
                raise ValueError(f"Evaluator implementation changed after freeze: {path}")
        if p["profile_sha256"] != sha(self.path / "profile.json") or p["materials_sha256"] != sha(self.path / "materials.json"):
            raise ValueError("Frozen profile or materials changed")
        if p["evidence_sha256"] != sha(self.path / "evidence.json"):
            raise ValueError("Frozen original-evidence bindings changed")
        for path, expected in read(self.path / "evidence.json")["source_sha256"].items():
            if sha(path) != expected:
                raise ValueError("Evidence source file changed")
        return p

    def requests(self, phase):
        self.verify_protocol()
        pairs = [p for p in read(self.path / "materials.json")["pairs"] if p["phase"] == phase]
        if phase not in ("validation", "final"):
            raise ValueError("Only one independent validation and the final replay are graded")
        profile = read(self.path / "profile.json")
        requests = []
        for order in (0, 1):
            for start in range(0, len(pairs), 4):
                items = []
                for p in pairs[start:start + 4]:
                    sides = ("left", "right") if order == 0 else ("right", "left")
                    items.append({"id": p["id"], "question": p["question"],
                                  **{side: {k: p[canonical][k] for k in ("body", "history")}
                                     for side, canonical in zip(("A", "B"), sides)}})
                payload = {"user_profile": profile, "pairs": items}
                requests.append({"id": f"{phase}-order{order}-batch{start:03d}", "phase": phase, "order": order,
                                 "pairs": items, "prompt": RUBRIC + "\n" + json.dumps(payload, ensure_ascii=False)})
        return requests

    def preview_external(self):
        requests = self.requests("validation") + self.requests("final")
        value = {"version": VERSION, "protocol_sha256": sha(self.path / "protocol.json"),
                 "profile_sha256": sha(self.path / "profile.json"), "judge_model": "gpt-6.1-sol", "reasoning_effort": "xhigh",
                 "validation_pair_count": 16, "final_pair_count": 200, "final_requires_validation_pass": True,
                 "pair_rating_count": 432, "request_count": len(requests), "maximum_same_input_retries": 2,
                 "pair_body_appearances": sum(len(r["pairs"]) * 2 for r in requests),
                 "fewshot_answer_appearances": len(requests) * 8,
                 "own_history_included": True, "human_validation_labels_included": False,
                 "notes": ["Same original answers; no inference or training.", "Examples and own histories repeat across requests.",
                           "Invalid schema/span outputs are archived; at most two unchanged-input retries.", "Failed validation blocks all final requests."],
                 "schema": GradeBatch.model_json_schema(), "requests": requests}
        frozen(self.path / "external-review-preview.json", value)
        self.archive([self.path / "external-review-preview.json"])
        return {key: val for key, val in value.items() if key not in ("requests", "schema")}

    def status(self):
        if not self.db.exists():
            return {"status": "not_prepared"}
        with self.connect() as con:
            counts = {"development": 0, "validation": 0}
            for row in con.execute("SELECT payload FROM v2_human_labels"):
                counts[json.loads(row[0])["phase"]] += 1
            rating_count = con.execute("SELECT count(*) FROM v2_auto_ratings").fetchone()[0]
        gate_path = self.path / "calibration-gate.json"
        return {"status": "awaiting_actual_human_choices" if sum(counts.values()) < 24 else "human_labels_complete",
                "human_labels": counts, "protocol_frozen": (self.path / "protocol.json").exists(),
                "new_external_consent": (self.path / "consent.json").exists(), "auto_ratings": rating_count,
                "calibration_gate": read(gate_path) if gate_path.exists() else None,
                "next_batch_start": (sum(counts.values()) // 6) * 6 + 1 if sum(counts.values()) < 24 else None,
                "latest_model": "v8", "new_training": False}
