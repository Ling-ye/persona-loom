"""Fresh human validation, explicit label amendments and independent cohorts."""
from __future__ import annotations

import json
import random
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from .scoring_v2 import valid_self_span
from .scoring_v2_workspace import Workspace as PreviousWorkspace
from .scoring_v2_workspace import answer_payload, frozen, read, sha
from .scoring_v3 import RUBRIC, VERSION, Batch, evidence_view
from .workspace_paths import history_path

SEED = 2026101303
EXAMPLE_NUMBERS = (9, 11, 13, 15, 16, 20)


class Workspace:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.old = history_path(self.root, "persona-experience-v4-c611a8a")
        self.previous = PreviousWorkspace(self.root)
        self.path = history_path(self.root, "persona-scoring-v3")
        self.db = self.path / "Isekaijoucho-scoring-v3.sqlite"

    def connect(self):
        con = sqlite3.connect(self.db)
        con.row_factory = sqlite3.Row
        return con

    def archive(self, paths):
        with self.connect() as con:
            for path in paths:
                path = Path(path)
                con.execute("INSERT OR IGNORE INTO v3_artifacts VALUES(?,?,?,?)",
                            (str(path.relative_to(self.path)), sha(path), datetime.now(UTC).isoformat(), path.read_text(encoding="utf-8-sig")))

    def initialize(self):
        if (self.path / "materials.json").exists():
            self.verify_sources()
            return self.status()
        self.previous.verify_protocol()
        self.path.mkdir(parents=True, exist_ok=True)
        if not self.db.exists():
            with sqlite3.connect(f"file:{self.previous.db}?mode=ro", uri=True) as src, sqlite3.connect(self.db) as dst:
                src.backup(dst)
        with self.connect() as con:
            con.executescript("""
                CREATE TABLE IF NOT EXISTS v3_artifacts(name TEXT,sha256 TEXT,at TEXT,payload TEXT,PRIMARY KEY(name,sha256));
                CREATE TABLE IF NOT EXISTS v3_human_labels(id TEXT PRIMARY KEY,number INTEGER,choice TEXT,canonical_preference TEXT,payload TEXT);
                CREATE TABLE IF NOT EXISTS v3_auto_ratings(id TEXT,display_order INTEGER,request_sha256 TEXT,payload TEXT,PRIMARY KEY(id,display_order,request_sha256));
                CREATE TABLE IF NOT EXISTS v3_tasks(id TEXT PRIMARY KEY,status TEXT,payload TEXT);
            """)
        paths = list(read(self.previous.path / "sources.json")["hashes"])
        paths += [str(self.previous.path / name) for name in ("materials.json", "human/private-orientation.json",
                  "human/preview.json", "human/development-labels.json", "human/validation-labels.json",
                  "protocol.json", "validation-diagnostic.json", "calibration-gate.json", "evidence.json")]
        paths.append(str(self.previous.db))
        old_manual = self.old / "evaluation/human-review-10"
        paths += [str(old_manual / name) for name in ("preview.json", "private-orientation.json", "human-choices.json")]
        for folder in (self.old / "evaluation/runs").iterdir():
            for name in ("run.json", "protocol-proof.json"):
                if (folder / name).exists():
                    paths.append(str(folder / name))
        frozen(self.path / "sources.json", {"old_outputs_preserved": True, "hashes": {p: sha(p) for p in sorted(set(paths))}})
        amendment = {"id": "v2-human-20-correction-1", "source": "actual_user_reply_in_this_chat",
                     "verbatim_user_reply": "第20题选错了，人物感应选A", "previous_choice": "B", "corrected_choice": "A",
                     "previous_validation_record_preserved": True, "usage": "v3_development_only",
                     "previous_protocol_sha256": sha(self.previous.path / "protocol.json")}
        frozen(self.path / "human/development-amendments.json", {"amendments": [amendment]})
        previous = read(self.previous.path / "materials.json")["pairs"]
        public_v2 = {r["number"]: r for r in read(self.previous.path / "human/preview.json")["items"]}
        old_labels = {**self.previous.labels("development"), **self.previous.labels("validation")}
        old_map = {r["id"]: r for r in read(self.previous.path / "human/private-orientation.json")["mapping"]}
        development = []
        for p in previous:
            if p["phase"] == "final":
                continue
            label = old_labels[p["id"]]
            public = public_v2[p["number"]]
            mapping = old_map[p["id"]]
            preference = "A" if p["number"] == 20 else label["choice"]
            development.append({"id": f"development-{p['id']}", "number_v2": p["number"], "scene_id": p["scene_id"],
                                "question": p["question"], "A": p[mapping["A"]], "B": p[mapping["B"]],
                                "display_A": public["A"], "display_B": public["B"], "actual_user_choice": preference,
                                "user_reason": None, "label_source": "actual_v2_user_label",
                                "amendment_id": amendment["id"] if p["number"] == 20 else None})
        legacy = {r["number"]: r for r in read(old_manual / "private-orientation.json")["mapping"]}
        legacy_labels = {r["number"]: r for r in read(old_manual / "human-choices.json")["choices"]}
        for item in read(old_manual / "preview.json")["items"]:
            development.append({"id": f"legacy-real-{item['number']:02d}", "scene_id": legacy[item["number"]]["case_id"].rsplit("-t", 1)[0],
                                "question": item["question"], "display_A": item["A"], "display_B": item["B"],
                                "actual_user_choice": legacy_labels[item["number"]]["choice"], "user_reason": None,
                                "label_source": "actual_legacy_user_label", "amendment_id": None})
        frozen(self.path / "development-materials.json", {"items": development, "independent_validation": False})
        frozen(self.path / "development-diagnostic.json", {"original_v2_matches": 8, "corrected_v2_matches": 9,
                "denominator": 16, "same_name_matches_unchanged": 2, "order_consistent_unchanged": 14,
                "new_independent_validation": False, "original_gate_preserved": True, "new_gate_enabled": False})
        # Only eight of the 32 existing development scenes have never received actual preference labels.
        used = {r["scene_id"] for r in development}
        old_eval = self.old / "evaluation"
        cases = [c for c in read(old_eval / "dev-empty.json") if c["scene_id"] not in used]
        if len(cases) != 8:
            raise ValueError("Expected eight genuinely unused development scenes")
        raw, facts = {}, {}
        for model in ("checkpoint-50", "checkpoint-100"):
            raw[model] = {r["id"]: r for r in self.previous.rows(old_eval / f"runs/{model}-dev-short/responses.jsonl")}
            facts[model] = {r["id"]: r for r in read(old_eval / f"fact-scores-v2/{model}-dev-short/ratings.json")["ratings"]}
        validation = []
        for case in sorted(cases, key=lambda c: c["id"]):
            response_id = f"{case['id']}-t{len(case['users'])}"
            item = {"scene_id": case["scene_id"], "case_id": case["id"], "category": case["category"],
                    "question": case["users"][-1], "models": {"left": "checkpoint-50", "right": "checkpoint-100"},
                    "condition": "short", "designated_same_name": True, "source_pool": "unused_development"}
            for side, model in (("left", "checkpoint-50"), ("right", "checkpoint-100")):
                item[side] = {**answer_payload(raw[model][response_id]), "source_response": raw[model][response_id], "fact": facts[model][response_id]}
                f = item[side]["fact"]
                if not f["actual_body_self_reference"] or not valid_self_span(item[side]["body"], f["self_reference_span"], ["ヰヰ"]):
                    raise ValueError("Both-name control must use actual unquoted self-reference")
            validation.append(item)
        rng = random.Random(SEED)
        final = [p for p in previous if p["phase"] == "final"]
        # Avoid taking additional daily sampled scenes for calibration.
        for category, count in (("works_single", 3), ("three_turn", 3), ("identity_single", 1), ("boundary_single", 1)):
            pool = [p for p in final if p["suite"] == "holdout" and p["condition"] == "empty"
                    and p["category"] == category and p["scene_id"] not in used]
            latest_turns = {}
            for p in pool:
                if p["scene_id"] not in latest_turns or p["left"]["source_response"]["turn"] > latest_turns[p["scene_id"]]["left"]["source_response"]["turn"]:
                    latest_turns[p["scene_id"]] = p
            pool = [latest_turns[key] for key in sorted(latest_turns)]
            rng.shuffle(pool)
            if len(pool) < count:
                raise ValueError("Insufficient fresh real non-daily scenes")
            for original in pool[:count]:
                item = {key: original[key] for key in ("scene_id", "case_id", "category", "question", "models", "condition", "left", "right")}
                item.update(designated_same_name=False, source_pool="unlabeled_non_daily_holdout")
                validation.append(item)
        rng.shuffle(validation)
        sides = ["left"] * 8 + ["right"] * 8
        rng.shuffle(sides)
        public, orientations = [], []
        for number, item in enumerate(validation, 1):
            item.update(id=f"v3-validation-{number:02d}", number=number, phase="validation")
            first = sides[number - 1]
            second = "right" if first == "left" else "left"
            public.append({"number": number, "id": item["id"], "question": item["question"],
                           "A": item[first]["body"], "B": item[second]["body"],
                           "history_A": item[first]["history"][:-1], "history_B": item[second]["history"][:-1]})
            orientations.append({"id": item["id"], "number": number, "A": first, "B": second})
        validation_scenes = {p["scene_id"] for p in validation}
        if len(validation_scenes) != 16 or used & validation_scenes:
            raise ValueError("Development and fresh validation scene overlap")
        excluded = used | validation_scenes
        for p in final:
            p["independent_final"] = p["scene_id"] not in excluded
        independent = [p for p in final if p["independent_final"]]
        sampled_scenes = sorted({p["scene_id"] for p in independent if p["suite"] == "sampled"})
        if len(independent) != 122 or len(sampled_scenes) != 10:
            raise ValueError("Unexpected independent final cohort; report coverage instead of guessing")
        frozen(self.path / "materials.json", {"version": VERSION, "pairs": validation + final})
        frozen(self.path / "human/preview.json", {"items": public, "answers_rewritten": False, "lyrics_removed": True})
        frozen(self.path / "human/private-orientation.json", {"mapping": orientations})
        quotas = {key: sum(p["category"] == key for p in validation) for key in
                  ("daily_single", "works_single", "three_turn", "identity_single", "boundary_single")}
        frozen(self.path / "selection-audit.json", {"seed": SEED, "validation_count": 16, "validation_category_quotas": quotas,
                "both_name_designated": 8, "development_validation_overlap": [], "new_answers_generated": False,
                "used_development_scene_ids": sorted(used), "validation_scene_ids": sorted(validation_scenes),
                "excluded_final_scene_ids": sorted(excluded), "all_retrospective_pairs": 200,
                "independent_final_pairs": len(independent), "independent_sampled_scenes": sampled_scenes,
                "independent_sampled_pairs": 30, "independence_scope": "human standard construction; not unseen model knowledge"})
        self.archive([self.path / name for name in ("sources.json", "development-materials.json", "development-diagnostic.json",
                     "human/development-amendments.json", "materials.json", "human/preview.json", "human/private-orientation.json", "selection-audit.json")])
        self.verify_sources()
        return self.status()

    def verify_sources(self):
        for path, expected in read(self.path / "sources.json")["hashes"].items():
            if sha(path) != expected:
                raise ValueError(f"Frozen historical source changed: {path}")
        if read(history_path(self.root, "current_model.json"))["version"] != "v8":
            raise ValueError("This work does not replace v8")

    def freeze(self):
        self.verify_sources()
        development = read(self.path / "development-materials.json")["items"]
        examples = []
        for number in EXAMPLE_NUMBERS:
            p = next(r for r in development if r.get("number_v2") == number)
            examples.append({"question": p["question"], "A": evidence_view(p["A"], "A", f"example-v2-{number}"),
                             "B": evidence_view(p["B"], "B", f"example-v2-{number}"),
                             "actual_user_preference": {"T": "tie", "D": "both_bad"}.get(p["actual_user_choice"], p["actual_user_choice"]),
                             "user_reason": None, "not_fact_labels": True})
        profile = {"character": "ヰ世界情緒", "aliases": ["ヰヰ"],
                   "style_domain_cues": ["唱歌", "绘画", "创作", "演出", "作品", "合作与神椿同事"],
                   "known_name_cues": ["花譜ちゃん", "花譜", "理芽", "春猿火", "幸祜", "somunia", "神椿", "V.W.P", "ヰ世界情緒"],
                   "interpretation_status": "style hypotheses from actual choices, not new artist facts or fabricated human reasons",
                   "examples": examples, "requirements_unchanged": {"self_each_reply": True, "supported_experience_each_reply": True,
                                                                        "real_lyric_each_reply": True}}
        frozen(self.path / "profile.json", profile)
        code_names = ("scoring_v3.py", "scoring_v3_workspace.py", "scoring_v3_runner.py", "scoring_v3_cli.py", "scoring_v3_report.py",
                      "scoring_v2.py", "scoring_v2_workspace.py", "scoring_v2_runner.py", "scoring_v2_report.py",
                      "generator.py", "models.py", "free_singing_metrics.py")
        code = {str(Path(__file__).with_name(name)): sha(Path(__file__).with_name(name)) for name in code_names}
        protocol = {"version": VERSION, "frozen": True, "primary_mode": "direct_anonymous_pairwise_preference",
                    "weighted_P_is_primary": False, "rubric": RUBRIC, "schema": Batch.model_json_schema(),
                    "judge_model": "gpt-6.1-sol", "reasoning_effort": "xhigh", "fallback_allowed": False,
                    "thresholds": {"human_matches": 14, "same_name_matches": 7, "order_consistent": 15},
                    "validation_gold_in_prompt": False, "validation_pairs": 16, "examples_v2_numbers": list(EXAMPLE_NUMBERS),
                    "final_retrospective_pairs": 200, "independent_final_pairs": 122, "independent_primary_scenes": 10,
                    "parallel_requests": 2, "pairs_per_request": 2, "application_retries_maximum": 2,
                    "transport_reconnects": "CLI-managed, reported separately from application attempts",
                    "new_inference": False, "new_training": False, "promote_model": False,
                    "code_sha256": code,
                    "input_sha256": {name: sha(self.path / name) for name in ("sources.json", "materials.json", "profile.json",
                                      "development-materials.json", "human/development-amendments.json", "selection-audit.json")}}
        frozen(self.path / "protocol.json", protocol)
        self.archive([self.path / "profile.json", self.path / "protocol.json"])
        return protocol

    def verify_protocol(self):
        self.verify_sources()
        p = read(self.path / "protocol.json")
        if p["version"] != VERSION or p["rubric"] != RUBRIC or p["schema"] != Batch.model_json_schema():
            raise ValueError("Rubric or output contract changed after freeze; new validation is required")
        for path, expected in p["code_sha256"].items():
            if sha(path) != expected:
                raise ValueError("Frozen scorer implementation changed")
        for name, expected in p["input_sha256"].items():
            if sha(self.path / name) != expected:
                raise ValueError("Frozen persona profile, source cohort or amendment changed")
        return p

    def labels(self):
        with self.connect() as con:
            return {r["id"]: json.loads(r["payload"]) for r in con.execute("SELECT * FROM v3_human_labels")}

    def label(self, number, choice, verbatim):
        self.verify_protocol()
        with self.connect() as con:
            if con.execute("SELECT count(*) FROM v3_tasks").fetchone()[0]:
                raise ValueError("Grading has started; human label changes cannot alter consumed validation")
        choice = {"相当": "tie", "都不喜欢": "both_bad", "T": "tie", "D": "both_bad"}.get(choice, choice)
        if choice not in ("A", "B", "tie", "both_bad") or not verbatim.strip():
            raise ValueError("One explicit actual user choice required")
        mapping = next((r for r in read(self.path / "human/private-orientation.json")["mapping"] if r["number"] == number), None)
        if mapping is None:
            raise ValueError("Unknown human question number")
        value = {"id": mapping["id"], "number": number, "choice": choice,
                 "canonical_preference": mapping[choice] if choice in ("A", "B") else choice,
                 "verbatim_user_reply": verbatim, "reviewer_kind": "actual_user", "human_verified": True,
                 "preview_sha256": sha(self.path / "human/preview.json")}
        with self.connect() as con:
            old = con.execute("SELECT payload FROM v3_human_labels WHERE id=?", (mapping["id"],)).fetchone()
            if old and json.loads(old[0])["choice"] != choice:
                raise ValueError("Recorded choice needs an explicit amendment, never silent overwrite")
            if not old:
                con.execute("INSERT INTO v3_human_labels VALUES(?,?,?,?,?)",
                            (value["id"], number, choice, value["canonical_preference"], json.dumps(value, ensure_ascii=False)))
        path = self.path / "human/validation-labels.json"
        path.write_text(json.dumps({"labels": self.labels(), "reviewer_kind": "actual_user"}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        self.archive([path])
        return self.status()

    def amend_label(self, number, choice, verbatim):
        """An explicit actual-user correction before any teacher request, with full history."""
        self.verify_protocol()
        choice = {"相当": "tie", "都不喜欢": "both_bad", "T": "tie", "D": "both_bad"}.get(choice, choice)
        if choice not in ("A", "B", "tie", "both_bad") or not verbatim.strip():
            raise ValueError("Explicit correction and actual user statement required")
        with self.connect() as con:
            if con.execute("SELECT count(*) FROM v3_tasks").fetchone()[0]:
                raise ValueError("Consumed validation cannot be changed; correction is development-only for a future version")
            old = con.execute("SELECT payload FROM v3_human_labels WHERE number=?", (number,)).fetchone()
            if not old:
                raise ValueError("No existing human label to amend")
            value = json.loads(old[0])
            if value["choice"] == choice:
                return {"status": "already_recorded"}
            mapping = next(r for r in read(self.path / "human/private-orientation.json")["mapping"] if r["number"] == number)
            previous = dict(value)
            value.update(choice=choice, canonical_preference=mapping[choice] if choice in ("A", "B") else choice,
                         verbatim_user_reply=verbatim)
            value["amendments"] = [*previous.get("amendments", []),
                                    {"previous": previous, "verbatim_user_correction": verbatim}]
            con.execute("UPDATE v3_human_labels SET choice=?,canonical_preference=?,payload=? WHERE id=?",
                        (choice, value["canonical_preference"], json.dumps(value, ensure_ascii=False), value["id"]))
        file = self.path / "human/validation-labels.json"
        file.write_text(json.dumps({"labels": self.labels(), "reviewer_kind": "actual_user"}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        self.archive([file])
        return self.status()

    def batch(self, start=1, count=3):
        if count < 1 or count > 3 or start < 1 or start > 16:
            raise ValueError("Present one to three separately numbered real pairs")
        return [r for r in read(self.path / "human/preview.json")["items"] if start <= r["number"] < start + count]

    def requests(self, phase):
        p = self.verify_protocol()
        if phase not in ("validation", "final"):
            raise ValueError("Unknown external scoring phase")
        pairs = [r for r in read(self.path / "materials.json")["pairs"] if r["phase"] == phase]
        profile = read(self.path / "profile.json")
        requests = []
        for order in (0, 1):
            for start in range(0, len(pairs), p["pairs_per_request"]):
                packet = []
                for item in pairs[start:start + p["pairs_per_request"]]:
                    sides = ("left", "right") if order == 0 else ("right", "left")
                    packet.append({"id": item["id"], "question": item["question"],
                                   **{display: evidence_view(item[canonical], display, item["id"]) for display, canonical in zip(("A", "B"), sides)}})
                payload = {"user_profile": profile, "pairs": packet}
                requests.append({"id": f"{phase}-order{order}-batch{start:03d}", "phase": phase, "order": order,
                                 "pairs": packet, "prompt": RUBRIC + "\n" + json.dumps(payload, ensure_ascii=False)})
        return requests

    def preview_external(self):
        requests = self.requests("validation") + self.requests("final")
        value = {"version": VERSION, "protocol_sha256": sha(self.path / "protocol.json"), "judge_model": "gpt-6.1-sol",
                 "reasoning_effort": "xhigh", "validation_pair_count": 16, "final_pair_count": 200,
                 "independent_final_pair_count": 122, "independent_primary_scene_count": 10,
                 "final_requires_validation_pass": True, "request_count": len(requests), "pair_decision_count": 432,
                 "target_answer_appearances": sum(2 * len(r["pairs"]) for r in requests),
                 "example_answer_appearances": len(requests) * len(EXAMPLE_NUMBERS) * 2,
                 "own_histories_and_examples_repeat": True, "human_validation_labels_included": False,
                 "maximum_application_retries": 2, "transport_reconnects": "CLI-managed, separately logged",
                 "original_generation_and_local_fact_lyric_checks_unchanged": True,
                 "schema": Batch.model_json_schema(), "requests": requests}
        frozen(self.path / "external-review-preview.json", value)
        self.archive([self.path / "external-review-preview.json"])
        return {key: val for key, val in value.items() if key not in ("schema", "requests")}

    def status(self):
        if not self.db.exists():
            return {"status": "not_prepared"}
        labels = self.labels()
        missing = [i for i in range(1, 17) if i not in {r["number"] for r in labels.values()}]
        with self.connect() as con:
            ratings = con.execute("SELECT count(*) FROM v3_auto_ratings").fetchone()[0]
        gate_path = self.path / "calibration-gate.json"
        return {"human_validation_labels": len(labels), "missing_numbers": missing,
                "protocol_frozen": (self.path / "protocol.json").exists(), "external_consent": (self.path / "consent.json").exists(),
                "auto_ratings": ratings, "calibration_gate": read(gate_path) if gate_path.exists() else None,
                "previous_v2_gate_preserved": True, "latest_model": "v8", "new_training": False, "new_inference": False}
