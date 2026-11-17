"""Blind comparisons generated from identical histories, with separate human labels."""
from __future__ import annotations

import json
import random
import shutil
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from ..models import AdapterError, StrictModel, digest
from .character import character_for, teacher_context, title_for, voice_guidance
from .character_prompts import instruction as character_instruction
from .contracts import BehaviorPack, DialogueRecord, Message, TurnAnnotation
from .execution import run_workers
from .generation import CharacterReply, character_schema, review_dialogue, style_references
from .release import verify_release
from .review_ui import write_review_page
from .store import file_hash, read_rows, write_json, write_rows


class PairJudgment(StrictModel):
    winner: Literal["A", "B", "tie", "neither"]
    reason: str


def alternative_eligible(record):
    review = record.reviews[-1]
    if not record.plan.run_fingerprint:
        return review.accepted
    # Human style calibration needs observable differences, while facts, rules,
    # memory (folded into continuity), and response quality remain hard gates.
    return all(getattr(review, key) for key in (
        "factual_support", "customization", "continuity", "reaction_fit",
        "chinese_naturalness", "responsive")) and not review.unsupported_claims


def normalize_trait_annotation(reply, pack):
    """Include an already declared feature; never invent a trait or edit text."""
    distinctive = reply.distinctive_trait
    if (not pack.distinctive_trait_each_turn or not distinctive or not distinctive.strip()
            or distinctive in reply.traits
            or len({t for t in reply.traits if t.strip()}) < pack.min_traits_each_turn):
        return reply
    return reply.model_copy(update={"traits": [*reply.traits, distinctive]})


def select_calibration(records, recipe, *, observed=None):
    from .calibration_coverage import HistoryCoverageGap
    observed = observed or {}
    rng = random.Random(recipe.seed)
    records = sorted(records, key=lambda r: r.id) if recipe.production else list(records)
    rng.shuffle(records)
    if recipe.pilot:
        if recipe.calibration_pairs != 40 or recipe.calibration_dialogues != 8:
            raise ValueError("Pilot calibration requires exactly 40 pairs and 8 dialogues")
        chosen = []
        for category, n in {"alignment": 8, "knowledge": 8, "reaction": 12, "memory": 8, "general": 4}.items():
            pool = [r for r in records if r.plan.category == category]
            if len(pool) < n:
                raise ValueError("Insufficient calibration category: " + category)
            chosen.extend(pool[:n])
        multi = []
        for low, high in ((2, 6), (7, 12)):
            pool = [r for r in records if low <= r.plan.turns <= high]
            # Make the review set explicitly exercise correction, topic changes and memory use.
            selected = []
            for skill in ("纠正误解", "话题切换", "记忆更新"):
                match = next((r for r in pool if r not in selected and (
                    r.plan.history_skill == skill or skill in observed.get(r.id, set()))), None)
                if match is None:
                    raise HistoryCoverageGap(skill, low, high, [r for r in pool if r not in selected])
                selected.append(match)
            selected.extend(r for r in pool if r not in selected)
            if len(selected) < 4:
                raise ValueError("Insufficient multi-turn review candidates")
            multi.extend(selected[:4])
        return chosen, multi
    multi = [r for r in records if r.plan.turns >= 2]
    if len(records) < recipe.calibration_pairs or len(multi) < recipe.calibration_dialogues:
        raise ValueError("Insufficient accepted dialogues for calibration")
    return records[:recipe.calibration_pairs], multi[:recipe.calibration_dialogues]


def reviewed_alternative(store, teacher, record, binding):
    from .user_style import style_instruction
    pack = BehaviorPack.model_validate(store.get("behavior", record.plan.behavior_id))
    character = character_for(store, pack)
    history = [m.model_dump() for m in record.messages[:-1]]
    references = style_references(store, record.plan, pack) if character else {}
    personas = [p for p in store.objects("persona") if digest(p) == record.persona_sha256]
    entries = [e for p in personas for e in p["entries"] if set(e["evidence_ids"]) <= set(record.plan.evidence_ids)]
    feedback = []
    for attempt in range(3):
        alternative, call_id, _ = teacher.call("calibration_alternative", (
            character_instruction(character, "actor") + "针对相同 history 生成另一种自然回复，不故意写差。" if character else (
            "针对同一实际对话前缀生成另一种高质量角色回复，遵守行为规则，不能故意写差。"
            "先回应用户当前目的，守住用户限定的成品字数、语气和内容范围。"
            "代写日记、便条、邀请等成品时，不能把角色的经历写成用户的经历。"
            "自称、歌词和公开经历须与眼前情境有具体联系，不能以无关附言打断成品的使用；"
            "避免反复采用成品后补经历再接歌词的收尾，也不能只靠强制元素证明人物感。"
            "公开经历只能来自证据。不要读取或猜测另一个候选。标注精确正文事实子串和歌词子串。"
            + style_instruction(pack))),
            {"history": history, "behavior": pack.model_dump(), "attempt": attempt,
             **({"messages": history, "style_references": references} if character else {}),
             **({"voice_guidance": voice_guidance(store, character, references)}
                if character and character.voice_facets else {}),
             "release_binding": binding, "record_id": record.id,
             "previous_candidate_reviews": feedback,
             "persona_entries": entries,
             "interactions": [store.get("interaction", i) for i in record.plan.interaction_ids],
             "evidence": [store.get("evidence", e) for e in record.plan.evidence_ids],
             "songs": [store.get("song", s) for s in record.plan.song_ids]},
             character_schema(references) if character else CharacterReply)
        if record.messages[-1].content == alternative.content:
            continue
        original_annotation = alternative.model_dump(mode="json")
        alternative = normalize_trait_annotation(alternative, pack)
        annotation_suffix = ""
        if original_annotation != alternative.model_dump(mode="json"):
            normalization = {"policy": "include_declared_distinctive_trait_v1",
                "release_binding": binding, "source_record_id": record.id, "call_id": call_id,
                "original_reply_sha256": digest(original_annotation),
                "normalized_reply_sha256": digest(alternative.model_dump(mode="json")),
                "original_traits": original_annotation["traits"], "normalized_traits": alternative.traits,
                "declared_distinctive_trait": alternative.distinctive_trait,
                "content_sha256": digest(alternative.content), "content_changed": False,
                "independent_review_required": True, "training_accepted": False}
            store.put("calibration_annotation_normalization", digest(normalization), normalization)
            annotation_suffix = ":annotation:" + normalization["normalized_reply_sha256"][:16]
        last = record.plan.turns - 1
        candidate = record.model_copy(update={"id": record.id + ":alternative:" + call_id + annotation_suffix,
            "messages": [*record.messages[:-1], Message(role="assistant", content=alternative.content)],
            "annotations": [*record.annotations[:-1], TurnAnnotation(
                assistant_index=last, **alternative.model_dump(
                    exclude={"content", "style_reference_id", "expression_action"}))],
            "supervised_assistant_indices": [last], "reviews": [],
            "generation_call_ids": [call_id]})
        reviewed = DialogueRecord.model_validate(store.stage("calibration_review",
            {"candidate": candidate.model_dump(mode="json"), "teacher": teacher.identity, "binding": binding},
            lambda: review_dialogue(store, teacher, candidate)))
        eligible = alternative_eligible(reviewed)
        receipt = {"release_binding": binding, "source_record_id": record.id,
                   "candidate_record_id": reviewed.id, "attempt": attempt, "call_id": call_id,
                   "eligible": eligible, "training_accepted": False,
                   "eligibility_policy": "facts_rules_context_v1" if record.plan.run_fingerprint else "all_dimensions_v1",
                   "review": reviewed.reviews[-1].model_dump(mode="json")}
        store.put("calibration_candidate", digest(receipt), receipt)
        feedback.append({"attempt": attempt, "eligible": eligible, "review": receipt["review"]})
        if eligible:
            return reviewed, call_id
    raise ValueError("No independently eligible alternative for " + record.id)


def judge_pair(store, teacher, record, pair):
    """Judge with the same factual/interaction/song sources as eligibility review."""
    pack = BehaviorPack.model_validate(store.get("behavior", record.plan.behavior_id))
    character = character_for(store, pack)
    references = style_references(store, record.plan, pack)
    return teacher.call("calibration_judge_context_v2", (
        (teacher_context(character) +
         "匿名比较相同实际前缀下两条回复的表达、行为、回应质量和自然度。"
         "风格只以 style_references 中本人的原作表达为依据，明确其适用情境。"
         "只有 uses 包含 fact 的证据可以支撑原作事实；表达例子不能升级为事实。"
         "角色名和称呼出现次数不加分，不要求任何逐轮固定标记。"
         "优先拒绝身份切换、未来泄漏、无据共同经历和不回应用户的内容；都不合格可 neither。"
         "结合 voice_guidance 判断关系、反应选择和表达节奏；普遍的温柔、谨慎、解释不能单独证明人物感。"
         "识别通用咨询师套式与夸张口癖，两者都不能因为说出了角色名就得高分。"
         "理由指出实际措辞和证据，不猜测生成者或用户偏好。" if character else (
        "匿名比较同一前缀的两条角色回复，综合正文人物感、情境反应、事实、自然度。"
        "不能把昵称和歌词数量当作人物感；强制规则本身不是风格加分或扣分项。"
        "人物感应对照 style_references 与 interactions 中本人的实际表达动作及适用情境。"
        "事实审核必须同时核对 evidence、interactions、songs 与 context；"
        "歌词原文、可识别的中文翻译/改写以 songs 为依据，不能因它未列于 evidence 就判无据。"
        "同样，interactions 中的已核查实际发言也属于依据，不能忽略。"
        "作品第一人称不自动等于本人的真实经历，当前模拟反应不能升级为真实过去或长期偏好。"
        "明显无据事实或没有回应用户应判较差；都不合格可 neither。"
        "理由指出具体措辞和已提供材料；只判断两条回复，不推测其来源或用户偏好。"))),
        {"history": pair["history"], "A": pair["A"], "B": pair["B"],
         "context": record.plan.context.model_dump(mode="json"), "behavior": pack.model_dump(),
         "evidence": [store.get("evidence", e) for e in record.plan.evidence_ids],
         "interactions": [store.get("interaction", i) for i in record.plan.interaction_ids],
         "style_references": references,
         **({"voice_guidance": voice_guidance(store, character, references)}
            if character and character.voice_facets else {}),
         "songs": [store.get("song", s) for s in record.plan.song_ids]}, PairJudgment)


def build_pair(store, teacher, record, release_sha, order):
    history = [m.model_dump() for m in record.messages[:-1]]
    alternative, call_id = reviewed_alternative(store, teacher, record, release_sha)
    replies = {"original": record.messages[-1].content, "alternative": alternative.messages[-1].content}
    pair = {"id": digest([record.id, call_id]), "history": history,
            "A": replies[order[0]], "B": replies[order[1]], "winner": None, "reason": ""}
    judge, judge_call, _ = judge_pair(store, teacher, record, pair)
    return {"pair": pair,
            "alternative": {"pair_id": pair["id"], "source_record_id": record.id,
                            "candidate": alternative.model_dump(mode="json")},
            "mapping": {"id": pair["id"], "record_id": record.id, "A": order[0], "B": order[1],
                "alternative_record_id": alternative.id,
                "alternative_review": alternative.reviews[-1].model_dump(mode="json"),
                "alternative_eligibility_policy": "facts_rules_context_v1" if record.plan.run_fingerprint else "all_dimensions_v1",
                "teacher": teacher.identity, "category": record.plan.category, "same_source_judge": True,
                "teacher_winner": judge.winner, "teacher_reason": judge.reason, "judge_call": judge_call}}


def prepare_calibration(store, teacher, recipe, output, release=None, *, concurrency=1,
                        max_inflight=None, resume=False, max_new=None):
    output = Path(output)
    if output.exists():
        raise ValueError("Calibration bundle is immutable")
    if max_new is not None and max_new < 1:
        raise ValueError("max-new must be positive")
    release_sha = None
    if recipe.pilot and not release:
        raise ValueError("Pilot calibration must bind to the final immutable release")
    if release:
        release = Path(release)
        manifest = verify_release(release)
        if not manifest.complete or manifest.recipe_sha256 != digest(recipe.model_dump()):
            raise ValueError("Calibration needs a complete release of this exact recipe")
        release_sha = file_hash(release / "manifest.json")
        path = release / ("conversations.jsonl" if recipe.pilot else "dialogues.jsonl")
        records = [DialogueRecord.model_validate(r) for r in read_rows(path)]
    else:
        records = [DialogueRecord.model_validate(r) for r in store.objects("accepted")
                   if r["plan"]["id"].startswith(recipe.id + ":")]
    if recipe.optimization:
        teacher.prompt_profile = recipe.optimization.prompt_profile
        if recipe.production and recipe.optimization.efficiency:
            from .efficiency import configure
            configure(teacher, recipe, phase="expansion")
    selection_coverage = None
    if recipe.production:
        from .calibration_coverage import select_with_observation
        records, multi, selection_coverage = select_with_observation(store, teacher, records, recipe, release_sha)
    else:
        records, multi = select_calibration(records, recipe)
    rng = random.Random(recipe.seed)
    orders = {}
    for record in records:
        orders[record.id] = ["original", "alternative"]
        rng.shuffle(orders[record.id])
    if recipe.optimization:
        teacher.prompt_profile = recipe.optimization.prompt_profile
        selected = {r.plan.id: r for r in records}
        engine = file_hash(Path(__file__))
        inputs = {r.plan.id: {"record_sha256": digest(r.model_dump(mode="json")),
            "release_sha256": release_sha, "engine_sha256": engine, "teacher": teacher.identity,
            "prompt_profile": teacher.prompt_profile, "order": orders[r.id]} for r in records}
        def work(proxy, local_teacher, plan, counter):
            record = selected[plan.id]
            for retry in range(recipe.pilot.technical_retries + 1):
                local_teacher.runtime.check()
                try:
                    value = proxy.stage("calibration_pair", inputs[plan.id],
                        lambda: build_pair(proxy, local_teacher, record, release_sha, orders[record.id]))
                    break
                except (AdapterError, ValidationError) as exc:
                    local_teacher.runtime.technical_failure(exc)
                    proxy.append_event("calibration_technical_failure", {
                        "recipe_id": recipe.id, "release_binding": release_sha, "record_id": record.id,
                        "retry": retry, "reason": str(exc)[:2000], "error_type": type(exc).__name__})
            else:
                raise ValueError("Calibration technical retries exhausted for " + record.id)
            proxy.put("calibration_pair_checkpoint", digest(inputs[plan.id]), value)
            return {"status": "prepared", "pair_id": value["pair"]["id"]}
        def completed_keys():
            return {row['id'] for row in store.connection.execute(
                "SELECT id FROM objects WHERE kind='calibration_pair_checkpoint'")}
        completed = completed_keys()
        pending = [r.plan for r in records if digest(inputs[r.plan.id]) not in completed]
        execution = run_workers(store, teacher, recipe, pending[:max_new] if max_new else pending, None, work,
                                concurrency=concurrency, max_inflight=max_inflight, resume=resume)
        completed = completed_keys()
        total = sum(digest(inputs[r.plan.id]) in completed for r in records)
        progress = {"output": None, "pairs": total, "target_pairs": len(records), "complete": False,
                    "release_manifest_sha256": release_sha, "execution_id": execution["id"],
                    "status": "paused" if execution["paused"] else "incomplete"}
        write_json(store.root / (recipe.id + "-calibration-progress.json"), progress)
        if not execution["selection_complete"]:
            return progress
        if total < len(records):
            return progress
        prepared = [store.get("calibration_pair_checkpoint", digest(inputs[r.plan.id])) for r in records]
    else:
        if concurrency != 1 or max_inflight not in (None, 1) or resume or max_new is not None:
            raise ValueError("Concurrent calibration requires an optimization recipe")
        prepared = [build_pair(store, teacher, r, release_sha, orders[r.id]) for r in records]
    pairs = [r["pair"] for r in prepared]
    mapping = [r["mapping"] for r in prepared]
    alternatives = [r["alternative"] for r in prepared]
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".calibration-", dir=output.parent))
    multi_rows = [{"id": r.id, "messages": [m.model_dump() for m in r.messages],
                   "accepted": None, "reason": ""} for r in multi]
    try:
        write_rows(stage / "blind-pairs.jsonl", pairs)
        write_rows(stage / "private-mapping.jsonl", mapping)
        write_rows(stage / "private-alternatives.jsonl", alternatives)
        chosen_ids = {r.id for r in records}
        write_rows(stage / "private-candidate-reviews.jsonl", [r for r in store.objects("calibration_candidate")
            if r["release_binding"] == release_sha and r["source_record_id"] in chosen_ids])
        write_rows(stage / "private-annotation-normalizations.jsonl", [r for r in store.objects("calibration_annotation_normalization")
            if r["release_binding"] == release_sha and r["source_record_id"] in chosen_ids])
        write_rows(stage / "multi-turn.jsonl", multi_rows)
        binding = {"recipe_sha256": digest(recipe.model_dump()), "release_manifest_sha256": release_sha,
               "behavior_id": recipe.behavior_id,
               "behavior_sha256": BehaviorPack.model_validate(store.get("behavior", recipe.behavior_id)).fingerprint,
               "pairs": len(pairs), "dialogues": recipe.calibration_dialogues,
               "blind_sha256": file_hash(stage / "blind-pairs.jsonl"),
               "mapping_sha256": file_hash(stage / "private-mapping.jsonl"),
               "alternatives_sha256": file_hash(stage / "private-alternatives.jsonl"),
               "candidate_reviews_sha256": file_hash(stage / "private-candidate-reviews.jsonl"),
               "annotation_normalizations_sha256": file_hash(stage / "private-annotation-normalizations.jsonl"),
               "calibration_engine_sha256": file_hash(Path(__file__)), "teacher_sha256": digest(teacher.identity),
               "multi_sha256": file_hash(stage / "multi-turn.jsonl")}
        if selection_coverage is not None:
            write_json(stage / "selection-coverage.json", selection_coverage)
            binding.update(selection_coverage_sha256=file_hash(stage / "selection-coverage.json"),
                           selection_coverage_id=selection_coverage["id"])
        write_json(stage / "binding.json", binding)
        write_review_page(stage / "review.html", title_for(store, "匿名校准"), [
            {"key": "blind-pairs", "title": "40 组匿名比较", "mode": "pair", "rows": pairs,
             "instructions": "结合此前对话，比较哪一条更像她的说话方式与当下反应。"
                             "不要按昵称或歌词出现的次数判断。两条都不合适可选“都不合格”；"
                             "请写出具体措辞、反应或承接上的理由。"},
            {"key": "multi-turn", "title": "8 段多轮抽查", "mode": "dialogue", "rows": multi_rows,
             "instructions": "从头阅读对话，检查是否回应用户、承接新信息并正确使用记忆，"
                             "留意反复套话及无依据的经历。选择“通过”或“需要修改”，"
                             "并在理由中指出具体回合。"}], binding)
        stage.rename(output)
    except Exception:
        shutil.rmtree(stage)
        raise
    result = {"output": str(output), "pairs": len(pairs), "dialogues": recipe.calibration_dialogues,
              "complete": True, "release_manifest_sha256": release_sha, "status": "awaiting_human_labels"}
    if recipe.optimization:
        write_json(store.root / (recipe.id + "-calibration-progress.json"), result)
    return result


def import_calibration(store, bundle, pairs_path, multi_path, approve_expansion=False, *,
                       reviewer="human", authorization_id=None):
    bundle = Path(bundle)
    binding = json.loads((bundle / "binding.json").read_text(encoding="utf-8"))
    delegated = {}
    if reviewer != "human":
        from .character_authorization import delegated_fields
        from .contracts import Recipe
        recipes = [Recipe.model_validate(r) for r in store.objects("recipe")
                   if digest(r) == binding["recipe_sha256"]]
        if len(recipes) != 1:
            raise ValueError("Agent calibration requires the exact registered recipe")
        delegated = delegated_fields(store, recipes[0], reviewer, authorization_id, "data_calibration")
    elif authorization_id:
        raise ValueError("Agent authorization cannot be imported as human review")
    for name, key in (("blind-pairs.jsonl", "blind_sha256"), ("private-mapping.jsonl", "mapping_sha256"),
                      ("multi-turn.jsonl", "multi_sha256"), ("private-alternatives.jsonl", "alternatives_sha256"),
                      ("private-candidate-reviews.jsonl", "candidate_reviews_sha256"),
                      ("private-annotation-normalizations.jsonl", "annotation_normalizations_sha256")):
        if key not in binding and key in {"alternatives_sha256", "candidate_reviews_sha256", "annotation_normalizations_sha256"}:
            continue  # Historical bundles retain their existing import contract.
        if file_hash(bundle / name) != binding[key]:
            raise ValueError("Original calibration bundle changed; edit copies for human labels")
    originals = {r["id"]: r for r in read_rows(bundle / "blind-pairs.jsonl")}
    mapping = {r["id"]: r for r in read_rows(bundle / "private-mapping.jsonl")}
    labels = read_rows(pairs_path)
    if len(labels) != binding["pairs"] or {r["id"] for r in labels} != set(originals):
        raise ValueError("Incomplete/duplicate human comparison labels")
    for row in labels:
        if (row.get("winner") not in {"A", "B", "tie", "neither"}
                or not isinstance(row.get("reason"), str) or not row["reason"].strip()):
            raise ValueError("Every human comparison requires winner and reason")
        if any(row[k] != originals[row["id"]][k] for k in ("history", "A", "B")):
            raise ValueError("Human labels refer to changed candidates")
    original_multi = {r["id"]: r for r in read_rows(bundle / "multi-turn.jsonl")}
    multi = read_rows(multi_path)
    if len(multi) != binding["dialogues"] or {r["id"] for r in multi} != set(original_multi):
        raise ValueError("Incomplete multi-turn human review")
    for row in multi:
        if (type(row.get("accepted")) is not bool
                or not isinstance(row.get("reason"), str) or not row["reason"].strip()
                or row.get("messages") != original_multi[row["id"]]["messages"]):
            raise ValueError("Invalid multi-turn review")
    selection_coverage = None
    if "selection_coverage_sha256" in binding:
        from .calibration_coverage import verify_selection_coverage
        from .contracts import Recipe
        if file_hash(bundle / "selection-coverage.json") != binding["selection_coverage_sha256"]:
            raise ValueError("Calibration selection coverage file changed")
        selection_coverage = json.loads((bundle / "selection-coverage.json").read_text())
        exact_recipe = next(Recipe.model_validate(r) for r in store.objects("recipe")
                            if digest(r) == binding["recipe_sha256"])
        release_records = [r for r in store.objects("accepted")
                           if r["plan"]["id"].startswith(exact_recipe.id + ":")]
        verify_selection_coverage(store, exact_recipe, release_records, selection_coverage,
                                  binding["release_manifest_sha256"])
        if (selection_coverage["id"] != binding["selection_coverage_id"]
                or set(selection_coverage["multi"]) != set(original_multi)
                or set(selection_coverage["pairs"]) != {r["record_id"] for r in mapping.values()}):
            raise ValueError("Calibration selection coverage does not describe this bundle")
    agreements = sum(r["winner"] == mapping[r["id"]]["teacher_winner"] for r in labels)
    if reviewer == "agent":
        if any(type(r.get("original_accepted")) is not bool for r in labels):
            raise ValueError("Agent comparison must separately qualify each original sample")
        records = {r["id"]: r for r in store.objects("accepted")}
        # Bind all release records, not only the preferred side of a comparison.
        reviewed = {k: digest(v) for k, v in records.items()
                    if v["plan"]["id"].startswith(recipes[0].id + ":")}
        result = {"binding": binding, **delegated, "pairs": len(labels), "dialogues": len(multi),
                  "agreement": agreements / len(labels), "agent_labels": labels,
                  "multi_turn_reviews": multi, "record_hashes": reviewed,
                  "approved_for_expansion": approve_expansion and all(r["accepted"] for r in multi)
                      and all(r["original_accepted"] for r in labels),
                  "agent_source": {"pairs_sha256": file_hash(pairs_path), "multi_sha256": file_hash(multi_path)}}
        if selection_coverage is not None:
            result["selection_coverage"] = selection_coverage
        result["id"] = digest(result)
        store.put("calibration", result["id"], result)
        for row in multi:
            annotation = {"record_id": row["id"], "accepted": row["accepted"], "reason": row["reason"],
                          "reviewer": "agent", "authorization_id": authorization_id,
                          "calibration_id": result["id"], "source_sha256": file_hash(multi_path)}
            store.put("agent_review", digest(annotation), annotation)
        return result
    result = {"id": digest([binding, labels, multi]), "binding": binding, "pairs": len(labels),
              "dialogues": len(multi), "agreement": agreements / len(labels),
              "human_labels": labels, "multi_turn_reviews": multi,
              "approved_for_expansion": approve_expansion and all(r["accepted"] for r in multi),
              "human_source": {"pairs_sha256": file_hash(pairs_path), "multi_sha256": file_hash(multi_path)}}
    store.put("calibration", result["id"], result)
    for row in multi:
        annotation = {"record_id": row["id"], "accepted": row["accepted"], "reason": row["reason"],
                      "reviewer": "human", "calibration_id": result["id"],
                      "source_sha256": file_hash(multi_path)}
        store.put("human_review", digest(annotation), annotation)
    return result
