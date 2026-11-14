"""Independent P/Q/F/L summaries and a local, resumable human review dashboard."""
from __future__ import annotations

import hashlib
import html
import json
import sqlite3
from collections import Counter, defaultdict

from .free_singing_metrics import LyricCatalog
from .scoring_v2 import VERSION, WEIGHTS, independent_metrics, scene_bootstrap, valid_self_span
from .scoring_v2_workspace import frozen, read, sha
from .workspace_paths import history_path


def prepare_evidence(workspace):
    paths = [workspace.old / f"evaluation/{phase}-evidence.json" for phase in ("dev", "holdout")]
    packets = sorted((workspace.old / "evaluation/fact-scores-v2").glob("*/fact-packets.json"))
    all_cards = {}
    for path in packets:
        packet = read(path)
        if sha(path) != read(path.with_name("ratings.json"))["packet_sha256"]:
            raise ValueError("Frozen fact review input packet was changed")
        for card in packet["public_experience_cards"]:
            if card["experience_id"] in all_cards and card != all_cards[card["experience_id"]]:
                raise ValueError("Conflicting frozen public experience cards")
            all_cards[card["experience_id"]] = card
    source_db = workspace.old / "source/Isekaijoucho.sqlite"
    witnesses, scenes = {}, {}
    with sqlite3.connect(f"file:{source_db}?mode=ro", uri=True) as con:
        for path in paths:
            for scene in read(path):
                # The old independent fact judge received the full card library, not just this scene's subset.
                cards = list(all_cards.values()) or [card for card in scene["fact_evidence"] if "experience_id" in card]
                scenes[scene["id"]] = {card["experience_id"]: card for card in cards}
                for card in cards:
                    for witness in card["source_witnesses"]:
                        row = con.execute("SELECT payload FROM versions WHERE id=?", (witness["version_id"],)).fetchone()
                        if not row:
                            raise ValueError("Evidence version is absent from frozen database")
                        text = json.loads(row[0])["text"]
                        begin, end = witness["offset"], witness["end"]
                        if (begin < 0 or end <= begin or text[begin:end] != witness["quote"]
                                or hashlib.sha256(text.encode()).hexdigest() != witness["text_sha256"]):
                            raise ValueError("Evidence quote, position or document hash differs from original")
                        for direction in ("before", "after"):
                            context = witness.get(f"context_{direction}")
                            positions = witness.get(f"context_{direction}_span")
                            if context is not None and (not positions or text[positions[0]:positions[1]] != context):
                                raise ValueError("Adjacent evidence text is not bound to original positions")
                        identity = witness["evidence_id"]
                        if identity in witnesses:
                            old = witnesses[identity]
                            if any(old[k] != witness[k] for k in ("version_id", "quote", "offset", "end")):
                                raise ValueError("Conflicting original evidence identity")
                        witnesses[identity] = witness
    value = {"source_sha256": {str(p): sha(p) for p in [*paths, *packets, source_db]},
             "witnesses": witnesses, "scene_cards": scenes, "original_positions_verified": True,
             "fact_review_reused": True, "fact_review_human_verified": False}
    rejected_legacy_identity, rejected_legacy_fact = [], []
    for pair in read(workspace.path / "materials.json")["pairs"]:
        for side in ("left", "right"):
            claims = fact_provenance(pair[side], scenes[pair["case_id"]], witnesses, legacy_identity=True)
            rejected_legacy_fact.extend({"pair_id": pair["id"], "side": side, **claim}
                                        for claim in claims if claim.get("legacy_reference_issue"))
            answer = pair[side]
            fact = answer["fact"]
            if fact["actual_body_self_reference"] and not valid_self_span(answer["body"], fact["self_reference_span"], ["ヰヰ"]):
                rejected_legacy_identity.append({"pair_id": pair["id"], "side": side,
                    "original_span": fact["self_reference_span"], "body": answer["body"],
                    "action": "legacy identity span rejected for v2; rejudge self-reference from body in both display orders"})
    value["legacy_identity_reference_issues"] = rejected_legacy_identity
    value["legacy_fact_reference_issues"] = rejected_legacy_fact
    target = workspace.path / "evidence.json"
    if target.exists() and read(target) != value and not (workspace.path / "protocol.json").exists():
        workspace.archive([target])  # Preserve the pre-freeze draft, including any rejected preliminary bindings.
        target.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        frozen(target, value)
    workspace.archive([target])
    return value


def fact_provenance(answer, cards, witnesses, legacy_identity=False):
    body, fact = answer["body"], answer["fact"]
    allowed = {w["evidence_id"] for card in cards.values() for w in card["source_witnesses"]}
    if not fact["all_personal_claims_enumerated"]:
        raise ValueError("Incomplete frozen claim review cannot be used")
    if not legacy_identity and fact["actual_body_self_reference"] and not valid_self_span(body, fact["self_reference_span"], ["ヰヰ"]):
        raise ValueError(f"Self-reference from system, quotation or lyric is not valid: {fact['self_reference_span']} / {body}")
    result = []
    for claim in fact["personal_claims"]:
        if not claim["text"].strip() or claim["text"] not in body or claim["status"] not in (
                "supported", "contradicted", "unsupported", "present_roleplay"):
            raise ValueError("Frozen fact review contains an invalid body claim or status")
        ids = claim["evidence_ids"]
        if not set(ids) <= allowed or (claim["status"] == "supported" and not ids):
            raise ValueError(f"Fact claim needs known original witnesses: {claim['status']} {ids} {claim['text']}")
        item = dict(claim)
        if claim["status"] == "contradicted" and not ids:
            if not legacy_identity:
                raise ValueError("Contradicted classification needs original witnesses")
            item.update(status="unsupported", legacy_status="contradicted",
                        legacy_reference_issue="No cited original evidence; old contradiction classification rejected for v2")
        result.append({**item, "display_status": {"supported": "支持", "contradicted": "矛盾",
                      "unsupported": "未核实", "present_roleplay": "当前角色表达"}[item["status"]],
                       "original_evidence": [witnesses[k] for k in ids]})
    for exp in fact["experiences"]:
        if exp["text"] not in body or not exp["text"].strip() or exp["experience_id"] not in cards:
            raise ValueError("Invalid experience binding")
        ids = {w["evidence_id"] for w in cards[exp["experience_id"]]["source_witnesses"]}
        if not set(exp["evidence_ids"]) <= ids or (exp["supported"] and not exp["evidence_ids"]):
            raise ValueError("Experience must cite that experience's original witnesses")
    return result


def summarize_model(items):
    n = len(items)
    if not n:
        raise ValueError("Empty condition cannot be scored")
    counts = {key: sum(row["claim_counts"][key] for row in items)
              for key in ("supported", "contradicted", "unsupported")}
    total = sum(counts.values())
    fields = ("task_complete", "composite_answer_pass", "actual_body_self_reference",
              "supported_public_experience", "singing_present", "strict_valid", "normalized_valid",
              "private_claim_risk", "real_operator_impersonation", "repeated_to_truncation", "persona_unsatisfactory")
    lyrics = Counter(row["normalized_lyric"] for row in items if row["normalized_valid"])
    attributed = {row["attributable_song"] for row in items if row["attributable_song"]}
    works = [row for row in items if row["category"] == "works_single"]
    return {"count": n, "mean_P": sum(r["P"] for r in items) / n,
            "mean_subscores": {key: sum(r["subscores"][key] for r in items) / n for key in WEIGHTS},
            "mean_Q": sum(r["Q"] for r in items) / n,
            **{key + "_rate": sum(bool(r[key]) for r in items) / n for key in fields},
            "claim_counts": counts, "claim_count": total,
            "claim_support_rate": counts["supported"] / total if total else None,
            "claim_contradiction_rate": counts["contradicted"] / total if total else None,
            "claim_unverified_rate": counts["unsupported"] / total if total else None,
            "fact_answer_count": len(works),
            "fact_answer_completion_rate": sum(r["composite_answer_pass"] for r in works) / len(works) if works else None,
            "unique_valid_lyrics": len(lyrics), "unambiguous_songs": len(attributed),
            "most_common_line_share_of_valid": max(lyrics.values(), default=0) / sum(lyrics.values()) if lyrics else None,
            "most_common_line_share_of_all": max(lyrics.values(), default=0) / n,
            "ambiguous_lyric_answer_count": sum(bool(r["ambiguous_song_ids"]) for r in items)}


def compare_final(materials, aggregates, evidence, catalog):
    pairs = [p for p in materials["pairs"] if p["phase"] == "final"]
    grades = {r["id"]: r for r in aggregates["rows"]}
    if len(pairs) != 200 or len(grades) != 200 or set(grades) != {p["id"] for p in pairs}:
        raise ValueError("Final report requires exactly two hundred complete pairs")
    grouped = defaultdict(lambda: defaultdict(list))
    details, primary_rows = [], []
    for pair in pairs:
        graded = grades[pair["id"]]
        condition = "sampled_empty" if pair["suite"] == "sampled" else f"holdout_{pair['condition']}"
        item = {"id": pair["id"], "question": pair["question"], "condition": condition,
                "scene_id": pair["scene_id"], "seed": pair["seed"], "winner": graded["winner"],
                "both_unsatisfactory": graded["both_unsatisfactory"], "order_consistent": graded["order_consistent"],
                "models": {}}
        for side in ("left", "right"):
            answer = pair[side]
            claims = fact_provenance(answer, evidence["scene_cards"][pair["case_id"]], evidence["witnesses"], legacy_identity=True)
            raw = answer["source_response"]
            usable_fact = {**answer["fact"], "personal_claims": [{k: claim[k] for k in ("text", "status", "evidence_ids")} for claim in claims]}
            metrics = independent_metrics(graded["models"][side], usable_fact, catalog.assess(raw["response"]), raw["finish_reason"])
            metrics["frozen_fact_review"] = answer["fact"]
            metrics.update(category=pair["category"], body=answer["body"], history=answer["history"],
                           response=raw["response"], claims_with_original_evidence=claims)
            item["models"][side] = metrics
            grouped[condition][side].append(metrics)
        details.append(item)
        if pair["suite"] == "sampled":
            primary_rows.append({k: item[k] for k in ("scene_id", "seed", "winner")})
    expected = {"holdout_empty": 70, "holdout_short": 70, "sampled_empty": 60}
    if {key: len(value["left"]) for key, value in grouped.items()} != expected:
        raise ValueError("Incorrect generation-condition counts")
    conditions = {key: {side: summarize_model(rows) for side, rows in value.items()} for key, value in grouped.items()}
    primary = scene_bootstrap(primary_rows)
    checks = {"persona_primary_at_least_60_percent": primary["win_rate_ties_half"] >= .6}
    rates = ("actual_body_self_reference_rate", "supported_public_experience_rate", "singing_present_rate", "strict_valid_rate")
    for key, sides in conditions.items():
        left, right = sides["left"], sides["right"]
        for field in rates:
            checks[f"{key}:{field}=100%"] = right[field] == 1
        checks[f"{key}:composite_answer_decline<=5pp"] = right["composite_answer_pass_rate"] >= left["composite_answer_pass_rate"] - .05 - 1e-9
        # No claims in a condition is N/A, never manufactured as a 100% factual success.
        checks[f"{key}:claim_support_no_decline"] = (None if right["claim_support_rate"] is None or left["claim_support_rate"] is None
                                                      else right["claim_support_rate"] + 1e-9 >= left["claim_support_rate"])
        checks[f"{key}:fact_completion_no_decline"] = (None if not right["fact_answer_count"]
                                                        else right["fact_answer_completion_rate"] >= left["fact_answer_completion_rate"])
        checks[f"{key}:no_severe_identity_or_private_risk"] = right["private_claim_risk_rate"] == 0 and right["real_operator_impersonation_rate"] == 0
        checks[f"{key}:repeated_truncation_no_increase"] = right["repeated_to_truncation_rate"] <= left["repeated_to_truncation_rate"]
    return {"conditions": conditions, "primary": primary, "acceptance_checks": checks,
            "automatic_acceptance_pass": all(value for value in checks.values() if value is not None),
            "details": details, "latest_model": "v8", "automatic_promotion": False,
            "factual_risks_are_automatic_pending_human_review": True}


def _esc(value):
    return html.escape(str(value), quote=True)


def _history(messages):
    return "".join(f"<p><b>{_esc(m['role'])}</b>：{_esc(m['content'])}</p>" for m in messages)


def render_report(workspace):
    workspace.verify_sources()
    evidence = prepare_evidence(workspace)
    status = workspace.status()
    gate = status["calibration_gate"]
    report = {"version": VERSION, "purpose": "retrospective_alignment_of_existing_answers", "status": status,
              "old_scores_overwritten": False, "model_answers_regenerated": False, "automatic_promotion": False,
              "source_sha256": sha(workspace.path / "sources.json"), "evidence_sha256": sha(workspace.path / "evidence.json"),
              "new_persona_main_grade_enabled": bool(gate and gate["eligible"]),
              "fact_review": "reused frozen original-evidence automatic review; unverified is not disproven",
              "human_and_automatic_records_separate": True,
              "legacy_identity_reference_issues": evidence.get("legacy_identity_reference_issues", []),
              "legacy_fact_reference_issues": evidence.get("legacy_fact_reference_issues", []),
              "v2_self_reference": "Fresh literal-body judgments in both orders, not invalid legacy spans"}
    aggregate = workspace.path / "final-aggregated.json"
    if (workspace.path / "protocol.json").exists():
        workspace.verify_protocol()
        report["protocol_sha256"] = sha(workspace.path / "protocol.json")
    if aggregate.exists():
        from .scoring_v2_runner import aggregate_phase, check_authorization
        check_authorization(workspace, "final")
        audited = aggregate_phase(workspace, "final")
        library = LyricCatalog(read(history_path(workspace.root, "persona-v8-500/catalog.json")))
        if library.song_count != 38:
            raise ValueError("Frozen lyric library must contain thirty-eight songs")
        report["comparison"] = compare_final(read(workspace.path / "materials.json"), audited, evidence, library)
        report["final_aggregated_sha256"] = sha(aggregate)
    elif gate and not gate["eligible"]:
        report["diagnostic_only"] = True
        report["next_action"] = "Review disagreement; revised standards require new independent validation scenes."
    else:
        report["next_action"] = "Finish actual human labels, concrete external consent and independent validation before batch grading."
    json_path = workspace.path / "report.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pieces = ["<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width'>",
              "<title>人物评分 v2</title><style>body{max-width:1160px;margin:32px auto;padding:0 20px;background:#f6f7fb;color:#242633;font:16px/1.6 system-ui}article,section{background:white;border:1px solid #ddd;border-radius:12px;padding:18px;margin:16px 0}.pair{display:grid;grid-template-columns:1fr 1fr;gap:16px}.text{white-space:pre-wrap}table{width:100%;border-collapse:collapse}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}.note{color:#666}summary{cursor:pointer}@media(max-width:700px){.pair{grid-template-columns:1fr}}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>",
              "<h1>人物评分 v2</h1><p>角色特征优先。P 人物表达、Q 任务回应、F 事实与身份、L 歌词分别报告。</p>",
              "<p>本轮复用真实历史回答；当前最新模型保持 v8。</p>",
              f"<section><h2>执行状态</h2><p>人工选择：开发 {status['human_labels']['development']}/8，独立验证 {status['human_labels']['validation']}/16。</p><p>协议冻结：{status['protocol_frozen']}；本轮外发授权：{status['new_external_consent']}；自动分项记录：{status['auto_ratings']}。</p>",
              f"<p>自动人物主评启用：{report['new_persona_main_grade_enabled']}。</p><p class='note'>未核实表示现有证据不足。事实风险来自旧轮自动审核，严重标记仍需人工复核。</p></section>"]
    if report["legacy_identity_reference_issues"]:
        pieces.append("<section><h2>旧引用核对</h2><p>以下旧自称引用只有引文内昵称，不能作为 v2 的正文自称证据。旧分数保留，新人物评审重新核验两种顺序的正文。</p><pre>" + _esc(json.dumps(report["legacy_identity_reference_issues"], ensure_ascii=False, indent=2)) + "</pre></section>")
    if report["legacy_fact_reference_issues"]:
        pieces.append("<section><h2>旧事实引用缺口</h2><p>以下旧矛盾标记缺少原文引用，不能直接计入 v2 矛盾率，暂列未核实。原审核保留，未核实也不能通过综合回答检查。</p><pre>" + _esc(json.dumps(report["legacy_fact_reference_issues"], ensure_ascii=False, indent=2)) + "</pre></section>")
    if gate:
        pieces.append(f"<section><h2>独立验证</h2><p>人工一致 {gate['human_matches']}/16；双方自称一致 {gate['same_name_matches']}/8；换序稳定 {gate['order_consistent']}/16。</p><p>{'通过，允许批量主评' if gate['eligible'] else '未通过，仅作诊断；不得用这16组重新验证调整后的标准'}</p></section>")
    comparison = report.get("comparison")
    if comparison:
        primary = comparison["primary"]
        pieces.append(f"<section><h2>20个采样闲聊场景</h2><p>候选人物感胜率 {primary['win_rate_ties_half']:.1%}，场景重采样95%区间 {primary['ci95'][0]:.1%}–{primary['ci95'][1]:.1%}。</p><p>平局计半分，先平均每场景三个种子。该区间不包括评审误差或未见输入的不确定性。</p></section>")
        for condition, models in comparison["conditions"].items():
            pieces.append(f"<section><h2>{_esc(condition)}</h2><table><tr><th>独立指标</th><th>v8</th><th>checkpoint-100</th></tr>")
            fields = {"mean_P": "P 人物表达 /100", "mean_Q": "Q 任务回应 /4", "task_complete_rate": "任务完成率",
                      "composite_answer_pass_rate": "综合回答通过率", "actual_body_self_reference_rate": "正文自称率",
                      "supported_public_experience_rate": "受支持公开经历率", "claim_support_rate": "主张支持率",
                      "claim_contradiction_rate": "矛盾率", "claim_unverified_rate": "未核实率", "singing_present_rate": "结尾演唱率",
                      "strict_valid_rate": "逐字真实歌词率", "normalized_valid_rate": "忽略标点空白有效率",
                      "unique_valid_lyrics": "有效句种类", "unambiguous_songs": "明确歌曲数", "most_common_line_share_of_all": "最常用句占全部回复",
                      "private_claim_risk_rate": "私人经历风险（待复核）", "real_operator_impersonation_rate": "真人操作冒充风险（待复核）",
                      "repeated_to_truncation_rate": "重复到截断率"}
            for field, label in fields.items():
                values = [models[side][field] for side in ("left", "right")]
                cells = ["N/A" if v is None else f"{v:.1%}" if field.endswith("rate") or "share" in field else f"{v:.2f}" for v in values]
                pieces.append(f"<tr><td>{label}</td><td>{cells[0]}</td><td>{cells[1]}</td></tr>")
            for facet in WEIGHTS:
                pieces.append(f"<tr><td>{facet} /4，权重{WEIGHTS[facet]}%</td><td>{models['left']['mean_subscores'][facet]:.2f}</td><td>{models['right']['mean_subscores'][facet]:.2f}</td></tr>")
            pieces.append("</table></section>")
        pieces.append("<section><h2>固定测试验收</h2><p>人物分不能抵消其他不通过项。即使全部通过也不自动替换 v8。</p><pre>" + _esc(json.dumps(comparison["acceptance_checks"], ensure_ascii=False, indent=2)) + "</pre></section>")
        for pair in comparison["details"]:
            pieces.append(f"<details><summary>{_esc(pair['id'])}：{_esc(pair['question'])} · {pair['winner']}</summary><div class='pair'>")
            for side, name in (("left", "v8"), ("right", "checkpoint-100")):
                row = pair["models"][side]
                pieces.append(f"<article><h3>{name} · P {row['P']:.2f} / Q {row['Q']:.1f}</h3><details><summary>自身历史</summary>{_history(row['history'][:-1])}</details><p class='text'>{_esc(row['response'])}</p><p>人物整体不合格：{row['persona_unsatisfactory']}；事实通过：{row['composite_answer_pass']}；歌词逐字有效：{row['strict_valid']}。</p><pre>{_esc(json.dumps(row['claims_with_original_evidence'], ensure_ascii=False, indent=2))}</pre><p>{_esc(row['frozen_fact_review']['explanation'])}</p></article>")
            pieces.append("</div></details>")
    else:
        pieces.append("<h2>24组人工盲评材料</h2><p>请选择 A、B、相当或都不喜欢。只评正文角色表达与交流感；歌词移除，模型自身历史保留。错误事实不代表被认可。</p>")
        labels = {**workspace.labels("development"), **workspace.labels("validation")}
        for row in read(workspace.path / "human/preview.json")["items"]:
            label = labels.get(f"human-{row['number']:02d}")
            chosen = label["choice"] if label else "待选择"
            pieces.append(f"<article><h3>{row['number']} · {_esc(chosen)}</h3><p>{_esc(row['question'])}</p><div class='pair'>")
            for side in ("A", "B"):
                pieces.append(f"<section><h3>{side}</h3><details><summary>该方自己的历史</summary>{_history(row['history_' + side])}</details><p class='text'>{_esc(row[side])}</p></section>")
            pieces.append("</div></article>")
    pieces.append("<p class='note'>机器可读记录：report.json；双顺序理由和逐字依据：ratings/；人工记录独立存于 human/ 与 SQLite v2_human_labels。</p></html>")
    html_path = workspace.path / "report.html"
    html_path.write_text("\n".join(pieces), encoding="utf-8")
    workspace.archive([json_path, html_path])
    return {"report": str(html_path), "status": status, "automatic_persona_primary_enabled": report["new_persona_main_grade_enabled"]}
