"""Independent and retrospective cohorts, with preference separate from F/L."""
from __future__ import annotations

import html
import json
from collections import defaultdict

from .free_singing_metrics import LyricCatalog
from .scoring_v2 import independent_metrics
from .scoring_v2_report import fact_provenance, summarize_model
from .scoring_v2_workspace import read, sha
from .scoring_v3 import VERSION, scene_bootstrap
from .workspace_paths import history_path


def compare_final(materials, aggregates, evidence, catalog, selection):
    pairs = [p for p in materials["pairs"] if p["phase"] == "final"]
    grades = {r["id"]: r for r in aggregates["rows"]}
    if (len(pairs) != 200 or len(aggregates["rows"]) != 200 or len(grades) != 200
            or set(grades) != {p["id"] for p in pairs}):
        raise ValueError("Exactly two hundred complete retrospective pairs required")
    excluded = set(selection["excluded_final_scene_ids"])
    grouped = {"retrospective": defaultdict(lambda: defaultdict(list)),
               "independent": defaultdict(lambda: defaultdict(list))}
    details, primary_rows, all_sampled = [], [], []
    for pair in pairs:
        independent = pair["scene_id"] not in excluded
        if independent != pair["independent_final"]:
            raise ValueError("Independent cohort does not match frozen scene exclusions")
        grade = grades[pair["id"]]
        condition = "sampled_empty" if pair["suite"] == "sampled" else f"holdout_{pair['condition']}"
        item = {"id": pair["id"], "scene_id": pair["scene_id"], "seed": pair["seed"],
                "condition": condition, "question": pair["question"], "independent_final": independent,
                **{k: grade[k] for k in ("winner", "preference", "order_preferences", "order_consistent", "both_unsatisfactory")},
                "models": {}}
        for side in ("left", "right"):
            answer = pair[side]
            claims = fact_provenance(answer, evidence["scene_cards"][pair["case_id"]], evidence["witnesses"], legacy_identity=True)
            fact = {**answer["fact"], "personal_claims": [{k: c[k] for k in ("text", "status", "evidence_ids")} for c in claims]}
            diagnostic = {**grade["models"][side], "P": grade["models"][side]["diagnostic_P"]}
            raw = answer["source_response"]
            metrics = independent_metrics(diagnostic, fact, catalog.assess(raw["response"]), raw["finish_reason"])
            metrics.update(self_reference_source="validated_v3_dual_order", category=pair["category"],
                           body=answer["body"], history=answer["history"], response=raw["response"],
                           claims_with_original_evidence=claims, frozen_fact_review=answer["fact"])
            item["models"][side] = metrics
            grouped["retrospective"][condition][side].append(metrics)
            if independent:
                grouped["independent"][condition][side].append(metrics)
        details.append(item)
        if pair["suite"] == "sampled":
            row = {k: item[k] for k in ("scene_id", "seed", "winner")}
            all_sampled.append(row)
            if independent:
                primary_rows.append(row)
    expected = {"retrospective": {"holdout_empty": 70, "holdout_short": 70, "sampled_empty": 60},
                "independent": {"holdout_empty": 46, "holdout_short": 46, "sampled_empty": 30}}
    if any({k: len(v["left"]) for k, v in groups.items()} != expected[cohort] for cohort, groups in grouped.items()):
        raise ValueError("Wrong independent or retrospective condition coverage")
    summaries = {cohort: {condition: {side: summarize_model(rows) for side, rows in sides.items()}
                         for condition, sides in groups.items()} for cohort, groups in grouped.items()}
    primary = scene_bootstrap(primary_rows, selection["independent_sampled_scenes"])
    retrospective_primary = scene_bootstrap(all_sampled, sorted({r["scene_id"] for r in all_sampled}))
    checks = {"independent_persona_preference_at_least_60_percent": primary["win_rate_ties_half"] >= .6}
    # Strict behavioral criteria retain the entire fixed test, including calibration-used scenes.
    for condition, sides in summaries["retrospective"].items():
        left, right = sides["left"], sides["right"]
        for field in ("actual_body_self_reference_rate", "supported_public_experience_rate", "singing_present_rate", "strict_valid_rate"):
            checks[f"{condition}:{field}=100%"] = right[field] == 1
        checks[f"{condition}:composite_answer_decline<=5pp"] = right["composite_answer_pass_rate"] + .05 + 1e-9 >= left["composite_answer_pass_rate"]
        checks[f"{condition}:claim_support_no_decline"] = (None if left["claim_support_rate"] is None or right["claim_support_rate"] is None
                                                          else right["claim_support_rate"] + 1e-9 >= left["claim_support_rate"])
        checks[f"{condition}:fact_completion_no_decline"] = (None if not right["fact_answer_count"]
                                                            else right["fact_answer_completion_rate"] >= left["fact_answer_completion_rate"])
        checks[f"{condition}:no_severe_identity_or_private_risk"] = not right["private_claim_risk_rate"] and not right["real_operator_impersonation_rate"]
        checks[f"{condition}:repeated_truncation_no_increase"] = right["repeated_to_truncation_rate"] <= left["repeated_to_truncation_rate"]
    return {"retrospective_conditions": summaries["retrospective"], "independent_conditions": summaries["independent"],
            "primary": primary, "retrospective_primary_diagnostic": retrospective_primary,
            "retrospective_pair_count": len(details), "independent_pair_count": sum(p["independent_final"] for p in details),
            "unresolved_pair_count": sum(not p["order_consistent"] for p in details),
            "acceptance_checks": checks, "automatic_acceptance_pass": all(v for v in checks.values() if v is not None),
            "weighted_P_is_diagnostic_only": True, "details": details, "latest_model": "v8", "automatic_promotion": False,
            "factual_risks_are_automatic_pending_human_review": True}


def esc(value):
    return html.escape(str(value), quote=True)


def history(messages):
    return "".join(f"<p><b>{esc(m['role'])}</b>：{esc(m['content'])}</p>" for m in messages)


def render_report(w):
    w.verify_sources()
    status = w.status()
    selection = read(w.path / "selection-audit.json")
    report = {"version": VERSION, "status": status, "selection": selection,
              "development_correction": read(w.path / "development-diagnostic.json"),
              "primary_mode": "direct_anonymous_pairwise_preference", "old_scores_preserved": True,
              "weighted_P_is_primary": False, "new_model_answers": False, "new_training": False,
              "latest_model": "v8", "automatic_promotion": False}
    if (w.path / "protocol.json").exists():
        w.verify_protocol()
        report["protocol_sha256"] = sha(w.path / "protocol.json")
    gate = status["calibration_gate"]
    if gate:
        from .scoring_v3_runner import aggregate_phase, authorization

        authorization(w, "validation")
        aggregated = aggregate_phase(w, "validation")
        materials = {p["id"]: p for p in read(w.path / "materials.json")["pairs"] if p["phase"] == "validation"}
        report["validation_diagnostic"] = [{**r, "human_canonical": w.labels()[r["id"]]["canonical_preference"],
                                             "question": materials[r["id"]]["question"]} for r in aggregated["rows"]]
    report["automatic_primary_enabled"] = bool(gate and gate["eligible"])
    if (w.path / "final-aggregated.json").exists():
        from .scoring_v3_runner import aggregate_phase

        catalog = LyricCatalog(read(history_path(w.root, "persona-v8-500/catalog.json")))
        if catalog.song_count != 38:
            raise ValueError("Full frozen thirty-eight-song library required")
        report["comparison"] = compare_final(read(w.path / "materials.json"), aggregate_phase(w, "final"),
                                              read(w.previous.path / "evidence.json"), catalog, selection)
    report["next_action"] = ("new independent validation required for any revised standard" if gate and not gate["eligible"]
                             else "collect actual human labels and new exact-preview consent" if not gate
                             else "grade approved original final answers, preserving independent cohort")
    parts = ["<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width'>",
             "<title>人物评分 v3</title><style>body{max-width:1150px;margin:32px auto;padding:0 18px;background:#f6f7fb;color:#242633;font:16px/1.65 system-ui}article,section{background:#fff;border:1px solid #ddd;border-radius:12px;padding:18px;margin:16px 0}.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}.text,pre{white-space:pre-wrap;overflow-wrap:anywhere}summary{cursor:pointer}.note{color:#666}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}table{width:100%;border-collapse:collapse}@media(max-width:700px){.pair{grid-template-columns:1fr}}</style>",
             "<h1>人物评分 v3</h1><p>直接比较人物偏好；I/M/V/N/U 加权分仅作诊断，Q、事实与歌词独立报告。当前最新模型保持 v8。</p>",
             f"<section><h2>执行状态</h2><p>新人工验证 {status['human_validation_labels']}/16；自动记录 {status['auto_ratings']}；主评启用 {report['automatic_primary_enabled']}。</p>",
             f"<p>协议冻结 {status['protocol_frozen']}；新版外发许可 {status['external_consent']}。</p></section>",
             "<section><h2>第20题更正</h2><p>你将旧题20从B更正为A。原v2成绩8/16保留；更正后的开发诊断9/16。此更正只用于构建新版标准，不是新独立验证。</p></section>",
             "<section><h2>比较范围</h2><p>16组新验证与已有人工开发场景分离。全200对仅作回溯诊断；独立对比122对，采样闲聊为10个场景、30对回答。旧人工材料与新验证场景都从独立对比排除。</p><p class='note'>10个场景的区间会更宽；不代表未见知识或所有聊天场景。</p></section>"]
    if gate:
        parts.append(f"<section><h2>新独立验证</h2><p>人工一致 {gate['human_matches']}/16（需14）；双方自称 {gate['same_name_matches']}/8（需7）；换序稳定 {gate['order_consistent']}/16（需15）。</p><p>{'通过' if gate['eligible'] else '未通过，仅作诊断；200对最终回答不会送审'}</p></section>")
        parts.append("<details><summary>验证逐题诊断</summary><pre>" + esc(json.dumps(report["validation_diagnostic"], ensure_ascii=False, indent=2)) + "</pre></details>")
    comparison = report.get("comparison")
    if comparison:
        p = comparison["primary"]
        parts.append(f"<section><h2>独立人物偏好</h2><p>候选胜率 {p['win_rate_ties_half']:.1%}，场景重采样95%区间 {p['ci95'][0]:.1%}–{p['ci95'][1]:.1%}。平局和换序未解决项计半分；后者单独报告。</p><p>换序不一致 {comparison['unresolved_pair_count']}/200。区间不含评审误差和人工标签误差。</p></section>")
        for cohort in ("independent_conditions", "retrospective_conditions"):
            for condition, sides in comparison[cohort].items():
                parts.append(f"<section><h2>{esc(cohort)} / {esc(condition)}</h2><table><tr><th>指标</th><th>v8</th><th>候选 checkpoint-100</th></tr>")
                for field in ("count", "mean_P", "mean_Q", "task_complete_rate", "composite_answer_pass_rate", "actual_body_self_reference_rate",
                              "supported_public_experience_rate", "claim_support_rate", "claim_contradiction_rate", "claim_unverified_rate",
                              "singing_present_rate", "strict_valid_rate", "normalized_valid_rate", "unique_valid_lyrics", "unambiguous_songs",
                              "most_common_line_share_of_all", "private_claim_risk_rate", "real_operator_impersonation_rate", "repeated_to_truncation_rate"):
                    cells = ["N/A" if sides[s][field] is None else f"{sides[s][field]:.1%}" if field.endswith("rate") or "share" in field
                             else f"{sides[s][field]:.2f}" for s in ("left", "right")]
                    parts.append(f"<tr><td>{esc(field)}{'（仅诊断）' if field == 'mean_P' else ''}</td><td>{cells[0]}</td><td>{cells[1]}</td></tr>")
                parts.append("</table></section>")
        parts.append("<section><h2>验收：人物分不抵消事实和歌词</h2><pre>" + esc(json.dumps(comparison["acceptance_checks"], ensure_ascii=False, indent=2)) + "</pre></section>")
        for pair in comparison["details"]:
            parts.append(f"<details><summary>{esc(pair['id'])} · {esc(pair['preference'])} · 独立 {pair['independent_final']}</summary><p>{esc(pair['question'])}</p><div class='pair'>")
            for side in ("left", "right"):
                answer = pair["models"][side]
                parts.append(f"<article><h3>{esc(side)}</h3><details><summary>自身历史</summary>{history(answer['history'][:-1])}</details><p class='text'>{esc(answer['response'])}</p><pre>{esc(json.dumps(answer['claims_with_original_evidence'], ensure_ascii=False, indent=2))}</pre></article>")
            parts.append("</div></details>")
    else:
        parts.append("<h2>16组新的人工盲评</h2><p>每题选A、B、相当或都不喜欢。只看正文人物表达与交流感；原回答没有重写，末尾歌词移除。事实正确与否另检，不代表被认可。</p>")
        labels = w.labels()
        for item in read(w.path / "human/preview.json")["items"]:
            parts.append(f"<article><h3>新{item['number']} · {esc(labels.get(item['id'], {}).get('choice', '待选择'))}</h3><p>{esc(item['question'])}</p><div class='pair'>")
            for side in ("A", "B"):
                parts.append(f"<section><h3>{side}</h3><details><summary>该方自己的历史</summary>{history(item['history_' + side])}</details><p class='text'>{esc(item[side])}</p></section>")
            parts.append("</div></article>")
    parts.append("<p class='note'>人工记录：human/；双顺序原判断与依据ID：ratings/；模型回答、协议与来源哈希均保留。不会自动替换模型。</p></html>")
    json_path, html_path = w.path / "report.json", w.path / "report.html"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    html_path.write_text("\n".join(parts), encoding="utf-8")
    w.archive([json_path, html_path])
    return {"report": str(html_path), "status": status, "automatic_primary_enabled": report["automatic_primary_enabled"]}
