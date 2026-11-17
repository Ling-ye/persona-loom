"""The unified PersonaLoom CLI. Historical persona-data commands remain available."""
from __future__ import annotations

import json
from pathlib import Path

import typer
import yaml

from ..generator import CodexCLI
from ..models import load_config
from .contracts import Recipe
from .store import Store, write_json, writer_lock
from .teacher import Teacher

app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False)


def show(value):
    typer.echo(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def recipe_at(path):
    return Recipe.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def teacher_at(store, config):
    return Teacher(store, CodexCLI(load_config(config).generation, store.root / "teacher-runtime"))


def character_persona(store, recipe, persona_id):
    from .character import character_for
    character = character_for(store, recipe=recipe)
    return persona_id or (character.persona_id if character else "isekaijoucho-evidence-v1")


@app.command("prepare-character")
def prepare_character(workspace: Path, config: Path, evaluation_output: Path | None = None,
                      evaluation_probes: Path | None = None):
    """采集版本化剧情/Wiki/本地资料，隔离说话人、分支、时间及知情边界。"""
    from .character_prepare import prepare_character as run
    with writer_lock(workspace), Store(workspace) as store:
        report = run(store, config)
        if evaluation_output and report["ready"]:
            from .character_evaluation import freeze_character_suites
            if not evaluation_probes:
                raise typer.BadParameter("冻结角色评测需要 --evaluation-probes 指定独立题目配置")
            report["evaluation"] = freeze_character_suites(store, report["character_id"], evaluation_output, evaluation_probes)
        show(report)
        if not report["ready"]:
            raise typer.Exit(1)


@app.command("character-experiments")
def character_experiments(workspace: Path, recipe: Path, factory_root: Path, model: Path, output: Path,
                          release: Path | None = None, calibration_id: str | None = None):
    """导出独立角色的干净底座 SFT 和 A/B/C 评测配置；无发布包时仅导出预览。"""
    from .character_training import write_experiments
    with writer_lock(workspace), Store(workspace) as store:
        show(write_experiments(store, recipe_at(recipe), factory_root, model, output,
                               release=release, calibration_id=calibration_id))


@app.command("character-build")
def character_build(workspace: Path = typer.Option(...), config: Path = typer.Option(...),
                    recipe: Path = typer.Option(...), teacher_config: Path = typer.Option(...),
                    factory_root: Path = typer.Option(...), model: Path = typer.Option(...),
                    output: Path = typer.Option(...), authorization: Path = typer.Option(...),
                    evaluation_probes: Path = typer.Option(...), source_cache: Path | None = None, fact_review: Path | None = None,
                    resume: bool = False, until: str = "ready", finalize_from: Path | None = None,
                    reuse_finalization: Path | None = None):
    """固定输入与代码，按配额交付；finalize-from 仅续接已完成生成的独立发布版本。"""
    from .character_build import build_character
    show(build_character(workspace, config, recipe, teacher_config, factory_root, model, output,
                         authorization, evaluation_probes, source_cache=source_cache, fact_review=fact_review,
                         resume=resume, until=until, finalize_from=finalize_from,
                         reuse_finalization=reuse_finalization))


@app.command("character-archive")
def character_archive(workspace: Path, recipe: Path, release: Path, experiments: Path,
                      production: Path, output: Path, calibration_id: str):
    """导出白名单文件组成的本地私有训练包与审计包。"""
    from .character_archive import archive_character
    with Store(workspace, read_only=True) as store:
        show(archive_character(store, recipe_at(recipe), release, experiments, production, output, calibration_id))


@app.command("import-legacy")
def import_legacy(workspace: Path, source: Path):
    """只读登记旧资产、恢复原始互动上下文、创建版本化规则。"""
    from .legacy import import_legacy as run
    with writer_lock(workspace), Store(workspace) as store:
        show(run(store, source))


@app.command("character-samples")
def character_samples(workspace: Path, recipe: Path, output: Path):
    from .character_review import sample_bundle
    with writer_lock(workspace), Store(workspace) as store:
        show(sample_bundle(store, recipe_at(recipe), output))


@app.command("character-voice-preview")
def character_voice_preview(workspace: Path, character_id: str, teacher_config: Path,
                            baseline: Path, output: Path, limit: int = 12, concurrency: int = 3,
                            probes: Path | None = None, probes_only: bool = False, parents: Path | None = None):
    """相同用户开场的新旧语气对照；不写入训练合格集，不批准扩量。"""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from .character_voice_preview import preview_one, preview_plans, write_preview
    if not 1 <= concurrency <= 3:
        raise typer.BadParameter("concurrency must be between 1 and 3")
    if output.exists():
        raise typer.BadParameter("Completed preview is immutable; choose a new output")
    with writer_lock(workspace), Store(workspace) as store:
        binding, plans = preview_plans(store, character_id, baseline, teacher_at(store, teacher_config).identity,
                                       limit, probes, probes_only=probes_only, parents=parents)

        def worker(plan):
            with Store(workspace) as local:
                teacher = teacher_at(local, teacher_config)
                teacher.prompt_profile = "compact_v1"
                return preview_one(local, teacher, plan)

        records = []
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = {executor.submit(worker, plan): plan.id for plan, _ in plans}
            for future in as_completed(futures):
                record = future.result()
                records.append(record)
                typer.echo(f"Voice preview {len(records)}/{len(plans)}: {record.plan.id}; automatic_pass={record.reviews[-1].accepted}")
        show(write_preview(store, binding, plans, records, output))


@app.command("character-review-collection")
def character_review_collection(workspace: Path, character_id: str, selections: Path, output: Path):
    """按哈希筛选同版本试样并生成证据对照页面，不授予训练准入。"""
    from .character_preview_collection import collect_previews
    with Store(workspace, read_only=True) as store:
        show(collect_previews(store, character_id, selections, output))


@app.command("character-refine-preview")
def character_refine_preview(workspace: Path, character_id: str, teacher_config: Path,
                             baseline: Path, review: Path, notes: Path, output: Path,
                             source_workspace: Path | None = None, concurrency: int = 3):
    """依照绑定的编辑判断只重写薄弱试样；保留原版记录，不自动入训。"""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from contextlib import nullcontext

    from .character_refinement import refine_one, refinement_plans, write_refinement
    if not 1 <= concurrency <= 3:
        raise typer.BadParameter("concurrency must be between 1 and 3")
    if output.exists():
        raise typer.BadParameter("Completed preview is immutable; choose a new output")
    with writer_lock(workspace), Store(workspace) as store:
        with Store(source_workspace, read_only=True) if source_workspace else nullcontext() as source:
            binding, plans, originals, evidence, characters = refinement_plans(
                store, character_id, baseline, review, notes, teacher_at(store, teacher_config).identity, source)

        def worker(plan):
            with Store(workspace) as local:
                teacher = teacher_at(local, teacher_config)
                teacher.prompt_profile = "compact_v1"
                return refine_one(local, teacher, plan)

        records = []
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = {executor.submit(worker, plan): plan.id for plan in plans}
            for future in as_completed(futures):
                record = future.result()
                records.append(record)
                typer.echo(f"Refined {len(records)}/{len(plans)}: {record.plan.id}; automatic_pass={record.reviews[-1].accepted}")
        show(write_refinement(store, binding, plans, originals, evidence, characters, records, output))


@app.command("import-character-samples")
def import_character_samples(workspace: Path, recipe: Path, bundle: Path, draft: Path,
                             reviewer: str = "human", authorization_id: str | None = None):
    from .character_review import import_samples
    with writer_lock(workspace), Store(workspace) as store:
        show(import_samples(store, recipe_at(recipe), bundle, draft, reviewer=reviewer, authorization_id=authorization_id))


@app.command("character-score")
def character_score(workspace: Path, teacher_config: Path, suite: Path, run: Path, output: Path,
                    group: str = "C", section: str = "primary"):
    from .character_scoring import score_run
    with writer_lock(workspace), Store(workspace) as store:
        show(score_run(store, teacher_at(store, teacher_config), suite, run, output, group=group, section=section))


@app.command("character-model-review")
def character_model_review(suite: Path, candidate: Path, baseline: Path, output: Path):
    from .character_comparison import prepare_model_review
    show(prepare_model_review(suite, candidate, baseline, output))


@app.command("import-character-model-review")
def import_character_model_review(bundle: Path, draft: Path, output: Path):
    from .character_comparison import import_model_review
    show(import_model_review(bundle, draft, output))


@app.command("character-compare")
def character_compare(scores: list[Path], output: Path = typer.Option(...), human: Path | None = None):
    from .character_comparison import compare_groups
    show(compare_groups(scores, output, human=human))


@app.command("plan")
def plan(workspace: Path, recipe: Path, teacher_config: Path, batch_size: int = 6, limit: int | None = None,
         persona_id: str | None = None, target_total: int | None = None):
    from .planning_runner import run_planning as run
    from .training import approved_calibration
    config = recipe_at(recipe)
    with writer_lock(workspace), Store(workspace) as store:
        requested_ids = None
        if target_total is not None:
            if limit is not None or not 1 <= target_total <= sum(config.targets.values()):
                raise typer.BadParameter("--target-total 必须在配方范围内，且不能与 --limit 同时使用")
            existing_ids = {p["id"] for p in store.objects("plan") if p["id"].startswith(config.id + ":")}
            existing = len(existing_ids)
            if config.pilot:
                from .pilot import quota_slots
                requested_ids = {s["id"] for s in quota_slots(config)[:target_total]}
                limit = len(requested_ids - existing_ids)
            else:
                limit = max(0, target_total - existing)
            if limit == 0:
                show({"planned": existing, "target_total": target_total, "target_reached": True,
                      "target_planned": target_total,
                      "complete": existing == sum(config.targets.values())})
                return
        if config.input_policy:
            if (set(config.targets) - {"train", "validation"} or config.targets.get("train", 0) > 300
                    or config.targets.get("validation", 0) > 60):
                raise typer.BadParameter("no_identity_v1 首轮上限为 300/60；后续扩量需另立校准方案")
        elif sum(config.targets.values()) > 120 and not approved_calibration(store, behavior_id=config.behavior_id):
            raise typer.BadParameter("先完成 120 段试样与人工校准，再扩量")
        result = run(store, teacher_at(store, teacher_config), config, batch_size, limit,
                     persona_id=character_persona(store, config, persona_id))
        if target_total is not None:
            prefix_planned = (sum(p["id"] in requested_ids for p in store.objects("plan"))
                              if requested_ids is not None else result["planned"])
            result.update(target_total=target_total, target_planned=prefix_planned,
                          target_reached=prefix_planned >= target_total)
        show(result)
        if result.get("technical_circuit_open") or (target_total is not None and not result["target_reached"]):
            raise typer.Exit(1)


@app.command("ingest")
def ingest(workspace: Path, package: Path):
    from .ingest import ingest as run
    with writer_lock(workspace), Store(workspace) as store:
        show(run(store, package))


@app.command("register")
def register(workspace: Path, kind: str, document: Path):
    """登记新的 BehaviorPack 或有证据的 PersonaSpec，禁止修改旧版本。"""
    from .contracts import BehaviorPack, PersonaSpec
    if kind not in {"behavior", "persona"}:
        raise typer.BadParameter("kind 必须是 behavior 或 persona")
    cls = BehaviorPack if kind == "behavior" else PersonaSpec
    value = cls.model_validate_json(document.read_text(encoding="utf-8"))
    with writer_lock(workspace), Store(workspace) as store:
        if kind == "persona":
            for entry in value.entries:
                if entry.kind != "boundary" and (not entry.evidence_ids or not entry.situation or not entry.limitations):
                    raise typer.BadParameter("人物条目需要证据、适用情境与限制")
                for ref in entry.evidence_ids:
                    if store.get("evidence", ref)["status"] != "eligible":
                        raise typer.BadParameter("不能使用未核查证据")
        show({"id": value.id, "sha256": store.put(kind, value.id, value)})


@app.command("generate")
def generate(workspace: Path, recipe: Path, teacher_config: Path,
             persona_id: str | None = None, limit: int | None = None,
             plan_id: str | None = None, max_new: int | None = None,
             factory_python: Path | None = None, model: Path | None = None,
             concurrency: int = 1, max_inflight: int | None = None, resume: bool = False):
    from .generation import generate as run
    from .tokenization import FactoryCounter
    config = recipe_at(recipe)
    with writer_lock(workspace), Store(workspace) as store:
        persona_id = character_persona(store, config, persona_id)
        if config.pilot:
            if not factory_python or not model:
                raise typer.BadParameter("试样生成需要 --factory-python 和 --model，用实际编码检查长度")
            with FactoryCounter(factory_python, model) as counter:
                show(run(store, teacher_at(store, teacher_config), config, persona_id, limit, plan_id,
                         max_new=max_new, count_messages=counter, concurrency=concurrency,
                         max_inflight=max_inflight, resume=resume))
        else:
            show(run(store, teacher_at(store, teacher_config), config, persona_id, limit, plan_id, max_new=max_new,
                     concurrency=concurrency, max_inflight=max_inflight, resume=resume))


@app.command("pause")
def pause(workspace: Path, recipe: Path):
    """Stop admitting requests; already-started responses are saved before exit."""
    from .execution import request_pause
    show(request_pause(workspace, recipe_at(recipe).id))


@app.command("fork-optimization")
def fork_optimization(workspace: Path, source_recipe: Path, recipe: Path, teacher_config: Path,
                      persona_id: str = "isekaijoucho-evidence-v1"):
    """Reuse verified scenarios only; old accepted conversations remain the baseline."""
    from .optimization_versions import fork_scenarios
    with writer_lock(workspace), Store(workspace) as store:
        show(fork_scenarios(store, recipe_at(source_recipe), recipe_at(recipe),
                            teacher_at(store, teacher_config), persona_id))


@app.command("carry-optimization")
def carry_optimization(workspace: Path, source_recipe: Path, recipe: Path, teacher_config: Path,
                       persona_id: str = "isekaijoucho-evidence-v1"):
    """Carry unchanged baseline outputs only through exact cached reviewer requests."""
    from .optimization_carry import carry_unchanged
    with writer_lock(workspace), Store(workspace) as store:
        show(carry_unchanged(store, recipe_at(source_recipe), recipe_at(recipe),
                             teacher_at(store, teacher_config), persona_id))


@app.command("fork-user-style")
def fork_user_style(workspace: Path, source_recipe: Path, recipe: Path, teacher_config: Path,
                    persona_id: str = "isekaijoucho-evidence-v1"):
    """仅更换软审美档案，新版本重新生成；原事实、场景及硬规则不变。"""
    from .optimization_versions import fork_scenarios
    with writer_lock(workspace), Store(workspace) as store:
        show(fork_scenarios(store, recipe_at(source_recipe), recipe_at(recipe),
                            teacher_at(store, teacher_config), persona_id, user_style=True))


@app.command("repair-scenario-version")
def repair_scenario_version(workspace: Path, source_recipe: Path, recipe: Path, teacher_config: Path,
                            approval: Path, persona_id: str = "isekaijoucho-evidence-v1"):
    """在独立版本修复一个获准修改的耗尽槽位；原样保留其余对话及审核。"""
    from .scenario_revision import prepare_revision
    with writer_lock(workspace), Store(workspace) as store:
        show(prepare_revision(store, recipe_at(source_recipe), recipe_at(recipe), teacher_at(store, teacher_config),
                              persona_id, json.loads(approval.read_text(encoding="utf-8"))))


@app.command("publish")
def publish(workspace: Path, recipe: Path, output: Path, persona_id: str | None = None,
            factory_python: Path | None = None, model: Path | None = None, records: Path | None = None):
    from .release import publish as run
    with writer_lock(workspace), Store(workspace) as store:
        config = recipe_at(recipe)
        show(run(store, config, character_persona(store, config, persona_id), output, factory_python=factory_python, model=model,
                 records_path=records))


@app.command("verify")
def verify(release: Path):
    from .release import verify_release
    show(verify_release(release).model_dump(mode="json"))


@app.command("calibrate-mixture")
def calibrate_mixture(pilot_release: Path, recipe: Path, output: Path, new_id: str):
    """用试样正文 token 的类别平均长度，换算正式规划的条数预算。"""
    from .release import verify_release
    manifest = verify_release(pilot_release)
    stats = manifest.statistics
    config = recipe_at(recipe)
    if stats["supervision_measure"] != "token":
        raise typer.BadParameter("需要真实 tokenizer 统计")
    weights = {}
    for category, fraction in config.token_mixture.items():
        n = stats["categories"].get(category, 0)
        tokens = stats["supervised_body"].get(category, 0)
        if not n or not tokens:
            raise typer.BadParameter("试样缺少类别：" + category)
        weights[category] = fraction / (tokens / n)
    total = sum(weights.values())
    config.planned_count_weights = {k: v / total for k, v in weights.items()}
    config.id = new_id
    if output.exists():
        raise typer.BadParameter("不能覆盖已版本化配方")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(config.model_dump(mode="json"), allow_unicode=True, sort_keys=False),
                      encoding="utf-8")
    show({"output": str(output), "planned_count_weights": config.planned_count_weights,
          "note": "发布时仍需检查实际正文 token 配比，不能仅凭规划比例宣称达标"})


@app.command("freeze-eval")
def freeze_eval(workspace: Path, output: Path, behavior_id: str = "custom_strict_v1"):
    from .evaluation import freeze_suite
    with writer_lock(workspace), Store(workspace) as store:
        show(freeze_suite(store, output, behavior_id))


@app.command("calibration")
def calibration(workspace: Path, recipe: Path, teacher_config: Path, output: Path, release: Path | None = None,
                concurrency: int = 1, max_inflight: int | None = None, resume: bool = False,
                max_new: int | None = None):
    from .calibration import prepare_calibration
    with writer_lock(workspace), Store(workspace) as store:
        show(prepare_calibration(store, teacher_at(store, teacher_config), recipe_at(recipe), output, release=release,
                                 concurrency=concurrency, max_inflight=max_inflight, resume=resume, max_new=max_new))


@app.command("import-calibration")
def import_calibration(workspace: Path, bundle: Path, pairs: Path, multi: Path, approve_expansion: bool = False,
                       reviewer: str = "human", authorization_id: str | None = None):
    from .calibration import import_calibration as run
    with writer_lock(workspace), Store(workspace) as store:
        show(run(store, bundle, pairs, multi, approve_expansion, reviewer=reviewer, authorization_id=authorization_id))


@app.command("analyze-calibration-draft")
def analyze_calibration_draft(workspace: Path, bundle: Path, draft: Path, release: Path, output: Path):
    """保存真实人工选择并分析分歧；缺失理由不补写，不授予扩量或训练审批。"""
    from .calibration_feedback import analyze_draft
    with writer_lock(workspace), Store(workspace) as store:
        show(analyze_draft(store, bundle, draft, release, output))


@app.command("rejudge-calibration")
def rejudge_calibration(workspace: Path, bundle: Path, feedback: Path, release: Path, output: Path,
                        teacher_config: Path = Path("tool/configs/isekaijoucho-pilot-teacher-r8.yaml"),
                        max_new: int | None = None, concurrency: int = 2, max_inflight: int = 2,
                        resume: bool = False, strategy: str = "context_v2", style_profile: Path | None = None):
    """补齐评审资料后重评原比较，人工选项仅用于调用结束后的统计。"""
    from .calibration_rejudge import rejudge
    with writer_lock(workspace), Store(workspace) as store:
        result = rejudge(store, teacher_at(store, teacher_config),
                         bundle, feedback, release, output, max_new=max_new,
                         concurrency=concurrency, max_inflight=max_inflight, resume=resume, strategy=strategy,
                         style_profile=style_profile)
        show(result)
        if result.get("paused") or not result.get("selection_complete", True):
            raise typer.Exit(1)


@app.command("factory-audit")
def factory_audit(release: Path, model: Path, output: Path, factory_python: Path):
    from .training import audit_factory
    show(audit_factory(release, model, output, factory_python))


@app.command("segment")
def segment(workspace: Path, records: Path, factory_python: Path, model: Path, output: Path, teacher_config: Path):
    from .segmentation import segment_file
    with writer_lock(workspace), Store(workspace) as store:
        show(segment_file(store, teacher_at(store, teacher_config), records, factory_python, model, output))


@app.command("experiments")
def experiments(workspace: Path, release: Path, factory_root: Path, model: Path, suite: Path,
                output: Path, calibration_id: str):
    from .training import write_experiments
    with writer_lock(workspace), Store(workspace) as store:
        show(write_experiments(store, release, factory_root, model, suite, output, calibration_id))


@app.command("pilot-development")
def pilot_development(workspace: Path, release: Path, output: Path, regression: Path, teacher_config: Path):
    """独立构造开发用例；不读取冻结评测正文和参考角色回答。"""
    from .pilot_development import build_development
    with writer_lock(workspace), Store(workspace) as store:
        show(build_development(store, teacher_at(store, teacher_config), release, output, regression))


@app.command("pilot-experiments")
def pilot_experiments(workspace: Path, release: Path, factory_root: Path, model: Path, suite: Path,
                      output: Path, feedback: Path = typer.Option(...)):
    """完整 120 段的诊断 SFT 准入；不授予正式扩量或模型验收通过。"""
    from .pilot_diagnostic import write_pilot_experiments
    with writer_lock(workspace), Store(workspace) as store:
        show(write_pilot_experiments(store, release, factory_root, model, suite, output, feedback))


@app.command("score-pilot")
def score_pilot(workspace: Path, release: Path, suite: Path, run: Path, output: Path, version: str,
                teacher_config: Path):
    from .diagnostic_evaluation import score_development
    with writer_lock(workspace), Store(workspace) as store:
        show(score_development(store, teacher_at(store, teacher_config), release, suite, run, output, version))


@app.command("pilot-model-review")
def pilot_model_review(suite: Path, selected_run: Path, baseline_run: Path, output: Path):
    from .diagnostic_review import prepare_review
    show(prepare_review(suite, selected_run, baseline_run, output))


@app.command("import-pilot-model-review")
def import_pilot_model_review(bundle: Path, draft: Path, output: Path):
    from .diagnostic_review import import_review
    show(import_review(bundle, draft, output))


@app.command("preferences")
def preferences(workspace: Path, pairs: Path, parent_sha256: str, output: Path,
                responses: list[Path] = typer.Option(...)):
    from .training import preference_release
    with writer_lock(workspace), Store(workspace) as store:
        show(preference_release(store, pairs, responses, parent_sha256, output))


@app.command("export-candidates")
def export_candidates(run: Path, output: Path):
    from .training import export_candidates as run_export
    show(run_export(run, output))


@app.command("dpo-experiment")
def dpo_experiment(preferences: Path, parent: Path, model: Path, factory_root: Path, suite: Path, output: Path):
    from .training import write_dpo_experiment
    show(write_dpo_experiment(preferences, parent, model, factory_root, suite, output))


@app.command("compare")
def compare(output: Path, runs: list[Path] = typer.Option(...)):
    from .evaluation import comparison_report
    show(comparison_report(runs, output))


@app.command("score-run")
def score_run(workspace: Path, suite: Path, run: Path, version: str, output: Path, teacher_config: Path):
    from .evaluation import score_run as run_score
    with writer_lock(workspace), Store(workspace) as store:
        show(run_score(store, teacher_at(store, teacher_config), suite, run, version, output))


@app.command("repair")
def repair(workspace: Path, record: Path, actual_responses: Path, response_id: str, teacher_config: Path):
    from .repair import import_repair
    with writer_lock(workspace), Store(workspace) as store:
        show(import_repair(store, teacher_at(store, teacher_config), record, actual_responses, response_id))


@app.command("collect-sources")
def collect_sources(workspace: Path, manifest: Path):
    from .sources import collect_sources as run
    with writer_lock(workspace), Store(workspace) as store:
        show(run(store, manifest))


@app.command("select-source-clips")
def select_source_clips(workspace: Path, teacher_config: Path, per_source: int = 0):
    from .sources import select_candidates
    with writer_lock(workspace), Store(workspace) as store:
        show(select_candidates(store, teacher_at(store, teacher_config), per_source))


@app.command("source-review")
def source_review(workspace: Path, output: Path):
    from .sources import source_review as run
    with writer_lock(workspace), Store(workspace) as store:
        show(run(store, output))


@app.command("import-source-review")
def import_source_review(workspace: Path, bundle: Path, labels: Path):
    from .sources import import_source_review as run
    with writer_lock(workspace), Store(workspace) as store:
        show(run(store, bundle, labels))


@app.command("source-persona")
def source_persona(workspace: Path, base_id: str = "isekaijoucho-evidence-v1"):
    from .sources import build_source_persona
    with writer_lock(workspace), Store(workspace) as store:
        show(build_source_persona(store, base_id))


@app.command("pilot-preflight")
def pilot_preflight(workspace: Path, recipe: Path):
    from .pilot import preflight
    with writer_lock(workspace), Store(workspace) as store:
        show(preflight(store, recipe_at(recipe)))


@app.command("status")
def status(workspace: Path, recipe: Path | None = None):
    from .pilot import progress
    with Store(workspace, read_only=True) as store:
        if recipe:
            from .audit import teacher_statistics
            config = recipe_at(recipe)
            from .character_build import production_status
            show({**progress(store, config, persist=False),
                  **(production_status(store, config) if config.production else {}),
                  "teacher_usage": teacher_statistics(store, config.id),
                  "planning_technical_failures": sum(r["recipe_id"] == config.id
                                                     for r in store.objects("planning_technical_failure")),
                  "open_quality_issues": [r for r in store.objects("quality_issue") if r["recipe_id"] == config.id
                                          and r.get("release_blocking") and r.get("status") == "open"]})
            return
        show({"objects": {row[0]: row[1] for row in store.connection.execute(
            "SELECT kind,count(*) FROM objects GROUP BY kind")},
              "stages": [dict(row) for row in store.connection.execute(
                  "SELECT stage,status,count(*) AS count FROM stages GROUP BY stage,status")],
              "retired_evaluations": sorted(store.used_evaluations())})


@app.command("throughput-report")
def throughput_report(workspace: Path, recipe: Path, output: Path | None = None):
    """Report actual execution wall time, requests, packing and repair savings."""
    from .performance import report
    with Store(workspace, read_only=True) as store:
        result = report(store, recipe_at(recipe))
    if output:
        write_json(output, result)
    show(result)


@app.command("pilot-audit")
def pilot_audit(workspace: Path, recipe: Path, target_count: int = 12,
                factory_python: Path | None = None, model: Path | None = None, output: Path | None = None):
    """审核 12/24/60/120 段检查点；保持逻辑对话、训练片段和实际监督标签分离。"""
    from .audit import audit_pilot
    with Store(workspace) as store:
        show(audit_pilot(store, recipe_at(recipe), target_count, factory_python, model, output))


@app.command("reuse-plans")
def reuse_plans(workspace: Path, source_recipe: Path, recipe: Path, teacher_config: Path,
                persona_id: str = "isekaijoucho-evidence-v1"):
    """仅生成代码改变时，追溯复用输入和规划审核均未改变的情境；不复用对话。"""
    from .plan_versions import reuse_plans as run
    with writer_lock(workspace), Store(workspace) as store:
        show(run(store, recipe_at(source_recipe), recipe_at(recipe), teacher_at(store, teacher_config), persona_id))


@app.command("carry-reviewed-data")
def carry_reviewed_data(workspace: Path, source_recipe: Path, recipe: Path, teacher_config: Path,
                        persona_id: str = "isekaijoucho-evidence-v1", review_limit: int | None = None):
    """仅规划代码改变时核验未受影响的数据；正文保持原样并重新独立审核。"""
    from .data_versions import carry_reviewed_data as run
    if review_limit is not None and review_limit < 0:
        raise typer.BadParameter("--review-limit 不能小于零")
    with writer_lock(workspace), Store(workspace) as store:
        show(run(store, recipe_at(source_recipe), recipe_at(recipe), teacher_at(store, teacher_config),
                 persona_id, review_limit))


@app.command("freeze-no-identity-eval")
def freeze_no_identity_eval(workspace: Path, output: Path, regression: Path, teacher_config: Path,
                            purpose: str = "development", counterpart: Path | None = None,
                            behavior_id: str = "custom_strict_v1-artistic_v1", concurrency: int = 1):
    """教师构建独立用户测试；主集 100 段无提示，附加 20 段纯情境和 100 项通用回归。"""
    from .identity_evaluation import freeze_suite
    with writer_lock(workspace), Store(workspace) as store:
        show(freeze_suite(store, teacher_at(store, teacher_config), output, regression,
                          purpose=purpose, behavior_id=behavior_id, counterpart=counterpart,
                          concurrency=concurrency))


@app.command("project-student-inputs")
def project_student_inputs(workspace: Path, output: Path, releases: list[Path] = typer.Option(..., "--release")):
    """按来源谱系去重旧数据并生成未审核学生候选；优先传 R15，不继承旧审核。"""
    from .input_migration import prepare_candidates
    with Store(workspace, read_only=True) as store:
        show(prepare_candidates(store, releases, output))


@app.command("no-identity-experiments")
def no_identity_experiments(workspace: Path, release: Path, factory_root: Path, model: Path, suite: Path,
                            output: Path, calibration_id: str, parent: Path,
                            heldout_suite: Path = typer.Option(..., "--heldout-suite")):
    """生成底座新训/v9 续训两路匹配 SFT 配置；不会启动训练。"""
    from .identity_training import write_experiments
    with Store(workspace, read_only=True) as store:
        show(write_experiments(store, release, factory_root, model, suite, output, calibration_id, parent,
                               heldout_suite=heldout_suite))


@app.command("score-no-identity")
def score_no_identity(workspace: Path, suite: Path, run: Path, output: Path, version: str,
                      teacher_config: Path, section: str = "primary"):
    """审核真实无提示输入与逐轮输出；section 为 primary/context/regression。"""
    from .identity_scoring import CASE_FILES, score_run
    if section not in CASE_FILES:
        raise typer.BadParameter("--section 必须是 primary、context 或 regression")
    with writer_lock(workspace), Store(workspace) as store:
        show(score_run(store, teacher_at(store, teacher_config), suite, run, output, version, section))


@app.command("identity-blind-review")
def identity_blind_review(suite: Path, candidate: Path, baseline: Path, output: Path, v9_adapter_sha256: str):
    """导出真实候选与 v9 的 40 对回复、8 段长对话，供人工盲评。"""
    from .identity_comparison import prepare_blind
    show(prepare_blind(suite, candidate, baseline, output, v9_adapter_sha256))


@app.command("select-no-identity-checkpoint")
def select_no_identity_checkpoint(experiments: Path, candidates: Path, output: Path):
    """仅用开发评测及该检查点真实验证损失选择两路 SFT 候选，不晋升模型。"""
    from .identity_selection import select_checkpoint
    show(select_checkpoint(experiments, candidates, output))


@app.command("import-identity-blind")
def import_identity_blind(bundle: Path, labels: Path, output: Path):
    """导入真实人工选择和理由；缺失项不能自动补全。"""
    from .identity_comparison import import_blind
    show(import_blind(bundle, labels, output))


@app.command("compare-no-identity")
def compare_no_identity(primary: Path, context: Path, regression: Path, baseline_regression: Path,
                        output: Path, human: Path | None = None):
    """用独立无提示测试验收；缺失人工或基线证据不能判通过，不切换当前模型。"""
    from .identity_comparison import comparison
    show(comparison(primary, context, regression, baseline_regression, output, human))


if __name__ == "__main__":
    app()
