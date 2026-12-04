"""Contracts shared by generation, release and inference adapters."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import Field, model_serializer, model_validator

from ..models import StrictModel, digest

Split = Literal["train", "validation", "test"]
Category = Literal["alignment", "knowledge", "reaction", "memory", "general"]


class Transform(StrictModel):
    operation: Literal["original", "translation", "rewrite", "simulation", "repair"]
    parent_ids: list[str]
    actor: str
    prompt_hash: str | None = None


class CanonEvidence(StrictModel):
    """Character access to a source, separate from its publication date."""
    character_id: str
    scene_id: str
    branch_id: str
    chapter: int | None = Field(default=None, ge=0)
    known_at_chapter: int | None = Field(default=None, ge=0)
    event_time: str | None = None
    knowledge_status: Literal["experienced", "explicitly_known", "reported", "inferred", "unknown"]
    known_from: list[str] = Field(default_factory=list)
    access_reason: str
    source_line: int = Field(ge=1)


class VoiceAnchor(StrictModel):
    source_id: str = Field(min_length=1)
    quote: str = Field(min_length=1)
    source_line: int = Field(ge=1)


class VoiceFacet(StrictModel):
    """An editorial interpretation of several scenes, never a new canon fact."""
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    when: str = Field(min_length=1)
    guidance: str = Field(min_length=1)
    avoid: str = Field(min_length=1)
    limitations: str = Field(min_length=1)
    anchors: list[VoiceAnchor] = Field(min_length=2)


class CharacterPack(StrictModel):
    schema_version: Literal["character/1"] = "character/1"
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    character_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    name: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    kind: Literal["real_person", "fictional"]
    language: str = "zh"
    world: str
    canon_cutoff: str
    canon_cutoff_chapter: int | None = Field(default=None, ge=0)
    default_interlocutor: str
    expression_rules: list[str] = Field(min_length=1)
    boundaries: list[str] = Field(min_length=1)
    behavior_id: str
    persona_id: str
    scenario_families: dict[Split, list[str]]
    evaluation_topics: dict[str, list[str]]
    boundary_fraction: float = Field(default=.2, ge=0, le=1)
    voice_facets: list[VoiceFacet] = Field(default_factory=list)
    required_reply_terms: list[str] = Field(default_factory=list)
    delivery_strategy: Literal["source_choice_v1", "source_choice_v2", "source_choice_v3"] | None = None
    conversation_strategy: Literal["responsive_user_v1"] | None = None
    address_consistency: Literal["single_interlocutor_zh_v1"] | None = None

    @model_serializer(mode="wrap")
    def canonical_optional_fields(self, handler):
        data = handler(self)
        if not self.voice_facets:
            data.pop("voice_facets", None)
        if not self.required_reply_terms:
            data.pop("required_reply_terms", None)
        if self.delivery_strategy is None:
            data.pop("delivery_strategy", None)
        if self.conversation_strategy is None:
            data.pop("conversation_strategy", None)
        if self.address_consistency is None:
            data.pop("address_consistency", None)
        return data

    @model_validator(mode="after")
    def complete(self):
        if (any(not term.strip() or term != term.strip() for term in self.required_reply_terms)
                or len(set(self.required_reply_terms)) != len(self.required_reply_terms)):
            raise ValueError("Required reply terms must be nonblank, trimmed and unique")
        if self.delivery_strategy and not self.voice_facets:
            raise ValueError("Separate delivery strategy requires a voice profile")
        if len({f.id for f in self.voice_facets}) != len(self.voice_facets):
            raise ValueError("Voice facet IDs must be unique")
        if any(not self.scenario_families.get(s) for s in ("train", "validation")):
            raise ValueError("Character requires separate train and validation scene families")
        if set(self.scenario_families["train"]) & set(self.scenario_families["validation"]):
            raise ValueError("Character scene families must be split before generation")
        if any(len(self.evaluation_topics.get(s, [])) < 20 for s in ("development", "heldout")):
            raise ValueError("Character requires at least twenty topics per evaluation partition")
        if set(self.evaluation_topics["development"]) & set(self.evaluation_topics["heldout"]):
            raise ValueError("Evaluation topics overlap")
        return self

    @property
    def fingerprint(self):
        return digest(self.model_dump(mode="json"))


class EvidenceItem(StrictModel):
    schema_version: Literal["loom/1"] = "loom/1"
    id: str
    document_id: str
    version_id: str
    source_sha256: str
    url: str
    source_type: str
    source_ids: list[str]
    quote: str
    meaning: str
    language: str = "ja"
    speaker: str | None = None
    attribution: str
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    context_before: str = ""
    context_after: str = ""
    preceding_question: str | None = None
    addressee_quote: str | None = None
    published_at: str | None = None
    time_locator: str | None = None
    auto_captions: bool = False
    uses: list[Literal["fact", "expression", "reaction", "lyrics", "discovery"]]
    status: Literal["eligible", "needs_review"]
    human_verification: str | None = None
    agent_verification: str | None = None
    canon: CanonEvidence | None = None
    fact_topic: str | None = None
    response_topics: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    group_ids: list[str]
    split: Split
    lineage: list[Transform]

    @model_serializer(mode="wrap")
    def canonical_optional_fields(self, handler):
        data = handler(self)
        if self.addressee_quote is None:
            data.pop("addressee_quote", None)
        if self.human_verification is None:
            data.pop("human_verification", None)
        if self.agent_verification is None:
            data.pop("agent_verification", None)
        if self.canon is None:
            data.pop("canon", None)
        if self.fact_topic is None:
            data.pop("fact_topic", None)
        if not self.response_topics:
            data.pop("response_topics", None)
        return data

    @model_validator(mode="after")
    def span(self):
        if self.end <= self.start or self.end - self.start != len(self.quote):
            raise ValueError("Evidence offsets must describe the exact quote")
        if self.human_verification and self.agent_verification:
            raise ValueError("Human and delegated agent source reviews must remain distinct")
        if self.agent_verification and (self.attribution != "first_person" or not self.speaker
                                        or not self.uses or set(self.uses) - {"expression", "reaction"}):
            raise ValueError("Delegated text review only supports attributed expression/reaction examples")
        if (self.auto_captions or self.attribution == "unknown") and self.status == "eligible" and not (
                self.human_verification or self.agent_verification):
            raise ValueError("Unverified captions/speaker require review")
        if self.status == "eligible" and set(self.uses) & {"expression", "reaction"} and not self.speaker:
            raise ValueError("Expression/reaction evidence requires an identified speaker")
        return self


class InteractionFragment(StrictModel):
    id: str
    evidence_id: str
    question: str | None
    reply: str
    before: str
    after: str
    speaker: str | None
    occasion: str
    locator: str
    question_origin: Literal["source_field", "recovered_exact", "missing"]
    translation_zh: str | None = None
    lineage: list[Transform]


class PersonaEntry(StrictModel):
    id: str
    kind: Literal["fact", "experience", "expression", "reaction", "boundary"]
    statement: str
    situation: str
    evidence_ids: list[str]
    limitations: str


class PersonaSpec(StrictModel):
    id: str
    name: str
    language: str = "zh"
    entries: list[PersonaEntry]
    unknown_boundaries: list[str]
    evidence_snapshot: str


class UserStyleCriterion(StrictModel):
    id: str = Field(min_length=1)
    source_pair_id: str = Field(min_length=1)
    user_statement: str = Field(min_length=1)
    guidance: str = Field(min_length=1)


class UserStyleProfile(StrictModel):
    """Human customization, kept separate from evidence about the performer."""
    id: str = Field(min_length=1)
    scope: Literal["user_customization"] = "user_customization"
    feedback_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    explanation_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    criteria: list[UserStyleCriterion] = Field(min_length=1)
    limitations: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_criteria(self):
        if len({c.id for c in self.criteria}) != len(self.criteria):
            raise ValueError("Duplicate user style criterion")
        return self


class BehaviorPack(StrictModel):
    id: str
    self_reference: str | None
    lyric_policy: Literal["recognizable_each_turn", "exact_suffix", "optional", "unknown"]
    song_library_sha256: str | None
    public_experience_each_turn: bool
    min_traits_each_turn: int = Field(ge=0)
    distinctive_trait_each_turn: bool
    identity: str
    language: str = "zh"
    historical_status: Literal["confirmed", "partially_known", "unknown"] = "confirmed"
    notes: list[str] = Field(default_factory=list)
    user_style: UserStyleProfile | None = None
    character_id: str | None = None
    expression_policy: Literal["contextual_v1"] | None = None

    @model_validator(mode="after")
    def contextual_rules(self):
        if self.expression_policy and (self.self_reference is not None or self.lyric_policy != "optional"
                or self.public_experience_each_turn or self.min_traits_each_turn or self.distinctive_trait_each_turn):
            raise ValueError("Contextual expression forbids per-turn marker, experience, lyric or trait quotas")
        return self

    @model_serializer(mode="wrap")
    def canonical_optional_fields(self, handler):
        data = handler(self)
        if self.expression_policy is None:
            data.pop("expression_policy", None)
        if self.user_style is None:
            data.pop("user_style", None)
        if self.character_id is None:
            data.pop("character_id", None)
        return data

    @property
    def fingerprint(self):
        return digest(self.model_dump(mode="json"))


class Memory(StrictModel):
    id: str
    text: str
    observed_at: datetime | None = None
    available_after_turn: int = Field(default=0, ge=0)
    supersedes: list[str] = Field(default_factory=list)
    status: Literal["confirmed", "uncertain", "retracted"] = "confirmed"


class AgentContext(StrictModel):
    current_time: datetime | None = None
    relationship: str | None = None
    memories: list[Memory] = Field(default_factory=list)
    scene: str | None = None
    supplemental_facts: list[str] = Field(default_factory=list)


class Message(StrictModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class ScenarioPlan(StrictModel):
    id: str
    split: Split
    category: Category
    family: str
    user_goal: str
    opening: str
    user_background: str
    emotional_cues: str
    development: list[str]
    ending: str
    turns: int = Field(ge=1, le=12)
    context: AgentContext
    evidence_ids: list[str]
    interaction_ids: list[str] = Field(default_factory=list)
    group_ids: list[str]
    behavior_id: str
    behavior_sha256: str
    song_ids: list[str]
    seed: int = 42
    history_skill: str | None = None
    run_fingerprint: str | None = None
    input_policy: Literal["no_identity_v1"] | None = None
    student_system_mode: Literal["empty", "context_only"] | None = None
    identity_focus: Literal["confirm", "refuse_switch"] | None = None
    character_id: str | None = None
    boundary_focus: Literal["future", "absent", "false_event", "out_of_world"] | None = None
    scene_mode: Literal["daily", "task", "knowledge"] | None = None
    primary_fact_id: str | None = None
    interlocutor: Literal["default", "stranger"] | None = None

    @model_serializer(mode="wrap")
    def canonical_optional_fields(self, handler):
        data = handler(self)
        for key in ("history_skill", "run_fingerprint", "input_policy", "student_system_mode", "identity_focus",
                    "character_id", "boundary_focus", "scene_mode", "primary_fact_id", "interlocutor"):
            if getattr(self, key) is None:
                data.pop(key, None)
        return data

    @model_validator(mode="after")
    def student_input_contract(self):
        if self.character_id and (self.input_policy != "no_identity_v1" or self.student_system_mode != "empty"):
            raise ValueError("Character v1 plans require empty system inputs")
        if self.input_policy is None:
            if self.student_system_mode is not None or self.identity_focus is not None:
                raise ValueError("Student input metadata requires a versioned input policy")
        elif self.student_system_mode is None:
            raise ValueError("No-identity plans require an explicit student_system_mode")
        elif self.student_system_mode == "empty" and self.context != AgentContext():
            raise ValueError("Empty-input plans cannot depend on hidden agent context")
        return self


class Claim(StrictModel):
    text: str
    evidence_ids: list[str]


class TurnAnnotation(StrictModel):
    assistant_index: int = Field(ge=0)
    public_claims: list[Claim]
    lyric_song_id: str | None
    lyric_text: str | None
    traits: list[str]
    distinctive_trait: str | None
    simulated_reaction: bool = True


class Review(StrictModel):
    reviewer: str
    model: str | None
    prompt_sha256: str
    same_source_judge: bool
    human: bool = False
    factual_support: bool
    reaction_fit: bool
    body_style: bool
    continuity: bool
    customization: bool
    chinese_naturalness: bool
    responsive: bool
    reasons: list[str]
    unsupported_claims: list[str]

    @property
    def accepted(self):
        return all((self.factual_support, self.reaction_fit, self.body_style, self.continuity,
                    self.customization, self.chinese_naturalness, self.responsive)) and not self.unsupported_claims


class DialogueRecord(StrictModel):
    schema_version: Literal["loom/1"] = "loom/1"
    id: str
    plan: ScenarioPlan
    messages: list[Message]
    supervised_assistant_indices: list[int]
    annotations: list[TurnAnnotation]
    lineage: list[Transform]
    generation_call_ids: list[str]
    persona_sha256: str | None = None
    conversation_id: str | None = None
    reviews: list[Review] = Field(default_factory=list)
    failure_case_ids: list[str] = Field(default_factory=list)

    @model_serializer(mode="wrap")
    def canonical_optional_fields(self, handler):
        data = handler(self)
        for key in ("persona_sha256", "conversation_id"):
            if getattr(self, key) is None:
                data.pop(key, None)
        return data

    @model_validator(mode="after")
    def turns_valid(self):
        offset = int(bool(self.messages and self.messages[0].role == "system"))
        dialogue = self.messages[offset:]
        if not dialogue or len(dialogue) % 2:
            raise ValueError("A dialogue must contain complete user/assistant turns")
        for i, message in enumerate(dialogue):
            if message.role != ("user" if i % 2 == 0 else "assistant"):
                raise ValueError("Messages must alternate after the optional system message")
        n = len(dialogue) // 2
        targets = self.supervised_assistant_indices
        if not targets or targets != sorted(set(targets)) or any(i >= n or i < 0 for i in targets):
            raise ValueError("Invalid supervision targets")
        if [a.assistant_index for a in self.annotations] != list(range(n)):
            raise ValueError("Every assistant turn needs separate annotations")
        if n != self.plan.turns:
            raise ValueError("Partial conversation cannot become a completed record")
        return self


class DatasetRelease(StrictModel):
    schema_version: Literal["loom/1"] = "loom/1"
    id: str
    behavior_id: str
    behavior_sha256: str
    persona_sha256: str
    recipe_sha256: str
    files: dict[str, str]
    counts: dict[str, int]
    targets: dict[str, int]
    complete: bool
    audit_status: Literal["candidate", "awaiting_human_calibration", "awaiting_agent_calibration", "calibrated", "training_ready"]
    statistics: dict
    created_at: str


class PilotPolicy(StrictModel):
    """Explicit opt-in: old releases retain their byte-stable contracts."""
    natural_interactions: dict[Split, int] = Field(default_factory=lambda: {"train": 20, "validation": 4})
    natural_sources: dict[Split, int] = Field(default_factory=lambda: {"train": 4, "validation": 2})
    natural_dialogues: dict[Split, int] = Field(default_factory=lambda: {"train": 40, "validation": 8})
    natural_alignment: dict[Split, int] = Field(default_factory=lambda: {"train": 10, "validation": 2})
    max_interaction_uses: int = Field(default=3, ge=1)
    technical_retries: int = Field(default=3, ge=0, le=3)
    consecutive_failure_limit: int = Field(default=5, ge=1)
    reserved_suite: str
    require_turn_review: bool = True
    require_factory_encoding: bool = True


class EfficiencyPolicy(StrictModel):
    version: Literal["character-efficiency/1", "character-efficiency/2"] = "character-efficiency/1"
    fact_candidates: int = Field(default=6, ge=3, le=6)
    expression_anchors: int = Field(default=4, ge=2, le=8)
    pilot_calls: int = Field(default=150, ge=1)
    pilot_input_tokens: int = Field(default=2500000, ge=1)
    total_calls: int = Field(default=1500, ge=1)
    total_input_tokens: int = Field(default=25000000, ge=1)
    ordinary_second_review_percent: int = Field(default=10, ge=0, le=100)
    purpose_effort: dict[str, Literal["low", "medium", "high"]] = Field(default_factory=lambda: {
        "user_turn": "low", "pilot_plan": "medium", "pilot_plan_fit": "medium",
        "pilot_plan_fit_batch": "medium", "pilot_plan_repair": "medium"})


class OptimizationPolicy(StrictModel):
    prompt_profile: Literal["legacy_v1", "compact_v1"] = "compact_v1"
    suffix_repair: bool = True
    early_checks: bool = True
    efficiency: EfficiencyPolicy | None = None

    @model_serializer(mode="wrap")
    def canonical_optional_fields(self, handler):
        data = handler(self)
        if self.efficiency is None:
            data.pop("efficiency", None)
        return data


class StudentInputPolicy(StrictModel):
    """Teacher-only role instructions are never part of the student input."""
    version: Literal["no_identity_v1"] = "no_identity_v1"
    empty_fraction: float = Field(default=.7, ge=0, le=1)
    identity_probe_fraction: float = Field(default=.1, ge=0, le=1)
    identity_refusal_fraction: float = Field(default=.1, ge=0, le=1)

    @model_validator(mode="after")
    def non_overlapping_focus(self):
        if self.identity_probe_fraction + self.identity_refusal_fraction > 1:
            raise ValueError("Identity focus quotas cannot exceed the conversation count")
        return self


class CharacterProductionPolicy(StrictModel):
    """Explicit production requirements; absent on historical recipes."""
    version: Literal["character-production/1", "character-production/2", "character-production/3"] = "character-production/1"
    fact_minimums: dict[Split, int] = Field(default_factory=lambda: {"train": 40, "validation": 12, "test": 8})
    minimum_train_groups: int = Field(default=8, ge=1)
    required_fact_topics: list[str] = Field(min_length=1)
    primary_fact_max_uses: int = Field(default=3, ge=1, le=3)
    scene_families: dict[Split, dict[str, list[str]]]
    excluded_openings: list[str] = Field(default_factory=list)
    pilot_first_pass_minimum: int = Field(default=10, ge=10, le=12)
    reviewer: Literal["human", "agent"] = "agent"

    @model_validator(mode="after")
    def valid(self):
        if set(self.fact_minimums) != {"train", "validation", "test"} or any(
                self.fact_minimums.get(s, 0) < n for s, n in {"train": 40, "validation": 12, "test": 8}.items()):
            raise ValueError("Production needs positive fact coverage for every source partition")
        if set(self.scene_families) != {"train", "validation"}:
            raise ValueError("Production needs train and validation scene families")
        for modes in self.scene_families.values():
            if set(modes) != {"daily", "task", "knowledge"} or any(not v for v in modes.values()):
                raise ValueError("Production needs separate daily/task/knowledge families")
        return self


class Recipe(StrictModel):
    id: str = "custom_strict_v1-pilot"
    behavior_id: str = "custom_strict_v1"
    targets: dict[Split, int] = Field(default_factory=lambda: {"train": 100, "validation": 20})
    token_mixture: dict[Category, float] = Field(default_factory=lambda: {
        "alignment": .2, "knowledge": .2, "reaction": .3, "memory": .2, "general": .1})
    planned_count_weights: dict[Category, float] | None = None
    turn_mixture: dict[str, float] = Field(default_factory=lambda: {"1": .2, "2-6": .6, "7-12": .2})
    cutoff_len: int = 4096
    seed: int = 42
    max_attempts_per_slot: int = 3
    calibration_pairs: int = 40
    calibration_dialogues: int = 8
    pilot: PilotPolicy | None = None
    optimization: OptimizationPolicy | None = None
    input_policy: StudentInputPolicy | None = None
    character_id: str | None = None
    scenario_families: dict[Split, list[str]] | None = None
    boundary_fraction: float | None = Field(default=None, ge=0, le=1)
    production: CharacterProductionPolicy | None = None

    @model_serializer(mode="wrap")
    def canonical_optional_fields(self, handler):
        data = handler(self)
        if self.planned_count_weights is None:
            data.pop("planned_count_weights", None)
        if self.pilot is None:
            data.pop("pilot", None)
        if self.optimization is None:
            data.pop("optimization", None)
        if self.input_policy is None:
            data.pop("input_policy", None)
        for key in ("character_id", "scenario_families", "boundary_fraction", "production"):
            if getattr(self, key) is None:
                data.pop(key, None)
        return data

    @model_validator(mode="after")
    def proportions(self):
        if self.production:
            allowed = ({"train": 100, "validation": 20}, {"train": 300, "validation": 60}) if (
                self.production.version == "character-production/3") else ({"train": 300, "validation": 60},)
            if not self.character_id or self.targets not in allowed:
                raise ValueError("Character production requires a 300/60 character recipe")
            if self.production.version == "character-production/3" and not (
                    self.optimization and self.optimization.efficiency):
                raise ValueError("Production v3 requires the versioned efficiency protocol")
            if self.planned_count_weights is not None:
                raise ValueError("Production quotas count logical dialogues, not estimated tokens")
            if (not self.optimization or self.max_attempts_per_slot != 3 or self.cutoff_len != 4096
                    or self.seed != 42 or self.calibration_pairs != 40 or self.calibration_dialogues != 8):
                raise ValueError("Production v1 requires the fixed optimization, attempts, length, seed and audit budget")
            for split, modes in self.production.scene_families.items():
                families = [name for values in modes.values() for name in values]
                if len(families) != len(set(families)) or set(families) != set(
                        (self.scenario_families or {}).get(split, [])):
                    raise ValueError("Production mode families must partition the character families")
        if self.character_id and self.boundary_fraction is None:
            raise ValueError("Character recipe requires explicit boundary coverage")
        if self.character_id and (not self.input_policy or self.input_policy.empty_fraction != 1):
            raise ValueError("Character v1 requires entirely system-free student inputs")
        if self.character_id and (not self.scenario_families or any(
                not self.scenario_families.get(s) for s in self.targets)):
            raise ValueError("Character recipe requires scene families for each split")
        if self.input_policy and not self.pilot:
            raise ValueError("No-identity generation requires the audited pilot pipeline")
        if self.optimization and not self.pilot:
            raise ValueError("Optimization requires an explicit pilot recipe")
        if self.max_attempts_per_slot < 1 or self.cutoff_len < 128:
            raise ValueError("Invalid generation attempt or length limit")
        if any(n < 1 for n in self.targets.values()) or self.targets.get("test"):
            raise ValueError("Generation targets are positive train/validation counts only")
        if self.planned_count_weights and set(self.planned_count_weights) != set(self.token_mixture):
            raise ValueError("Count calibration must cover every token category")
        if not set(self.turn_mixture) <= {"1", "2-6", "7-12"}:
            raise ValueError("Turn mixture uses only the supported buckets: 1, 2-6, 7-12")
        if self.pilot:
            if self.max_attempts_per_slot > 3:
                raise ValueError("Pilot allows at most three semantic attempts")
            for quota in (self.pilot.natural_interactions, self.pilot.natural_sources,
                          self.pilot.natural_dialogues, self.pilot.natural_alignment):
                if not set(quota) <= set(self.targets) or any(n < 0 for n in quota.values()):
                    raise ValueError("Pilot quotas must be nonnegative and use the configured splits")
        for values in (self.token_mixture, self.turn_mixture, self.planned_count_weights or self.token_mixture):
            if any(v < 0 for v in values.values()) or abs(sum(values.values()) - 1) > 1e-8:
                raise ValueError("Mixture proportions must sum to one")
        return self
