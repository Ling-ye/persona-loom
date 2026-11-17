"""Validated, person-independent dialogue recipes."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, model_validator

from .experience import ExperiencePolicy
from .models import StrictModel


class PersonaPolicy(StrictModel):
    enabled: bool = False
    intensity: Literal["standard", "strong"] = "standard"
    self_reference: str = ""
    self_reference_mode: Literal["required", "contextual"] = "required"
    identity_mode: Literal["roleplay", "immersive"] = "roleplay"
    min_extra_markers_per_reply: int = Field(default=1, ge=0)
    habit_language: Literal["localized", "mixed"] = "localized"


class LyricPolicy(StrictModel):
    enabled: bool = False
    max_line_uses: int = Field(default=5, ge=1)
    suffix: str = "\n♪ "
    split_policy: Literal["grouped", "shared"] = "grouped"
    require_all_songs_in_train: bool = False
    task_weights: dict[str, int] = Field(default_factory=lambda: {"contextual": 100})


class SystemPromptPolicy(StrictModel):
    mode: Literal["full", "mixed_minimal"] = "full"
    empty_ratio: float = Field(default=.75, ge=0, le=1)
    short_prompt: str = ""

    @model_validator(mode="after")
    def validate_policy(self):
        if self.mode == "mixed_minimal" and not self.short_prompt.strip():
            raise ValueError("Mixed minimal systems require a short identity prompt")
        return self


class Recipe(StrictModel):
    schema_version: Literal[1] = 1
    name: str = "public-style"
    target: int = Field(default=100, ge=1)
    topics: dict[str, int] = Field(default_factory=lambda: {"daily": 60, "facts": 25, "uncertainty": 15})
    scenes: list[str] = Field(
        default_factory=lambda: [
            "casual conversation",
            "responding to praise",
            "disagreement",
            "explaining an interest",
            "uncertainty",
        ]
    )
    min_reply_chars: int = Field(default=1, ge=1)
    max_reply_chars: int = Field(default=1000, ge=1)
    turns: list[int] = Field(default_factory=lambda: [1, 2, 3])
    custom_instructions: list[str] = Field(default_factory=list)
    lyrics: LyricPolicy = Field(default_factory=LyricPolicy)
    persona: PersonaPolicy = Field(default_factory=PersonaPolicy)
    experience: ExperiencePolicy = Field(default_factory=ExperiencePolicy)
    system_prompt: SystemPromptPolicy = Field(default_factory=SystemPromptPolicy)
    organize_observed_dialogues: bool = True

    @model_validator(mode="after")
    def validate_recipe(self):
        if set(self.topics) - {"daily", "facts", "uncertainty"} or any(v < 0 for v in self.topics.values()):
            raise ValueError("Topics must be nonnegative daily/facts/uncertainty weights")
        if (
            not sum(self.topics.values())
            or not self.scenes
            or not self.turns
            or any(t < 1 or t > 8 for t in self.turns)
        ):
            raise ValueError("Require topics, scenes and 1-8 dialogue turns")
        if self.min_reply_chars > self.max_reply_chars:
            raise ValueError("Invalid reply length range")
        if self.experience.enabled and not self.experience.categories:
            raise ValueError("Enabled experiences require categories")
        if not self.lyrics.suffix.startswith("\n") or not self.lyrics.suffix.strip():
            raise ValueError("Lyric suffix must begin on a new line")
        if self.persona.enabled and not self.persona.self_reference.strip():
            raise ValueError("Enabled persona policy requires a self-reference")
        if self.persona.identity_mode == "immersive" and not self.persona.enabled:
            raise ValueError("Immersive identity requires an enabled persona")
        if self.persona.intensity == "strong" and (
            not self.persona.enabled or self.persona.min_extra_markers_per_reply < 2
        ):
            raise ValueError("Strong persona requires enabled policy and at least two markers")
        weights = self.lyrics.task_weights
        if (set(weights) - {"contextual", "request_song", "continue_song"}
                or not sum(weights.values()) or any(v < 0 for v in weights.values())):
            raise ValueError("Invalid singing task weights")
        if not self.lyrics.enabled and any(weights.get(k, 0) for k in ("request_song", "continue_song")):
            raise ValueError("Singing tasks require enabled lyrics")
        if self.lyrics.require_all_songs_in_train and self.lyrics.split_policy != "shared":
            raise ValueError("Complete training repertoire requires shared lyrics")
        return self


def load_recipe(path=None, target=None):
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) if path else {}
    recipe = Recipe.model_validate(data)
    if target is not None:
        recipe = Recipe.model_validate(recipe.model_dump() | {"target": target})
    return recipe
