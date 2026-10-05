"""Validated, person-independent dialogue recipes."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, model_validator

from .models import StrictModel


class LyricPolicy(StrictModel):
    enabled: bool = False
    max_line_uses: int = Field(default=5, ge=1)
    suffix: str = "\n♪ "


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
        if not self.lyrics.suffix.startswith("\n") or not self.lyrics.suffix.strip():
            raise ValueError("Lyric suffix must begin on a new line")
        return self


def load_recipe(path=None, target=None):
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) if path else {}
    recipe = Recipe.model_validate(data)
    if target is not None:
        recipe = Recipe.model_validate(recipe.model_dump() | {"target": target})
    return recipe
