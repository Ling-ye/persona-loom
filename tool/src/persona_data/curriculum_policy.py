"""Optional curriculum policies; legacy recipes keep their original behavior."""
from collections import Counter

from pydantic import Field, model_validator

from .models import StrictModel, digest
from .recipe import PersonaPolicy, SystemPromptPolicy
from .system_prompts import minimal_system_plan


class LyricFocusPolicy(StrictModel):
    enabled: bool = False
    min_train_uses: int = Field(default=10, ge=1)
    max_line_uses: int = Field(default=32, ge=1)
    enforce_minimum: bool = True

    @model_validator(mode='after')
    def valid_capacity(self):
        if self.enabled and self.min_train_uses > self.max_line_uses:
            raise ValueError('Focused-line minimum cannot exceed its maximum')
        return self


def apply_policies(slots, recipe, sources):
    policy = SystemPromptPolicy.model_validate(recipe.get('system_prompt', {}))
    prompts = minimal_system_plan(slots, policy, recipe['seed'])
    for slot in slots:
        if slot['slot_id'] in prompts:
            slot['system_prompt'] = prompts[slot['slot_id']]
    focus = LyricFocusPolicy.model_validate(recipe.get('lyric_focus', {}))
    if not focus.enabled:
        return {}
    order = sorted(sources['lines'], key=lambda x: digest([recipe['seed'], 'focus-lines-v1', x]))
    songs = [sources['lines'][key].get('song_id') for key in order]
    if not all(songs) or len(songs) != len(set(songs)):
        raise ValueError('Lyric focus needs exactly one attributed line per song')
    train_turns = sum(s['turns'] for s in slots if s['split'] == 'train')
    if focus.enforce_minimum and train_turns < len(order) * focus.min_train_uses:
        raise ValueError('Insufficient training replies for the focused-line minimum')
    all_turns = sum(s['turns'] for s in slots)
    if all_turns > len(order) * focus.max_line_uses:
        raise ValueError('Focused-line capacity is below the planned reply count')
    cursor = 0
    for split in ('train', 'validation'):
        for slot in (s for s in slots if s['split'] == split):
            chosen = [order[(cursor + i) % len(order)] for i in range(slot['turns'])]
            if len(set(chosen)) != len(chosen):
                raise ValueError('Focus bank cannot supply distinct lines for this dialogue')
            slot.update(lyric_ids=chosen, lyric_options=[[key] for key in chosen], lyric_focus=True)
            cursor += slot['turns']
    counts = Counter(key for s in slots if s['split'] == 'train' for key in s['lyric_ids'])
    return {'policy': focus.model_dump(), 'training_target_counts': dict(counts),
            'song_count': len(order), 'training_replies': train_turns, 'inference_whitelist': False}


def focus_audit(records, recipe, sources):
    focus = LyricFocusPolicy.model_validate(recipe.get('lyric_focus', {}))
    if not focus.enabled:
        return {'enabled': False, 'passed': True}
    train = Counter(t['lyric_id'] for row in records if row['split'] == 'train'
                    for t in row['candidate']['turns'])
    all_uses = Counter(t['lyric_id'] for row in records for t in row['candidate']['turns'])
    under = {key: train[key] for key in sources['lines'] if train[key] < focus.min_train_uses}
    over = {key: count for key, count in all_uses.items() if count > focus.max_line_uses}
    return {'enabled': True, 'passed': not over and (not focus.enforce_minimum or not under),
            'training_counts': dict(train), 'all_counts': dict(all_uses), 'under_minimum': under,
            'over_maximum': over, 'minimum_enforced': focus.enforce_minimum,
            'inference_whitelist': False}


def acceptance_errors(candidate, accepted, recipe):
    focus = LyricFocusPolicy.model_validate(recipe.get('lyric_focus', {}))
    if not focus.enabled:
        return []
    counts = Counter(t['lyric_id'] for row in accepted for t in row['candidate']['turns'])
    counts.update(t.lyric_id for t in candidate.turns)
    return ['lyric_focus_maximum_exceeded'] if any(n > focus.max_line_uses for n in counts.values()) else []


def persona_policy(recipe):
    return PersonaPolicy.model_validate(recipe.get('persona', {}))
