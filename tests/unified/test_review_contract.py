import pytest
from pydantic import ValidationError

from persona_data.loom.generation import TurnVerdicts, complete_review_schema


def verdict(index, **updates):
    return dict(factual_support=True, reaction_fit=True, body_style=True, continuity=True,
        customization=True, chinese_naturalness=True, responsive=True, reasons=[], unsupported_claims=[],
        assistant_index=index, memory_consistency=True, history_used=[0],
        continuity_explanation="Uses the user's earlier information.", style_comparison=None, **updates)


def test_strict_review_cannot_claim_continuity_using_only_current_user():
    schema = complete_review_schema(TurnVerdicts, 2, strict_history=True)
    first, second = verdict(0), verdict(1)
    assert len(schema.model_validate({"turns": [first, second]}).turns) == 2
    with pytest.raises(ValidationError):
        schema.model_validate({"turns": [first, {**second, "history_used": [2]}]})
    with pytest.raises(ValidationError):
        schema.model_validate({"turns": [second]})
    # An honest negative verdict remains representable without invented history.
    negative = {**second, "continuity": False, "history_used": [], "reasons": ["No prior context used."]}
    assert not schema.model_validate({"turns": [first, negative]}).turns[1].continuity
