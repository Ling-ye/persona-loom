from persona_loom.recording_selection import development_order, repeated_at_limit, whole_dialogue_order


def test_only_sustained_repetition_at_length_limit_counts():
    loop = "好，" * 140
    assert repeated_at_limit(loop, "length", 384, 384)
    assert repeated_at_limit("我想说" + "没有，没有的，" * 55, "length", 384, 384)
    assert not repeated_at_limit(loop, "stop", 384, 384)
    assert not repeated_at_limit(loop, "length", 100, 384)
    assert not repeated_at_limit("".join(chr(0x4e00 + i) for i in range(130)), "length", 384, 384)


def test_development_ties_use_quality_before_loss_and_step():
    best = dict(repeat_cap_cases=0, usable_cases=8, all_cap_cases=1, validation_loss=3.2, step=80)
    for change in [dict(repeat_cap_cases=1, usable_cases=10), dict(usable_cases=7),
                   dict(all_cap_cases=2), dict(validation_loss=3.3), dict(step=160)]:
        assert development_order(best) < development_order({**best, **change})


def test_whole_dialogues_take_priority_then_use_existing_tiebreaks():
    first = dict(whole_dialogue_cases=2, repeat_cap_cases=1, usable_cases=5,
                 all_cap_cases=1, validation_loss=3.3, step=80)
    fewer_complete = {**first, "whole_dialogue_cases": 1, "repeat_cap_cases": 0, "usable_cases": 8}
    fewer_loops = {**first, "repeat_cap_cases": 0}
    assert whole_dialogue_order(first) < whole_dialogue_order(fewer_complete)
    assert whole_dialogue_order(fewer_loops) < whole_dialogue_order(first)
