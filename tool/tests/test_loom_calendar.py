"""Synthetic scenario dates agree with explicit descriptions of the current day."""
import pytest

from persona_data.loom.contracts import AgentContext
from persona_data.loom.planning import calendar_errors


@pytest.mark.parametrize("scene", ["周末傍晚的私聊", "星期天的聊天", "当前是周六晚上", "周二下午的私聊"])
def test_monday_does_not_become_weekend(scene):
    context = AgentContext(current_time="2026-10-19T18:30:00+08:00", scene=scene)
    assert calendar_errors(context)[0].startswith("scene_calendar_conflict:")


@pytest.mark.parametrize("scene", ["周一傍晚的私聊", "工作日晚间", "聊聊过去的周末", "下周末的出游计划讨论",
                                   "周末前一晚的聊天", "听用户复盘周末", "普通私聊"])
def test_past_and_future_weekend_topics_are_not_current_day_claims(scene):
    context = AgentContext(current_time="2026-10-19T18:30:00+08:00", scene=scene)
    assert not calendar_errors(context)


def test_weekend_date_and_missing_date():
    assert not calendar_errors(AgentContext(current_time="2026-10-18T18:30:00+08:00", scene="周末傍晚的私聊"))
    assert calendar_errors(AgentContext(current_time="2026-10-18T18:30:00+08:00", scene="工作日晚间"))
    assert not calendar_errors(AgentContext(scene="周末傍晚的私聊"))
