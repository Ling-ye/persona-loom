"""Fail closed when a prompt-free dataset or evaluation gains role instructions."""
import json

POLICY = "no_identity_v1"


def validate_record_input(record, expected_policy=None):
    policy = record.get("input_policy")
    if expected_policy and policy != expected_policy:
        raise ValueError("Dataset contains a missing or mismatched student input policy")
    if policy is None:
        return
    if policy != POLICY:
        raise ValueError("Unknown student input policy")
    from persona_data.loom.context import render
    from persona_data.loom.contracts import AgentContext

    mode = record.get("student_system_mode")
    if mode not in {"empty", "context_only"} or "student_context" not in record:
        raise ValueError("Missing student context projection metadata")
    context = AgentContext.model_validate(record["student_context"])
    if mode == "empty" and context != AgentContext():
        raise ValueError("Empty student input cannot hide required context")
    expected = render(context, mode=mode)
    messages = record["messages"]
    systems = [m for m in messages if m["role"] == "system"]
    prefix = [expected.model_dump()] if expected else []
    if systems != prefix or messages[:len(prefix)] != prefix:
        raise ValueError("Student messages differ from their approved context projection")


def assert_inference_input(mode, messages, system, default_system):
    if mode not in {"empty", "context_only"}:
        return
    if default_system or any(m["role"] == "system" for m in messages):
        raise ValueError("No-identity evaluation detected an injected default system prompt")
    if mode == "empty":
        if system:
            raise ValueError("Empty-system evaluation detected a per-call system override")
        return
    if not system:
        return
    from persona_data.loom.context import CONTEXT_PROTOCOL, check_context_data
    end = "\n</agent_context>"
    if not system.startswith(CONTEXT_PROTOCOL) or not system.endswith(end):
        raise ValueError("Context-only evaluation requires the canonical context protocol")
    data = json.loads(system[len(CONTEXT_PROTOCOL):-len(end)])
    if not isinstance(data, dict) or set(data) - {"当前时间", "关系描述", "相关记忆", "当前场景", "补充事实"}:
        raise ValueError("Unexpected fields in student context")
    if system != CONTEXT_PROTOCOL + json.dumps(data, ensure_ascii=False, sort_keys=True) + end:
        raise ValueError("Noncanonical context-only system")
    check_context_data(data)
