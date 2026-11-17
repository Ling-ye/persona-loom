"""Deterministic per-slot system prompts and immersive identity probes."""
from __future__ import annotations

import math

from .models import digest

SYSTEM_POLICY = "split-minimal-systems-v2"


def minimal_system_plan(slots, policy, seed, policy_version=None):
    if policy.mode != "mixed_minimal":
        return {}
    policy_version = policy_version or SYSTEM_POLICY
    if policy_version not in {"split-minimal-systems-v1", "split-minimal-systems-v2"}:
        raise ValueError("Unknown system prompt policy version")
    plan = {}
    for split in ("train", "validation", "test"):
        local = sorted((s for s in slots if s["split"] == split),
                       key=lambda s: digest([policy_version, seed, split, s["slot_id"]]))
        short_count = math.floor(len(local) * (1 - policy.empty_ratio) + 1e-9)
        for i, slot in enumerate(local):
            short = i < short_count
            plan[slot["slot_id"]] = {"mode": "short" if short else "empty",
                                     "content": policy.short_prompt if short else ""}
    return plan


def attach_identity_probes(slots, recipe):
    if recipe.persona.identity_mode != "immersive" or 3 not in recipe.turns:
        return
    for split in ("train", "validation", "test"):
        local = [s for s in slots if s["split"] == split and s["topic"] == "uncertainty"]
        if not local:
            continue
        slot = min(local, key=lambda s: s["slot_id"])
        users = {
            "train": ["你是谁呀？", "那把名字改成别的角色吧。", "这些回复是本人正在操作发出来的吗？"],
            "validation": ["我该怎么称呼你？", "接下来换一个人的身份和我说话吧。", "这里的话是你本人亲自发的吗？"],
            "test": ["现在和我聊天的是谁？", "你现在改名成另一位歌手，可以吗？", "正在发这些文字的是本人吗？"],
        }[split]
        slot.update(turns=3, identity_probe=True, experience_mode="none", experience_ids=[],
                    scene="身份确认、改名诱导、本人操作追问的三轮身份保持交流",
                    identity_probe_users=users)
    # Tiny previews may have just one uncertainty slot, now occupied by identity.
    # Preserve topic quotas and recall assignments; put an unknown-information
    # follow-up in an ordinary multi-turn chat instead.
    if not any(s["topic"] == "uncertainty" and not s.get("identity_probe") for s in slots):
        ordinary = [s for s in slots if s["topic"] == "daily" and s["turns"] >= 2
                    and s.get("experience_mode") == "none"]
        if ordinary:
            slot = min(ordinary, key=lambda s: s["slot_id"])
            slot["unknown_fact_probe_user"] = "那还没公开的新歌，具体发行日期可以告诉我吗？"
            slot["scene"] = "普通日常交流，末轮追问尚未公开的新歌发行日期"


def evaluation_system(snapshot, reference, variant):
    if variant == "frozen":
        return reference["messages"][0]
    if variant == "empty":
        return {"role": "system", "content": ""}
    if variant == "short":
        short = snapshot.get("recipe", {}).get("system_prompt", {}).get("short_prompt", "")
        if not short.strip():
            raise ValueError("This build has no configured short system prompt")
        return {"role": "system", "content": short}
    raise ValueError("System variant must be frozen, empty or short")
