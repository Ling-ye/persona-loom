"""String parser adapted from ASTR-Script/jsonconvert.py (MIT).

Upstream: https://github.com/050644zf/ASTR-Script
Revision: 76ad08a1fd814e06980bdb43e19b59393553ce43
Copyright (c) 2023 Nightsky a.k.a 050644zf; see ASTR-LICENSE.

Retains the attribute grammar and Decision/Predicate link algorithm.
Changes: pure string API, explicit errors, empty/numeric attributes supported,
no asset/git/file operations or character-art inference.
"""
import re

REVISION = "76ad08a1fd814e06980bdb43e19b59393553ce43"
PROP = re.compile(r"^(?:\[(?P<prop>\w+).*?\])?(?P<content>.*)$")
PARAM = re.compile(r"""(?P<attr>\w+)\s*=\s*(?P<value>"[^"]*"|'[^']*'|[\w.-]+)""")


def reader(text):
    rows, current, used, errors = [], {}, {}, []
    for index, raw in enumerate(text.splitlines()):
        line = raw.strip()
        row = {"id": index, "prop": "comment", "attributes": {}}
        rows.append(row)
        if not line or line.startswith("//"):
            continue
        match = PROP.fullmatch(line)
        prop = (match["prop"] or "name").lower()
        row["prop"] = prop
        header = line[:line.find("]") + 1] if line.startswith("[") else ""
        attrs = {m["attr"].lower(): m["value"].strip("\"'") for m in PARAM.finditer(header)}
        row["attributes"] = attrs
        if prop in {"name", "multiline", "animtext"}:
            attrs["content"] = match["content"].strip()
        if prop == "decision":
            options, values = attrs.get("options", "").split(";"), attrs.get("values", "").split(";")
            row["targetLine"] = {}
            if not attrs.get("values") or len(options) != len(values) or len(set(values)) != len(values):
                errors.append(f"line {index + 1}: invalid Decision options/values")
                continue
            for value in values:
                key = "option" + value
                if key in current or key in used:
                    errors.append(f"line {index + 1}: overlapping option {value}")
                current[key] = index
                row["targetLine"][key] = ""
        elif prop == "predicate":
            refs = attrs.get("references") or ";".join(k.removeprefix("option") for k in used)
            attrs["references"] = refs
            for ref in refs.split(";"):
                key = "option" + ref
                if key in current:
                    decision = current.pop(key)
                    rows[decision]["targetLine"][key] = "line" + str(index)
                    used[key] = index
                    row["endOfOpt"] = False
                elif key in used:
                    previous = used.pop(key)
                    rows[previous]["targetLine"] = "line" + str(index)
                    row["endOfOpt"] = True
                else:
                    if ref:
                        errors.append(f"line {index + 1}: unresolved Predicate {ref}")
            # A single choice, or all choices sharing one predicate, is linear.
            # Older scripts omit an explicit merge for this very common form.
            for decision in rows:
                targets = decision.get("targetLine")
                if decision["prop"] == "decision" and targets and set(targets.values()) == {"line" + str(index)}:
                    row["shared"] = True
                    for key in targets:
                        used.pop(key, None)
    if current or used:
        errors.append("Unclosed Decision/Predicate branch")
    return {"storyList": rows, "OPTIONTRACE": not errors, "errors": errors}
