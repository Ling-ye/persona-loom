"""Lossless source locations and bounded, separate paths through story branches."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .vendor.astr import REVISION, reader


@dataclass(frozen=True)
class StoryLine:
    line: int
    start: int
    end: int
    speaker: str | None
    text: str
    kind: str
    branch: str


def parse_story(text, *, max_paths=128):
    parsed = reader(text)
    raw = text.splitlines(keepends=True)
    offsets, offset = [], 0
    for line in raw:
        offsets.append(offset)
        offset += len(line)
    rows, issues = parsed["storyList"], list(parsed["errors"])
    if issues:
        return {"parser_revision": REVISION, "paths": [], "issues": issues, "rows": rows}
    paths = []

    def traverse(index, lines, choices, ends):
        if len(paths) >= max_paths:
            raise ValueError("Branch path limit exceeded; review this scene without flattening")
        while index < len(rows):
            row, number = rows[index], index + 1
            prop, attrs = row["prop"], row["attributes"]
            if ends and index >= ends[-1]:
                ends = ends[:-1]
            if prop == "predicate":
                if ends:
                    index = ends[-1]
                    continue
                index += 1
                continue
            if prop == "decision":
                options, values = attrs["options"].split(";"), attrs["values"].split(";")
                for option, value in zip(options, values, strict=True):
                    target = int(row["targetLine"]["option" + value].removeprefix("line"))
                    end = rows[target].get("targetLine")
                    shared = rows[target].get("shared", False)
                    if not shared and (not isinstance(end, str) or not end):
                        raise ValueError(f"line {number}: missing branch merge")
                    end = int(end.removeprefix("line")) if not shared else None
                    if not index < target or (end is not None and (not target < end or (ends and end > ends[-1]))):
                        raise ValueError(f"line {number}: invalid/nested branch bounds")
                    choice = f"L{number}={value}"
                    start = offsets[index] + raw[index].index(option)
                    item = StoryLine(number, start, start + len(option), "博士", option, "decision", choice)
                    traverse(target + 1, lines + [item], choices + [choice], ends + [end] if end else ends)
                return
            content = attrs.get("content", "")
            if content:
                start = offsets[index] + raw[index].find(content)
                speaker = attrs.get("name") or None
                kind = "dialogue" if speaker else "narration"
                if prop == "multiline" and not speaker:
                    kind = "unknown"
                lines = lines + [StoryLine(number, start, start + len(content), speaker, content,
                                          kind, "/".join(choices) or "common")]
            index += 1
        if ends:
            raise ValueError("Unclosed branch path")
        paths.append({"id": "/".join(choices) or "common", "lines": [asdict(line) for line in lines]})

    try:
        traverse(0, [], [], [])
    except (KeyError, ValueError, IndexError) as exc:
        issues.append(str(exc))
        paths = []
    return {"parser_revision": REVISION, "paths": paths, "issues": issues, "rows": rows}


def extract_prts(html, *, story=False):
    """Read only MediaWiki content; never site navigation or global script tables."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    root = soup.select_one(".mw-parser-output") or soup.select_one("#mw-content-text")
    if root is None:
        raise ValueError("MediaWiki article body unavailable (login/JavaScript/error page)")
    revision = None
    match = re.search(r'(?:"wgRevisionId"\s*:\s*|oldid=)(\d+)', html)
    if match:
        revision = match[1]
    if story:
        blocks = [node.get_text("", strip=False) for node in root.select("pre, textarea, code")]
        blocks = [block for block in blocks if re.search(r"\[(?:name|Decision|decision)[=\s]", block)]
        if len(blocks) != 1:
            raise ValueError("Expected one raw story block; import the pinned raw script instead")
        return blocks[0], revision
    for node in root.select("script, style, nav, .navbox, .toc, .mw-editsection"):
        node.decompose()
    return root.get_text("\n", strip=True), revision
