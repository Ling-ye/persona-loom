"""Versioned, offline evidence discovery for freely adapted lyrics.

This is deliberately separate from the frozen exact-line evaluator. Lexical
support is auditable; unsupported paraphrases/translation need semantic review.
An arbitrary singing marker is never proof of a connection to the source corpus.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from .free_singing_metrics import LyricCatalog, digest, normalize, validate_responses

VERSION = "recognizable-lyrics-2.0.1"
POLICY = {
    "location": "anywhere_in_assistant_response",
    "adaptations_allowed": ["partial_quote", "word_changes", "splice", "translation"],
    "reference_song_or_line_required": False,
    "exact_line_required": False,
    "singing_marker_required": False,
    "song_title_alone_sufficient": False,
    "explicitly_sung_whole_original_line": "accepted_including_short_lines_and_actual_title_choruses",
    "marker_alone_sufficient": False,
    "primary": "contains_at_least_one_lyric_recognizable_from_supplied_corpus",
    "local_recognition": "lexical_evidence_discovery_not_a_validated_semantic_judge",
    "unidentified_adaptations": "pending_semantic_review_not_automatically_fabricated",
    "minimum_fragment_chars": 8,
    "minimum_ascii_fragment_chars": 16,
    "edited_line_similarity": 0.75,
    "edited_line_coverage": 0.70,
    "splice_coverage": 0.70,
}
SINGING = re.compile(r"[♪♫♬]")
CUE = re.compile(r"(?:轻轻唱|轻轻哼|唱一句|哼一句|唱着|哼着|歌词|歌詞|唱|哼)\s*[:：]")
TITLED = re.compile(r"《[^》]+》|〈[^〉]+〉")


def key(text):
    return normalize(text).casefold()


def _minimum(text):
    return (POLICY["minimum_ascii_fragment_chars"] if text.isascii()
            else POLICY["minimum_fragment_chars"])


def _long_enough(text):
    return len(text) >= _minimum(text)


class RecognizableLyricCatalog:
    def __init__(self, library):
        self.exact = LyricCatalog(library)
        self.titles = {key(s["title"]) for s in library.get("songs", []) if s.get("title")}
        self.whole_lines = {}
        self.lines = []
        for text, sources in self.exact.raw.items():
            normalized = key(text)
            self.whole_lines.setdefault(normalized, []).extend(sources)
            # Title-only fragments are not independent evidence of singing.
            if normalized in self.titles or not _long_enough(normalized):
                continue
            self.lines.append((normalized, sources))

    @staticmethod
    def _evidence(sources, start, end, method, similarity=1.0):
        return [{"song_id": s["song_id"], "version_id": s.get("version_id"),
                 "line_number": s.get("line_number"), "source_text": s["text"],
                 "source_url": s.get("url"), "source_range_normalized": [start, end],
                 "method": method, "similarity_not_probability": round(similarity, 4)}
                for s in sources]

    def _recognize_segment(self, text, explicit):
        normalized = key(text)
        whole = self.whole_lines.get(normalized)
        if whole and (explicit or (len(normalized) >= 4 and normalized not in self.titles)):
            return {"text": text, "explicit_singing": explicit,
                    "local_status": "lexically_supported", "coverage_not_probability": 1.0,
                    "evidence": self._evidence(whole, 0, len(normalized), "whole_original_line"),
                    "suggestions": []}
        if not normalized or normalized in self.titles:
            return {"text": text, "explicit_singing": explicit,
                    "local_status": "not_identified", "evidence": [], "suggestions": []}
        supporting, suggestions, covered = [], [], set()
        for original, sources in self.lines:
            matcher = SequenceMatcher(None, normalized, original, autojunk=False)
            blocks = matcher.get_matching_blocks()[:-1]
            common = sum(b.size for b in blocks)
            longest = max((b.size for b in blocks), default=0)
            ratio = matcher.ratio()
            if original == normalized:
                supporting.extend(self._evidence(sources, 0, len(original), "whole_original_line"))
                covered.update(range(len(normalized)))
                continue
            # A substantial retained phrase is allowed, including inside prose.
            for block in blocks:
                fragment = normalized[block.a:block.a + block.size]
                if _long_enough(fragment) and fragment not in self.titles:
                    covered.update(range(block.a, block.a + block.size))
                    supporting.extend(self._evidence(sources, block.b, block.b + block.size,
                                                     "retained_original_fragment"))
            if (ratio >= POLICY["edited_line_similarity"]
                    and common >= _minimum(normalized)
                    and common / len(normalized) >= POLICY["edited_line_coverage"]
                    and longest >= 4):
                supporting.extend(self._evidence(sources, 0, len(original), "edited_original_line", ratio))
                covered.update(range(len(normalized)))
            if explicit and ratio >= 0.35:
                suggestions.append({"similarity_not_probability": round(ratio, 4),
                                    "sources": self._evidence(sources, 0, len(original),
                                                              "review_candidate_only", ratio)})
        coverage = len(covered) / len(normalized)
        # Lyrics explicitly marked as a long adapted segment need substantial
        # coverage; a small copied fragment cannot authenticate a fabricated song.
        supported = bool(supporting) and (not explicit or coverage >= POLICY["splice_coverage"])
        return {"text": text, "explicit_singing": explicit,
                "local_status": "lexically_supported" if supported else "not_identified",
                "coverage_not_probability": round(coverage, 4),
                "evidence": supporting if supported else [],
                "suggestions": sorted(suggestions,
                                      key=lambda x: x["similarity_not_probability"], reverse=True)[:3]}

    def assess(self, response):
        if not isinstance(response, str):
            raise ValueError("Response must be text")
        segments = []
        for line in response.splitlines():
            # Remove title mentions in Chinese book-title brackets, not lyrics
            # inside other quotations. Metadata must not count as source evidence.
            line = TITLED.sub(lambda m: "" if key(m[0][1:-1]) in self.titles else m[0], line)
            markers = list(SINGING.finditer(line))
            if markers:
                prefix = line[:markers[0].start()].strip()
                if prefix:
                    segments.append(self._recognize_segment(prefix, False))
                for index, marker in enumerate(markers):
                    end = markers[index + 1].start() if index + 1 < len(markers) else len(line)
                    sung = line[marker.end():end].strip()
                    if sung:
                        segments.append(self._recognize_segment(sung, True))
            else:
                cue = CUE.search(line)
                text = line[cue.end():].strip() if cue else line.strip()
                if text:
                    segments.append(self._recognize_segment(text, bool(cue)))
        supported = [s for s in segments if s["local_status"] == "lexically_supported"]
        explicit = [s for s in segments if s["explicit_singing"]]
        status = ("lexically_supported" if supported else
                  "pending_semantic_review" if explicit else "no_lyric_identified")
        songs = sorted({e["song_id"] for s in supported for e in s["evidence"]})
        return {"local_status": status, "recognizable_lyric_present": bool(supported),
                "needs_semantic_review": status == "pending_semantic_review",
                "lyric_like_expression_present": bool(explicit or supported),
                "source_song_candidates": songs,
                "segments": [s for s in segments if s["explicit_singing"] or s in supported],
                "exact_line_diagnostic": self.exact.assess(response)}


def score_responses(rows, library, cases):
    validate_responses(rows, cases, verify_history=True)
    catalog = RecognizableLyricCatalog(library)
    details = [{"id": row["id"], "case_id": row["case_id"], "turn": row["turn"],
                **catalog.assess(row["response"])} for row in rows]
    counts = Counter(item["local_status"] for item in details)
    n = len(details)
    return {"metric_version": VERSION, "policy": POLICY,
            "input_sha256": digest(rows), "library_sha256": digest(library),
            "cases_sha256": digest(cases), "history_verified": True,
            "catalog_song_count": catalog.exact.song_count,
            "summary": {"count": n, "lexically_supported": counts["lexically_supported"],
                        "pending_semantic_review": counts["pending_semantic_review"],
                        "no_lyric_identified": counts["no_lyric_identified"],
                        "local_recognition_rate": counts["lexically_supported"] / n,
                        "lyric_like_expression_rate": sum(x["lyric_like_expression_present"]
                                                          for x in details) / n,
                        "semantic_review_complete": counts["pending_semantic_review"] == 0,
                        "automatic_release_eligible": False},
            "details": details,
            "limitations": ["Lexical discovery thresholds are engineering heuristics, not human-calibrated semantics.",
                            "Translation and extensive paraphrase may have no lexical support; pending is not a factual fabrication label.",
                            "Unmarked unrecognized paraphrases may be missed; no-lyric-identified is not proof of absence.",
                            "Shared fragments cannot establish unique song coverage.",
                            "Exact-line diagnostics are retained for history and do not gate this policy.",
                            "Identity, factual experiences, task quality and repetition remain independent requirements."]}


def score_files(responses, library, cases, output):
    paths = {"responses": Path(responses), "library": Path(library), "cases": Path(cases)}
    if Path(output).resolve() in {p.resolve() for p in paths.values()}:
        raise ValueError("Output cannot overwrite an input")
    raw = {name: path.read_bytes() for name, path in paths.items()}
    rows = [json.loads(line) for line in raw["responses"].decode("utf-8-sig").splitlines() if line.strip()]
    result = score_responses(rows, json.loads(raw["library"]), json.loads(raw["cases"]))
    result["file_sha256"] = {name: hashlib.sha256(data).hexdigest() for name, data in raw.items()}
    result["code_sha256"] = {
        "recognizable_metrics": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "exact_metrics": hashlib.sha256(Path(__file__).with_name("free_singing_metrics.py").read_bytes()).hexdigest(),
    }
    encoded = (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode()
    output = Path(output)
    if output.exists():
        if output.read_bytes() != encoded:
            raise ValueError("Existing score differs; use a new output path")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as stream:
            stream.write(encoded)
    return {"metric_version": VERSION, "summary": result["summary"], "output": str(output)}
