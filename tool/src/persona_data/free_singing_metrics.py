"""Free-singing membership diagnostics, separate from historical scoring versions."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict

VERSION = 'free-singing-1.0.0'
MARKER = re.compile(r'^[♪♫♬]\s*')


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def normalize(text):
    return ''.join(c for c in unicodedata.normalize('NFKC', text)
                   if not c.isspace() and not unicodedata.category(c).startswith('P'))


class LyricCatalog:
    """Accept full-song catalogs or the collector's versioned line library."""

    def __init__(self, library):
        if not isinstance(library, dict):
            raise ValueError('Library must be a JSON object')
        self.raw, self.normalized = defaultdict(list), defaultdict(list)
        songs = library.get('songs', [])
        if not isinstance(songs, list):
            raise ValueError('Library songs must be a list')
        identities = {}
        for song in songs:
            identity = song.get('work_id') or song.get('song_id') or song.get('document_id') or song.get('id')
            if not isinstance(identity, str) or not identity:
                raise ValueError('Each song needs a stable work_id, song_id, document_id or id')
            version = song.get('version_id')
            if version:
                if version in identities and identities[version] != identity:
                    raise ValueError('One lyric version cannot identify multiple songs')
                identities[version] = identity
        if 'lines' in library:
            if not isinstance(library['lines'], list):
                raise ValueError('Library lines must be a list')
            entries = []
            for original in library['lines']:
                line = dict(original)
                line['song_id'] = (line.get('song_id') or line.get('work_id')
                                   or identities.get(line.get('version_id')))
                entries.append(line)
        else:
            entries = []
            for song in songs:
                if not isinstance(song.get('full_text'), str):
                    raise ValueError('Full-song catalogs require full_text; metadata is not lyrics')
                identity = song.get('work_id') or song.get('song_id') or song.get('document_id') or song.get('id')
                version = song.get('version_id') or hashlib.sha256(song['full_text'].encode()).hexdigest()
                for number, text in enumerate(song['full_text'].splitlines(), 1):
                    if text.strip():
                        entries.append({'song_id': identity, 'version_id': version, 'title': song.get('title'),
                                        'url': song.get('url'), 'line_number': number, 'text': text.strip()})
        if not entries:
            raise ValueError('Library has no lyric lines')
        for line in entries:
            text = line.get('text')
            if not isinstance(text, str) or not text.strip() or not normalize(text):
                raise ValueError('Lyric lines must contain nonempty text, not punctuation alone')
            if not isinstance(line.get('song_id'), str) or not line['song_id']:
                raise ValueError('Each lyric line needs an attributable song identity')
            self.raw[text.strip()].append(line)
            self.normalized[normalize(text)].append(line)
        self.song_count = len({line['song_id'] for line in entries})
        self.line_count = len(entries)

    def assess(self, text):
        if not isinstance(text, str):
            raise ValueError('Every response needs a text string')
        lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
        final = lines[-1] if lines else ''
        marker = bool(MARKER.match(final))
        lyric = MARKER.sub('', final, count=1) if marker else ''
        marked_count = sum(bool(MARKER.match(line)) for line in lines)
        single = marked_count == 1
        strict = self.raw.get(lyric, []) if marker and single else []
        key = normalize(lyric)
        matches = self.normalized.get(key, []) if marker and single and key else []
        songs = sorted({line['song_id'] for line in matches})
        return {'singing_present': marker and bool(lyric), 'strict_valid': bool(strict),
                'normalized_valid': bool(matches), 'lyric': lyric, 'normalized_lyric': key,
                'marked_line_count': marked_count, 'matches': matches,
                'attributable_song': songs[0] if len(songs) == 1 else None,
                'ambiguous_song_ids': songs if len(songs) > 1 else []}


def validate_responses(rows, cases, verify_history=True):
    if not isinstance(cases, list) or not cases:
        raise ValueError('Cases must be a nonempty JSON list')
    expected = {}
    ids = set()
    for case in cases:
        identity = case.get('id')
        users = case.get('users')
        if not isinstance(identity, str) or not identity or identity in ids:
            raise ValueError('Cases need unique nonempty IDs')
        if not isinstance(users, list) or not users or any(not isinstance(x, str) or not x.strip() for x in users):
            raise ValueError('Cases need nonempty user turns')
        if not isinstance(case.get('system', ''), str):
            raise ValueError('Case system must be a string')
        ids.add(identity)
        for turn in range(1, len(users) + 1):
            response_id = f'{identity}-t{turn}'
            if response_id in expected:
                raise ValueError('Ambiguous response IDs')
            expected[response_id] = (case, turn)
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError('Responses must be a list of JSON objects')
    actual = [row.get('id') for row in rows]
    if any(not isinstance(x, str) or not x for x in actual) or len(set(actual)) != len(actual):
        raise ValueError('Responses need unique nonempty IDs')
    if set(actual) != set(expected):
        raise ValueError('Missing or extra responses relative to the frozen cases')
    by_id = {row['id']: row for row in rows}
    for identity, (case, turn) in expected.items():
        row = by_id[identity]
        if row.get('case_id') != case['id'] or type(row.get('turn')) is not int or row['turn'] != turn:
            raise ValueError('Response case or turn differs from its ID')
        if not isinstance(row.get('response'), str):
            raise ValueError('Response text must be a string')
        if verify_history:
            history = []
            for previous in range(1, turn + 1):
                history.append({'role': 'user', 'content': case['users'][previous - 1]})
                if previous < turn:
                    history.append({'role': 'assistant', 'content': by_id[f'{case["id"]}-t{previous}']['response']})
            if row.get('history') != history or row.get('system') != case.get('system', ''):
                raise ValueError(f'Generated history/system mismatch for {identity}')
    return expected


def aggregate(details):
    total = len(details)
    valid = [row for row in details if row['normalized_valid']]
    frequencies = Counter(row['normalized_lyric'] for row in valid)
    songs = sorted({row['attributable_song'] for row in valid if row['attributable_song']})
    def count(key):
        return sum(bool(row[key]) for row in details)
    return {'count': total, 'singing_present': count('singing_present'), 'strict_valid': count('strict_valid'),
            'normalized_valid': len(valid),
            'singing_rate': count('singing_present') / total if total else None,
            'strict_valid_rate': count('strict_valid') / total if total else None,
            'normalized_valid_rate': len(valid) / total if total else None,
            'unique_valid_lines': len(frequencies), 'confirmed_songs': len(songs), 'confirmed_song_ids': songs,
            'most_used_line_share': max(frequencies.values(), default=0) / len(valid) if valid else None,
            'most_used_line_all_responses_share': max(frequencies.values(), default=0) / total if total else None,
            'ambiguous_line_count': sum(bool(row['ambiguous_song_ids']) for row in valid),
            'truncated': count('truncated'), 'finish_reason_known_count': count('finish_reason_known'),
            'repeated_to_truncation': count('repeated_to_truncation'),
            'invalid_ids': [row['id'] for row in details if not row['normalized_valid']],
            'frequent_lines': [list(item) for item in frequencies.most_common(8)]}


def score_responses(rows, library, cases, verify_history=True):
    validate_responses(rows, cases, verify_history)
    index = LyricCatalog(library)
    details = []
    for row in rows:
        truncated = row.get('finish_reason') == 'length'
        repeated = bool(re.search(r'(.{12,100}?)\1\1', row['response'].replace('\n', '')))
        details.append({'id': row['id'], 'case_id': row['case_id'], 'turn': row['turn'],
                        **index.assess(row['response']), 'truncated': truncated,
                        'finish_reason_known': 'finish_reason' in row,
                        'repeated_to_truncation': truncated and repeated})
    return {'metric_version': VERSION, 'input_sha256': digest(rows), 'library_sha256': digest(library),
            'cases_sha256': digest(cases), 'summary': {'all': aggregate(details)}, 'details': details,
            'catalog': {'songs': index.song_count, 'nonempty_lines': index.line_count},
            'history_verified': verify_history,
            'limitations': ['Only membership in the supplied lyric corpus is established.',
                            'Any whole original line is accepted; training anchors are not a whitelist.',
                            'A shared line does not count as covering several songs.',
                            'Diversity is descriptive; facts, identity and naturalness need separate review.',
                            'Repeated-to-truncation detection is conservative, not a complete repetition detector.']}
