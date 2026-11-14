"""Lossless compact lyric payload and stable, locally resolved short IDs."""
from collections import defaultdict


def lyric_aliases(sources):
    keys = sorted(sources['lines'])
    aliases = {f'lyr:{i:04d}': key for i, key in enumerate(keys, 1)}
    if set(aliases) & set(keys):
        raise ValueError('Lyric source IDs collide with reserved short-ID namespace')
    return aliases


def compact_lyric_catalog(sources):
    groups = defaultdict(list)
    for alias, key in lyric_aliases(sources).items():
        line = sources['lines'][key]
        groups[(line.get('song_id'), line.get('title'))].append([alias, line.get('text')])
    return [{'song_id': song_id, 'title': title, 'lines': lines}
            for (song_id, title), lines in groups.items()]


def resolve_lyric_ids(ids, sources):
    aliases = lyric_aliases(sources)
    resolved = [aliases.get(key, key) for key in ids]
    if any(key not in sources['lines'] for key in resolved):
        raise ValueError('Unknown lyric source')
    return resolved
