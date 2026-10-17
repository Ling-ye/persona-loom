"""Local audit persistence for curriculum artifacts, attempts and samples."""
import json
import sqlite3

from .models import digest


def persist(path, state, recipe, plan, sources, records):
    dump = lambda value: json.dumps(value, ensure_ascii=False, sort_keys=True)
    with sqlite3.connect(path) as con:
        con.executescript('''
            CREATE TABLE IF NOT EXISTS builds(id TEXT PRIMARY KEY, character TEXT NOT NULL, payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS samples(build_id TEXT NOT NULL, slot_id TEXT NOT NULL, sha256 TEXT NOT NULL,
                payload TEXT NOT NULL, PRIMARY KEY(build_id,slot_id));
            CREATE TABLE IF NOT EXISTS attempts(build_id TEXT NOT NULL, slot_id TEXT NOT NULL, number INTEGER NOT NULL,
                payload TEXT NOT NULL, PRIMARY KEY(build_id,slot_id,number));
            CREATE TABLE IF NOT EXISTS artifacts(build_id TEXT NOT NULL, name TEXT NOT NULL, sha256 TEXT NOT NULL,
                payload TEXT NOT NULL, PRIMARY KEY(build_id,name));
            CREATE TABLE IF NOT EXISTS human_reviews(id TEXT PRIMARY KEY, build_id TEXT NOT NULL, payload TEXT NOT NULL);
        ''')
        bid = state['build_hash']
        con.execute('INSERT OR REPLACE INTO builds VALUES (?,?,?)',
                    (bid, recipe['character']['id'], dump({'builder_sha256': state['builder_sha256'],
                     'created_at': state['created_at'], 'accepted': len(records)})))
        con.executemany('INSERT OR REPLACE INTO samples VALUES (?,?,?,?)',
                        [(bid, r['slot_id'], digest(r), dump(r)) for r in records])
        con.executemany('INSERT OR REPLACE INTO attempts VALUES (?,?,?,?)',
                        [(bid, sid, i, dump(a)) for sid, attempts in state['attempts'].items()
                         for i, a in enumerate(attempts, 1)])
        for name, value in [('recipe', recipe), ('plan', plan), ('input_snapshot', sources)]:
            con.execute('INSERT OR REPLACE INTO artifacts VALUES (?,?,?,?)', (bid, name, digest(value), dump(value)))
        if state.get('migration'):
            value=state['migration']
            con.execute('INSERT OR REPLACE INTO artifacts VALUES (?,?,?,?)',
                        (bid,'migration',digest(value),dump(value)))
        if con.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
            raise ValueError('Curriculum audit database failed integrity check')
