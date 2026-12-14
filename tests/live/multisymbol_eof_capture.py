"""Bounded read-only catalog, backend, WAL and relation-file EOF evidence."""
from datetime import datetime, timezone
import re

from test_live_multisymbol_recheck import connect


PATH = re.compile(r'base/([1-9][0-9]*)/([1-9][0-9]*)(_(?:fsm|vm|init))?(?:\.([1-9][0-9]*))?\Z')


def safe(value):
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {key: safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(item) for item in value]
    return value


class Capture:
    def __init__(self):
        self.conn = None
        self.db_oid = None
        self.block_size = None
        self.segment_bytes = None

    def close(self):
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
        self.conn = None

    def query(self, sql, params=()):
        try:
            if self.conn is None or self.conn.closed:
                self.conn = connect()
                try:
                    with self.conn.cursor() as cur:
                        cur.execute("SET statement_timeout = '350ms'")
                        cur.execute("SET lock_timeout = '100ms'")
                except Exception:
                    self.close()
                    raise
            with self.conn.cursor() as cur:
                cur.execute(sql, params)
                names = [column[0] for column in cur.description]
                return {'ok': True, 'rows': safe([dict(zip(names, row)) for row in cur.fetchall()])}
        except Exception as exc:
            code = getattr(exc, 'pgcode', None)
            if self.conn is not None and self.conn.closed:
                self.close()
            return {'ok': False, 'error': {'type': type(exc).__name__, 'sqlstate': code}}

    def identity(self):
        result = self.query("SELECT clock_timestamp() AS server_time, oid::bigint AS db_oid, "
                            "current_setting('block_size')::bigint AS block_size, "
                            "pg_size_bytes(current_setting('segment_size')) AS segment_bytes, "
                            "current_setting('transaction_read_only') AS read_only "
                            "FROM pg_database WHERE datname = current_database()")
        if result['ok'] and result['rows']:
            row = result['rows'][0]
            self.db_oid, self.block_size, self.segment_bytes = (row[name] for name in
                                                              ('db_oid', 'block_size', 'segment_bytes'))
        return result

    def wal(self):
        return self.query('SELECT clock_timestamp() AS server_time, '
                          'pg_current_wal_insert_lsn()::text AS insert_lsn, '
                          'pg_current_wal_lsn()::text AS write_lsn, '
                          'pg_current_wal_flush_lsn()::text AS flush_lsn, '
                          'pg_walfile_name(pg_current_wal_lsn()) AS wal_segment')

    def stat(self, path):
        return self.query('SELECT size, modification, isdir FROM pg_stat_file(%s, true)', (path,))

    def open(self):
        result = {'captured_at': datetime.now(timezone.utc).isoformat(),
                  'identity': self.identity(), 'wal': self.wal(),
                  'file_stat_probe': self.stat('PG_VERSION')}
        probe = self.query("SELECT pg_relation_filepath('pg_catalog.pg_class'::regclass) AS path, "
                           "pg_filenode_relation(0, pg_relation_filenode('pg_catalog.pg_class'::regclass))"
                           "::oid::bigint AS relation_oid")
        result['catalog_probe'] = probe
        if probe['ok'] and probe['rows']:
            path = probe['rows'][0]['path']
            if isinstance(path, str) and PATH.fullmatch(path):
                result['catalog_file_probe'] = self.stat(path)
        return result

    def capture(self, pid, relation, block):
        result = {'captured_at': datetime.now(timezone.utc).isoformat()}
        if (type(pid) is not int or pid <= 0 or type(block) is not int or block < 0
                or not isinstance(relation, str) or not PATH.fullmatch(relation)):
            result['input'] = {'ok': False, 'error': {'type': 'InvalidCaptureInput', 'sqlstate': None}}
            return result
        match = PATH.fullmatch(relation)
        db_oid, filenode = int(match[1]), int(match[2])
        if db_oid > 4294967295 or filenode > 4294967295 or block > 4294967295:
            result['input'] = {'ok': False, 'error': {'type': 'InvalidCaptureInput', 'sqlstate': None}}
            return result
        result.update(pid=pid, relation=relation, block=block)
        result['identity'] = self.identity()
        result['wal'] = self.wal()
        if db_oid == self.db_oid:
            result['mapping'] = self.query(
                'SELECT c.oid::bigint AS relation_oid, c.relkind, c.relpersistence, '
                'n.nspname AS namespace, c.relname AS relation_name, '
                'pn.nspname AS parent_namespace, p.relname AS parent_name, '
                'c.relfilenode::bigint AS catalog_filenode, c.reltablespace::bigint AS tablespace_oid, '
                'pg_relation_filepath(c.oid) AS current_path, i.indrelid::bigint AS indexed_relation_oid '
                'FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace '
                'LEFT JOIN pg_index i ON i.indexrelid = c.oid '
                'LEFT JOIN pg_class p ON p.oid = i.indrelid '
                'LEFT JOIN pg_namespace pn ON pn.oid = p.relnamespace '
                'WHERE c.oid = pg_filenode_relation(0, %s::oid)', (filenode,))
            if result['mapping']['ok']:
                for row in result['mapping']['rows']:
                    namespace, name = row['namespace'], row['relation_name']
                    parent_namespace = row.pop('parent_namespace')
                    parent_name = row.pop('parent_name')
                    market = ('klines', 'depths', 'aggtrades', 'metrics')
                    allowed = (namespace == 'pg_catalog' or
                               (namespace == 'public' and name in market) or
                               (namespace == 'public' and parent_namespace == 'public'
                                and parent_name in market) or
                               (namespace == '_timescaledb_internal' and re.fullmatch(
                                   r'_hyper_[0-9]+_[0-9]+_chunk', name)) or
                               (namespace == '_timescaledb_internal'
                                and parent_namespace == '_timescaledb_internal'
                                and parent_name is not None and re.fullmatch(
                                    r'_hyper_[0-9]+_[0-9]+_chunk', parent_name)))
                    if not allowed:
                        row.pop('namespace')
                        row.pop('relation_name')
        else:
            result['mapping'] = {'ok': False, 'error': {'type': 'DatabaseMismatch', 'sqlstate': None}}
        result['files'] = [{'path': relation, 'stat': self.stat(relation)}]
        if self.block_size and self.segment_bytes:
            segment = block * self.block_size // self.segment_bytes
            base = f'base/{db_oid}/{filenode}' + (match[3] or '')
            target = base + (f'.{segment}' if segment else '')
            result['block_location'] = {'segment': segment, 'path': target,
                                        'offset_bytes': block * self.block_size % self.segment_bytes,
                                        'block_size': self.block_size, 'segment_bytes': self.segment_bytes}
            if target != relation:
                result['files'].append({'path': target, 'stat': self.stat(target)})
        result['backend'] = self.query(
            'SELECT pid, datid::bigint AS db_oid, backend_type, state, wait_event_type, wait_event, '
            'backend_start, xact_start, query_start, state_change, '
            'backend_xid::text, backend_xmin::text, pg_blocking_pids(pid) AS blocking_pids '
            'FROM pg_stat_activity WHERE pid = %s', (pid,))
        return result


def verify_capture():
    """Offline assertions only; caller controls opt-in execution via run_tests.py."""
    import json
    assert PATH.fullmatch('base/16384/13307685')
    assert PATH.fullmatch('base/16384/13307685_vm.2')
    for path in ('../PG_VERSION', 'base/1/2/../3', '/base/1/2', 'base/1/2.0', 'pg_wal/123'):
        assert not PATH.fullmatch(path)
    cap = Capture()
    assert not cap.capture(1, '../PG_VERSION', 0)['input']['ok']
    assert not cap.capture(True, 'base/1/2', 0)['input']['ok']
    assert not cap.capture(1, 'base/1/4294967296', 0)['input']['ok']
    json.dumps(safe({'time': datetime.now(timezone.utc), 'values': (1, None)}), allow_nan=False)
    assert cap.conn is None
    return {'offline_assertions': 'passed'}
