"""Indexed, persisted numeric history owned by the background collector.

One row is a binary aggregate, never an invented interpolated sample. Retention
work touches bounded indexed batches; querying does not scan JSON log files.
"""
import json
import hashlib
import math
from pathlib import Path
import sqlite3
import struct
import time


_PACK = struct.Struct('<5dQ4d')
_DAY = 86400
_LIMIT = 50000


def _path(root, mode):
    if mode not in ('live', 'research'):
        raise ValueError('diagnostics mode must be live or research')
    return Path(root) / 'logs' / mode / 'diagnostics' / 'series.sqlite3'


def _encode(value, compress = False):
    data = _PACK.pack(*(float('nan') if value[key] is None else value[key] for key in
                       ('min', 'max', 'first', 'last', 'sum', 'count',
                        'maxUtc', 'firstUtc', 'lastUtc', 'cadence_s')))
    if compress:
        from common.logs.archive import compress_bytes
        return b'Z' + compress_bytes(data)
    return b'B' + data


def _decode(data):
    if data[:1] == b'Z':
        from common.logs.archive import decompress_bytes
        data = decompress_bytes(data[1:])
    elif data[:1] == b'B':
        data = data[1:]
    else:
        raise ValueError('unknown series encoding')
    return dict(zip(('min', 'max', 'first', 'last', 'sum', 'count',
                     'maxUtc', 'firstUtc', 'lastUtc', 'cadence_s'),
                    (None if type(value) is float and math.isnan(value) else value for value in _PACK.unpack(data))))


def _merge(left, right):
    result = dict(left)
    result['sum'] += right['sum']
    result['count'] += right['count']
    result['min'] = min(left['min'], right['min']) if left['min'] is not None and right['min'] is not None else None
    if right['max'] > left['max'] or (right['max'] == left['max'] and right['maxUtc'] < left['maxUtc']):
        result['max'], result['maxUtc'] = right['max'], right['maxUtc']
    if right['firstUtc'] < left['firstUtc']:
        result['first'], result['firstUtc'] = right['first'], right['firstUtc']
    if right['lastUtc'] >= left['lastUtc']:
        result['last'], result['lastUtc'] = right['last'], right['lastUtc']
    result['cadence_s'] = max(left['cadence_s'], right['cadence_s'])
    return result


def _numbers(document, prefix = '', depth = 0):
    if depth > 6:
        return
    if isinstance(document, dict):
        for key, value in document.items():
            if key not in ('pid', 'index', 'lastReceived'):
                yield from _numbers(value, prefix + ('.' if prefix else '') + str(key), depth + 1)
    elif isinstance(document, list):
        for index, value in enumerate(document[:64]):
            yield from _numbers(value, prefix + '.' + str(index), depth + 1)
    elif type(document) in (int, float) and math.isfinite(document) and abs(document) <= 1e100:
        yield prefix, float(document)


def _encodeBlock(points):
    raw = b''.join(struct.pack('<q', utc) + _encode(value)[1:] for utc, value in sorted(points.items()))
    try:
        from common.logs.archive import compress_bytes
        return b'Z' + compress_bytes(raw)
    except (ImportError, OSError, RuntimeError):
        # Lossless, explicitly observable storage if compression is unavailable.
        return b'B' + raw


def _decodeBlock(payload):
    if payload[:1] == b'Z':
        from common.logs.archive import decompress_bytes
        raw = decompress_bytes(payload[1:])
    elif payload[:1] == b'B':
        raw = payload[1:]
    else:
        raise ValueError('unknown block encoding')
    size = 8 + _PACK.size
    if len(raw) % size or len(raw) > 16 * 1024 * 1024:
        raise ValueError('invalid series block')
    return {struct.unpack('<q', raw[offset:offset + 8])[0]: _decode(b'B' + raw[offset + 8:offset + size])
            for offset in range(0, len(raw), size)}


class Writer:
    def __init__(self, root, mode, settings, archive = None):
        self.path = _path(root, mode)
        self.path.parent.mkdir(parents = True, exist_ok = True)
        self.archive, self.settings = archive, settings
        self.warnings = set()
        self.lastMaintenance = -float('inf')
        self.lastDimensionCleanup = -float('inf')
        self.closed = False
        self.lastCommit = -float('inf')
        self.identities = {}
        self.connection = sqlite3.connect(str(self.path), timeout = .1)
        self.connection.execute('PRAGMA journal_mode=WAL')
        self.connection.execute('PRAGMA synchronous=FULL')
        self.connection.execute('PRAGMA busy_timeout=100')
        self.connection.execute('PRAGMA cache_size=-2048')
        self.connection.execute('PRAGMA auto_vacuum=INCREMENTAL')
        self.connection.executescript('''
            CREATE TABLE IF NOT EXISTS dimensions (
                id INTEGER PRIMARY KEY, metric TEXT NOT NULL, process TEXT NOT NULL,
                tags TEXT NOT NULL, UNIQUE(metric, process, tags));
            CREATE INDEX IF NOT EXISTS dimensions_filter ON dimensions(metric, process);
            CREATE TABLE IF NOT EXISTS blocks (
                series INTEGER NOT NULL, utc INTEGER NOT NULL, width INTEGER NOT NULL,
                span INTEGER NOT NULL, payload BLOB NOT NULL,
                PRIMARY KEY(series, utc, width));
            CREATE INDEX IF NOT EXISTS blocks_time ON blocks(utc, width, series);
            CREATE INDEX IF NOT EXISTS blocks_tier ON blocks(width, utc);
            CREATE TABLE IF NOT EXISTS gaps (utc REAL NOT NULL, detail TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS gaps_time ON gaps(utc);
            CREATE TABLE IF NOT EXISTS incident_members (
                episode TEXT NOT NULL, member TEXT NOT NULL, count INTEGER NOT NULL,
                recovered INTEGER NOT NULL, started INTEGER NOT NULL, utc REAL NOT NULL,
                PRIMARY KEY(episode,member));
            CREATE INDEX IF NOT EXISTS incident_members_expiry ON incident_members(utc);
            CREATE TABLE IF NOT EXISTS incident_events (
                event TEXT PRIMARY KEY, utc REAL NOT NULL, name TEXT NOT NULL,
                level TEXT NOT NULL, process TEXT NOT NULL, rule TEXT, trace TEXT,
                episode TEXT NOT NULL, kind TEXT NOT NULL,
                incidents INTEGER NOT NULL, occurrences INTEGER NOT NULL, recoveries INTEGER NOT NULL);
            CREATE INDEX IF NOT EXISTS incident_events_time ON incident_events(utc,process,level);
            CREATE INDEX IF NOT EXISTS incident_events_filter ON incident_events(process,level,utc);
            CREATE INDEX IF NOT EXISTS incident_events_episode ON incident_events(episode,kind);
            CREATE TABLE IF NOT EXISTS expected_links (
                identity TEXT PRIMARY KEY, utc REAL NOT NULL, detail TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS expected_links_expiry ON expected_links(utc);
        ''')
        self.connection.commit()

    def expectedLink(self, identity, packet = None, *, remove = False):
        """Indexed TRACE correlation, outside the abnormal active-memory budget."""
        if remove:
            self.connection.execute('DELETE FROM expected_links WHERE identity=?', (identity,))
            return None
        if packet is not None:
            self.connection.execute('INSERT OR REPLACE INTO expected_links VALUES(?,?,?)',
                                    (identity, packet['utc'], json.dumps(packet, separators = (',', ':'), allow_nan = False)))
            return None
        row = self.connection.execute('SELECT detail FROM expected_links WHERE identity=?', (identity,)).fetchone()
        return json.loads(row[0]) if row else None

    def _put(self, identity, utc, width, value):
        series = self.identities.get(identity)
        if series is None:
            self.connection.execute('INSERT OR IGNORE INTO dimensions(metric,process,tags) VALUES(?,?,?)', identity)
            series = self.connection.execute('SELECT id FROM dimensions WHERE metric=? AND process=? AND tags=?', identity).fetchone()[0]
            if len(self.identities) >= 4096:
                self.identities.pop(next(iter(self.identities)))
            self.identities[identity] = series
        self._putPoints(series, width, {utc: value})

    def _putPoints(self, series, width, points):
        span = 3600 if width < 300 else 86400
        grouped = {}
        for utc, value in points.items():
            bucket = int(utc // width) * width
            block = int(bucket // span) * span
            rows = grouped.setdefault(block, {})
            rows[bucket] = _merge(rows[bucket], value) if bucket in rows else value
        for block, incoming in grouped.items():
            old = self.connection.execute('SELECT payload FROM blocks WHERE series=? AND utc=? AND width=?',
                                          (series, block, width)).fetchone()
            rows = _decodeBlock(old[0]) if old else {}
            for utc, value in incoming.items():
                rows[utc] = _merge(rows[utc], value) if utc in rows else value
            encoded = _encodeBlock(rows)
            if encoded[:1] != b'Z':
                self.warnings.add('series_zstd_unavailable')
            self.connection.execute('INSERT OR REPLACE INTO blocks VALUES(?,?,?,?,?)', (series, block, width, span, encoded))

    def feed(self, packet):
        kind, utc = packet.get('kind'), packet.get('utc')
        if kind not in ('summary', 'resource') or type(utc) not in (int, float) or not math.isfinite(utc):
            return
        cadence = max(1., float(packet.get('elapsed_s', self.settings.get('resourceInterval_s', 30))))
        width = max(30, min(86400, int(round(cadence))))
        bucket = int(utc // width) * width
        if not self.connection.in_transaction:
            self.connection.execute('BEGIN')
        if kind == 'summary':
            for metric in packet.get('metrics', [])[:16384]:
                count = metric.get('count', 0)
                if not count or type(count) is not int:
                    continue
                average = metric.get('avg', metric.get('sum', 0) / count)
                value = {'min': metric.get('min'), 'max': metric.get('max', average),
                         'first': metric.get('first'), 'last': metric.get('last'),
                         'sum': metric.get('sum', average * count), 'count': count,
                         'firstUtc': metric.get('firstUtc', packet.get('start', utc)),
                         'lastUtc': metric.get('lastUtc', utc), 'maxUtc': metric.get('maxUtc', utc),
                         'cadence_s': cadence}
                if not all(number is None or (type(number) in (int, float) and math.isfinite(number)) for number in value.values()):
                    continue
                tags = dict(metric.get('tags', {}))
                identity = (metric['name'], packet.get('process', ''), json.dumps(tags, sort_keys = True, separators = (',', ':')))
                self._put(identity, bucket, width, value)
        else:
            rows = [('system', 'SYSTEM', {}, packet.get('system', {}))]
            rows += [('process', row.get('process', 'WORKER'),
                      {'instance': row.get('instance', str(row.get('pid', 'unknown')))}, row)
                     for row in packet.get('processes', [])[:256]]
            rows += [('gpu', 'SYSTEM', {'device': row.get('index', index)}, row)
                     for index, row in enumerate(packet.get('gpus', [])[:32])]
            for group, process, tags, row in rows:
                for name, number in _numbers(row):
                    value = {'min': number, 'max': number, 'first': number, 'last': number,
                             'sum': number, 'count': 1, 'firstUtc': utc, 'lastUtc': utc,
                             'maxUtc': utc, 'cadence_s': cadence}
                    self._put((group + '.' + name, process, json.dumps(tags, sort_keys = True)), bucket, width, value)
            for gap in packet.get('coverage', [])[:256]:
                self.connection.execute('INSERT INTO gaps VALUES(?,?)', (utc, json.dumps(gap, separators = (',', ':'))))
        self.flush(force = bool(packet.get('final')))
        self.maintain()

    def flush(self, force = False):
        if not self.closed and (force or time.monotonic() - self.lastCommit >= 1):
            self.connection.commit()
            self.lastCommit = time.monotonic()

    def event(self, packet):
        """Persist window deltas after the authoritative JSON event is saved."""
        from .rules import classifyEvent, identity, SEVERITY
        eventId = packet.get('eventId')
        if not eventId or self.connection.execute('SELECT 1 FROM incident_events WHERE event=?', (eventId,)).fetchone():
            return
        linked = packet.get('trace') and packet.get('name') in ('order_request_failed', 'clear_incomplete')
        member = packet.get('incidentId') or eventId
        source = [packet.get('run'), identity(packet), packet['trace'] if linked else member]
        episode = hashlib.sha256(json.dumps(source, sort_keys = True).encode()).hexdigest()[:32]
        old = self.connection.execute('SELECT MAX(count),MAX(started),MIN(recovered) FROM incident_members WHERE episode=?', (episode,)).fetchone()
        beforeMaximum, beforeStarted, beforeRecovered = (number or 0 for number in old)
        previous = self.connection.execute('SELECT count,recovered,started FROM incident_members WHERE episode=? AND member=?', (episode, member)).fetchone()
        count, recovered, started = previous or (0, 0, 0)
        increment = max(0, int(packet.get('repeatCount', 1 if packet['kind'] == 'incident' else 0)))
        count += increment
        if packet['kind'] == 'incident':
            started = 1
        else:
            recovered = 1
        self.connection.execute('INSERT OR REPLACE INTO incident_members VALUES(?,?,?,?,?,?)',
                                (episode, member, count, recovered, started, packet['utc']))
        after = self.connection.execute('SELECT MAX(count),MAX(started),MIN(recovered) FROM incident_members WHERE episode=?', (episode,)).fetchone()
        name = 'order_effect' if linked else packet.get('name', 'unknown')
        level = classifyEvent(packet)
        if linked and packet['kind'] == 'incident':
            observed = self.connection.execute('SELECT DISTINCT level FROM incident_events WHERE episode=? AND kind=?',
                                               (episode, 'incident')).fetchall()
            level = max([level, *(row[0] for row in observed)], key = lambda value: SEVERITY.get(value, -1))
            # Counts belong to the linked episode. A subsequent real clearing
            # effect promotes its earlier TRACE-only count into that severity,
            # without adding a second incident or hiding the real effect.
            self.connection.execute('UPDATE incident_events SET level=? WHERE episode=? AND kind=? AND level<>?',
                                    (level, episode, 'incident', level))
        self.connection.execute('INSERT INTO incident_events VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',
                                (eventId, packet['utc'], name, level, packet.get('process', ''),
                                 packet.get('rule'), packet.get('trace'), episode, packet['kind'],
                                 after[1] - beforeStarted, after[0] - beforeMaximum, after[2] - beforeRecovered))
        self.flush(force = bool(packet.get('final')))

    def maintain(self, now = None, force = False):
        if not force and time.monotonic() - self.lastMaintenance < 30:
            return
        self.lastMaintenance = time.monotonic()
        now = time.time() if now is None else now
        deadline = time.monotonic() + .05
        # At most 128 compressed blocks per pass, covering thousands of points.
        # width/time indexes avoid revisiting already compacted history.
        with self.connection:
            expired = self.connection.execute('SELECT series,utc,width,span,payload FROM blocks WHERE utc<? ORDER BY utc LIMIT 128', (now - 90 * _DAY,)).fetchall()
            for series, utc, width, span, payload in expired:
                if time.monotonic() >= deadline:
                    break
                if utc + span <= now - 90 * _DAY:
                    self.connection.execute('DELETE FROM blocks WHERE series=? AND utc=? AND width=?', (series, utc, width))
                else:
                    rows = {stamp: value for stamp, value in _decodeBlock(payload).items() if stamp >= now - 90 * _DAY}
                    self.connection.execute('UPDATE blocks SET payload=? WHERE series=? AND utc=? AND width=?', (_encodeBlock(rows), series, utc, width))
            if time.monotonic() - self.lastDimensionCleanup >= 300 and time.monotonic() < deadline:
                orphaned = self.connection.execute('SELECT d.id FROM dimensions d WHERE NOT EXISTS (SELECT 1 FROM blocks b WHERE b.series=d.id) LIMIT 64').fetchall()
                self.connection.executemany('DELETE FROM dimensions WHERE id=?', orphaned)
                removed = {row[0] for row in orphaned}
                if removed:
                    self.identities = {key: identity for key, identity in self.identities.items() if identity not in removed}
                self.lastDimensionCleanup = time.monotonic()
            self.connection.execute('DELETE FROM gaps WHERE rowid IN (SELECT rowid FROM gaps WHERE utc<? LIMIT 1024)', (now - 90 * _DAY,))
            self.connection.execute('DELETE FROM incident_events WHERE event IN (SELECT event FROM incident_events WHERE utc<? LIMIT 1024)', (now - 90 * _DAY,))
            self.connection.execute('DELETE FROM incident_members WHERE rowid IN (SELECT rowid FROM incident_members WHERE utc<? LIMIT 1024)', (now - 90 * _DAY,))
            self.connection.execute('DELETE FROM expected_links WHERE rowid IN (SELECT rowid FROM expected_links WHERE utc<? LIMIT 1024)', (now - 90 * _DAY,))
            for age, width in ((30, 900), (7, 300), (1, 60)):
                sourceSpan = 86400 if width == 900 else 3600
                rows = self.connection.execute('SELECT series,utc,width,span,payload FROM blocks INDEXED BY blocks_tier WHERE utc<? AND width<? ORDER BY width,utc LIMIT 128',
                                                (now - age * _DAY - sourceSpan, width)).fetchall()
                for series, utc, oldWidth, span, payload in rows:
                    if time.monotonic() >= deadline:
                        break
                    points = _decodeBlock(payload)
                    older = {stamp: value for stamp, value in points.items() if stamp < now - age * _DAY}
                    if not older:
                        continue
                    self._putPoints(series, max(width, oldWidth), older)
                    remaining = {stamp: value for stamp, value in points.items() if stamp not in older}
                    if remaining:
                        self.connection.execute('UPDATE blocks SET payload=? WHERE series=? AND utc=? AND width=?', (_encodeBlock(remaining), series, utc, oldWidth))
                    else:
                        self.connection.execute('DELETE FROM blocks WHERE series=? AND utc=? AND width=?', (series, utc, oldWidth))
                if time.monotonic() >= deadline:
                    break
        self.connection.execute('PRAGMA incremental_vacuum(32)')
        self._observe()

    def _observe(self):
        if self.archive is not None:
            for path in (self.path, Path(str(self.path) + '-wal'), Path(str(self.path) + '-shm')):
                self.archive.observe(path)

    def close(self):
        if self.closed:
            return
        self.connection.commit()
        self.connection.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        self.connection.close()
        self.closed = True
        self._observe()


def event_history(root, mode, start, end, *, process = None, level = None):
    """Exact retained event deltas by UTC hour, independent of JSON display caps.

    Counts describe observations inside [start,end); a previously active incident
    is not counted as a new incident merely because the query window starts.
    Linked request/clear observations use one persisted opaque episode identity.
    """
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in (start, end)) or end < start:
        raise ValueError('invalid incident history window')
    result = {'status': 'unavailable', 'window': {'start': start, 'end': end, 'endExclusive': True},
              'hours': [], 'counts': {'incidents': 0, 'occurrences': 0, 'recoveries': 0},
              'exact': True, 'hoursTruncated': False, 'errors': []}
    path = _path(root, mode)
    if start == end or not path.exists():
        return result
    connection = None
    try:
        connection = sqlite3.connect(path.as_uri() + '?mode=ro', uri = True, timeout = .1)
        connection.execute('PRAGMA query_only=ON')
        filters, values = ['utc>=?', 'utc<?'], [max(start, time.time() - 90 * _DAY), end]
        if process is not None:
            filters.append('process=?')
            values.append(process)
        if level is not None:
            filters.append('level=?')
            values.append(str(level).upper())
        where = ' WHERE ' + ' AND '.join(filters)
        totals = connection.execute('SELECT SUM(incidents),SUM(occurrences),SUM(recoveries),COUNT(*) FROM incident_events' + where, values).fetchone()
        result['counts'] = dict(zip(('incidents', 'occurrences', 'recoveries'), (number or 0 for number in totals[:3])))
        rows = connection.execute('SELECT CAST(utc/3600 AS INTEGER)*3600,name,level,process,SUM(incidents),SUM(occurrences),SUM(recoveries) '
                                  'FROM incident_events' + where + ' GROUP BY 1,name,level,process ORDER BY 1,name LIMIT ?', values + [_LIMIT + 1]).fetchall()
        result['hours'] = [dict(zip(('utc', 'name', 'level', 'process', 'incidents', 'occurrences', 'recoveries'), row)) for row in rows[:_LIMIT]]
        result['hoursTruncated'] = len(rows) > _LIMIT
        if result['hoursTruncated']:
            result['errors'].append('hour_output_truncated_counts_complete')
        if totals[3]:
            result['status'] = 'partial' if result['errors'] else 'available'
    except (sqlite3.Error, OSError, TypeError, ValueError):
        result['errors'].append('incident_history_unreadable')
        result['exact'] = False
    finally:
        if connection is not None:
            connection.close()
    return result


def query(root, mode, start, end, *, metric = None, process = None, resolution = None):
    """Return observed buckets in [start,end), with gaps and bounded output.

    ``resolution`` optionally merges returned buckets to at least this many
    seconds. No finer samples or values for unsupported sensors are invented.
    """
    if isinstance(resolution, str):
        resolution = {'minute': 60, 'hour': 3600, 'day': 86400}.get(resolution, resolution)
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in (start, end)) or end < start:
        raise ValueError('invalid series window')
    if resolution is not None and (type(resolution) not in (int, float) or not math.isfinite(resolution) or resolution < 1):
        raise ValueError('invalid series resolution')
    result = {'status': 'unavailable', 'window': {'start': start, 'end': end, 'endExclusive': True},
              'series': [], 'coverage': [], 'errors': [], 'semantics': 'observed aggregates; gaps are not interpolated'}
    path = _path(root, mode)
    if start == end or not path.exists():
        result['coverage'].append({'reason': 'empty_window' if start == end else 'no_series_records', 'status': 'unavailable'})
        return result
    connection = None
    try:
        connection = sqlite3.connect(path.as_uri() + '?mode=ro', uri = True, timeout = .1)
        connection.execute('PRAGMA query_only=ON')
        filters, parameters = ['p.utc>=?', 'p.utc<?', 'p.utc+p.span>?'], [start - 86400, end, start]
        if metric is not None:
            filters.append('d.metric=?')
            parameters.append(metric)
        if process is not None:
            filters.append('d.process=?')
            parameters.append(process)
        rows = connection.execute('SELECT d.id,d.metric,d.process,d.tags,p.utc,p.width,p.payload FROM blocks p JOIN dimensions d ON d.id=p.series WHERE ' +
                                  ' AND '.join(filters) + ' ORDER BY p.utc LIMIT ?', parameters + [_LIMIT + 1])
        groups = {}
        returned = 0
        for identity, name, owner, tags, block, width, payload in rows:
            for utc, value in _decodeBlock(payload).items():
                if not start <= utc < end:
                    continue
                if returned >= _LIMIT:
                    if 'series_output_truncated' not in result['errors']:
                        result['errors'].append('series_output_truncated')
                    break
                returned += 1
                age = time.time() - utc
                if age >= 90 * _DAY:
                    continue
                retainedWidth = 900 if age >= 30 * _DAY else 300 if age >= 7 * _DAY else 60 if age >= _DAY else 30
                outputWidth = max(width, retainedWidth, int(resolution or width))
                bucket = int(utc // outputWidth) * outputWidth
                group = groups.setdefault(identity, {'metric': name, 'process': owner, 'tags': json.loads(tags), 'buckets': {}})
                key = (bucket, outputWidth)
                group['buckets'][key] = _merge(group['buckets'][key], value) if key in group['buckets'] else value
            if returned >= _LIMIT:
                break
        for group in groups.values():
            points = []
            previous = None
            for (utc, width), value in sorted(group.pop('buckets').items()):
                point = {'utc': utc, 'resolution_s': width, **value, 'avg': value['sum'] / value['count']}
                if previous is not None and value['firstUtc'] - previous > max(width, value['cadence_s']) * 1.5:
                    point['gapBefore_s'] = value['firstUtc'] - previous
                previous = value['lastUtc']
                points.append(point)
            group['points'] = points
            result['series'].append(group)
        gaps = connection.execute('SELECT utc,detail FROM gaps WHERE utc>=? AND utc<? ORDER BY utc LIMIT 2049', (start, end)).fetchall()
        result['coverage'] = [{'utc': utc, **json.loads(detail)} for utc, detail in gaps[:2048]]
        if len(gaps) > 2048:
            result['errors'].append('coverage_output_truncated')
        if result['series']:
            result['status'] = 'partial' if result['errors'] else 'available'
    except (sqlite3.Error, OSError, ValueError, TypeError, struct.error, ImportError, RuntimeError):
        result['errors'].append('series_unreadable')
        result['status'] = 'partial' if result['series'] else 'unavailable'
    finally:
        if connection is not None:
            connection.close()
    return result
