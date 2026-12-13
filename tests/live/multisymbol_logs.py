"""Bounded, read-only observation of core JSON logs; never return messages."""

from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
import re


class LiveLogObserver:
    FILE_BYTES = 256 * 1024
    POLL_BYTES = 2 * 1024 * 1024
    MAX_EVENTS = 100

    def __init__(self, root, started_at):
        self.directory = root / 'logs' / 'live' / 'core'
        self.started_at = float(started_at)
        self.previous = self.started_at
        self.files = {}

    def poll(self, now):
        now = float(now)
        result = {'observed_at': now, 'since': self.previous, 'counts': {},
                  'events': [], 'gaps': [], 'files': [], 'bytes_read': 0}

        def gap(reason, filename=None, **details):
            if len(result['gaps']) < 100:
                result['gaps'].append(dict(reason=reason, file=filename, **details))
            else:
                result['gap_details_omitted'] = result.get('gap_details_omitted', 0) + 1

        if now < self.previous:
            gap('clock_moved_backwards')
            return result
        # LogWriter uses the host's local date, not the record's UTC timestamp.
        first = datetime.fromtimestamp(self.previous).date()
        last = datetime.fromtimestamp(now).date()
        if (last - first).days > 7:
            gap('date_window_limited', from_epoch=self.previous, to_epoch=now)
            first = last - timedelta(days=7)
        names = set(self.files)
        while first <= last:
            day = first.isoformat()
            names.add(day + '.log')
            for index, path in enumerate(self.directory.glob(day + '.*.log')):
                if index >= 100:
                    gap('rotation_discovery_limited', day)
                    break
                if re.fullmatch(day + r'\.[0-9]+\.log', path.name):
                    names.add(path.name)
            first += timedelta(days=1)
        if len(names) > 10:
            dropped = sorted(names)[:-10]
            gap('tracked_dates_limited', count=len(dropped))
            names.difference_update(dropped)
            for name in dropped:
                self.files.pop(name, None)
        counts = Counter()
        for name in sorted(names):
            path = self.directory / name
            state = self.files.get(name)
            try:
                with path.open('rb') as stream:
                    stat = os.fstat(stream.fileno())
                    identity = (stat.st_dev, stat.st_ino)
                    size = stat.st_size
                    fresh = state is None
                    changed = state is not None and state['identity'] != identity
                    truncated = state is not None and size < state['offset']
                    if changed or truncated:
                        gap('file_replaced' if changed else 'file_truncated', name,
                            previous_offset=state['offset'], current_size=size,
                            duplicate_observation_possible=True)
                    if fresh or changed or truncated:
                        state = {'identity': identity, 'offset': 0}
                        self.files[name] = state
                        if fresh:
                            gap('initial_range_unverified', name,
                                from_epoch=self.started_at, to_epoch=now,
                                duplicate_observation_possible='.' in name[:-4])
                    budget = min(self.FILE_BYTES, self.POLL_BYTES - result['bytes_read'])
                    if budget <= 0:
                        gap('poll_read_limit', name, unread_bytes=max(0, size - state['offset']))
                        continue
                    offset = state['offset']
                    skip = size - offset > budget
                    if skip:
                        new_offset = size - budget
                        gap('unread_bytes_skipped', name, byte_start=offset, byte_end=new_offset)
                        offset = new_offset
                    stream.seek(offset)
                    data = stream.read(budget)
                    result['bytes_read'] += len(data)
                    if skip:
                        boundary = data.find(b'\n')
                        discarded = len(data) if boundary < 0 else boundary + 1
                        gap('alignment_bytes_skipped', name, byte_start=offset,
                            byte_end=offset + discarded)
                        offset += discarded
                        data = data[discarded:]
                    complete = data.rfind(b'\n') + 1
                    if complete < len(data):
                        gap('partial_line_pending', name, byte_offset=offset + complete,
                            pending_bytes=len(data) - complete)
                    discard_partial = complete == 0 and len(data) == budget
                    if discard_partial:
                        gap('oversized_partial_line_skipped', name, byte_offset=offset,
                            byte_length=len(data))
                    for line in data[:complete].splitlines(keepends=True):
                        line_offset = offset
                        offset += len(line)
                        if len(line) > 65536:
                            gap('oversized_line', name, byte_offset=line_offset)
                            continue
                        try:
                            record = json.loads(line)
                            stamp = datetime.fromisoformat(record['timestamp'])
                            if stamp.tzinfo is None:
                                raise ValueError('timezone missing')
                            epoch = stamp.timestamp()
                            level, message = record['level'], record['message']
                            process = record['process']
                            if not all(isinstance(value, str) for value in (level, message, process)):
                                raise ValueError('invalid fields')
                        except (ValueError, TypeError, KeyError, OverflowError):
                            gap('invalid_json_record', name, byte_offset=line_offset)
                            continue
                        if epoch < self.started_at:
                            continue
                        if epoch > now:
                            gap('timestamp_pending', name, byte_offset=line_offset)
                            offset = line_offset
                            break
                        tags = []
                        if level in ('WARNING', 'ERROR', 'CRITICAL'):
                            tags.append(level)
                        lower = message.lower()
                        for tag, pattern in (
                                ('collection_exception', r'exception|traceback|collection.*fail|fetch.*fail'),
                                ('disconnect', r'disconnect|connection.*(?:closed|lost|reset)|websocket.*closed'),
                                ('rate_limit', r'rate.?limit|too many requests|\b429\b|\b418\b'),
                                ('timeout', r'timeout|timed out'),
                                ('history_paused', r'history fetch paused'),
                                ('history_resumed', r'history fetch resumed')):
                            if re.search(pattern, lower):
                                tags.append(tag)
                        counts.update(tags)
                        if tags and len(result['events']) < self.MAX_EVENTS:
                            safe_process = process if re.fullmatch(
                                r'(?:MAIN|DATAMANAGER|BINANCEAPI|HISTORYFETCHER|WORKER|ANALYZER|TRADEMANAGER|SIMULATIONMANAGER|NEURALNETWORKMANAGER)[0-9]*', process
                            ) else 'sha256:' + hashlib.sha256(process.encode()).hexdigest()[:16]
                            result['events'].append({'timestamp': epoch, 'process': safe_process,
                                                     'file': name, 'byte_offset': line_offset,
                                                     'byte_length': len(line), 'categories': tags})
                        elif tags:
                            result['event_locations_omitted'] = result.get('event_locations_omitted', 0) + 1
                    if discard_partial:
                        offset += len(data)
                    state['offset'] = offset
                    result['files'].append({'file': name, 'offset': offset, 'size': size})
            except FileNotFoundError:
                gap('file_missing', name)
            except OSError as exc:
                gap('file_unreadable', name, error_type=type(exc).__name__)
        result['counts'] = dict(counts)
        self.previous = now
        return result
