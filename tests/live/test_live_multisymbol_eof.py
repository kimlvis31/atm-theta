"""Opt-in bounded EOF observer. Run only through tests/run_tests.py.
ATM_MULTI_EOF=watch requires ATM_MULTI_PID, ATM_MULTI_CREATED, ATM_MULTI_UNTIL.
ATM_MULTI_FOLLOW=1 follows the verified PID/creation time without a time limit
or ATM_MULTI_UNTIL, and stops when that identity exits.
verify is offline; replay reads only the fixed historical Docker log window.
No raw log or SQL text is retained or emitted.
"""
from collections import OrderedDict
from datetime import datetime, timezone, timedelta
import math
import os
import queue
import re
import subprocess
import threading
import time
import unittest

from test_live_multisymbol_recheck import emit

STAMP = r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z'
EOF = re.compile(r'^(' + STAMP + r')\s+\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:\.\d+)? UTC \[(\d+)\] ERROR:\s+unexpected data beyond EOF in block (\d+) of relation (base/\d+/\d+)(?:\s|$)')
TS = re.compile(r'^(' + STAMP + r')\s')


def parse(line):
    match = EOF.match(line)
    if not match:
        return None
    stamp, pid, block, relation = match.groups()
    return dict(docker_timestamp=stamp, backend=int(pid), relation=relation, block=int(block))


class Bursts:
    def __init__(self):
        self.items = OrderedDict()

    def add(self, event, now):
        key = (event['backend'], event['relation'], event['block'])
        old = self.items.get(key)
        fresh = old is None or now-old['last'] > 5
        if fresh:
            old = dict(count=0, first=now, last=now, due=now+1, pending=True)
            self.items[key] = old
        old['count'] += 1
        old['last'] = now
        self.items.move_to_end(key)
        if len(self.items) > 1024:
            raise RuntimeError('burst_capacity')
        return key, old, fresh


class LogStream:
    """Always drain both Docker streams, with bounded lines and queue."""
    def __init__(self, since, replay=False):
        args = ['docker', 'logs', '--timestamps', '--since', since]
        args += ['--until', '2026-12-13T19:27:01Z'] if replay else ['--follow']
        self.proc = subprocess.Popen(args+['atmTheta'], stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT)
        self.events = queue.Queue(maxsize=4096)
        self.overflow = threading.Event()
        self.done = threading.Event()
        self.lines = self.long_lines = 0
        self.error = None
        self.thread = threading.Thread(target=self._drain, daemon=True)
        self.thread.start()

    def _drain(self):
        try:
            while True:
                line = self.proc.stdout.readline(16385)
                if not line:
                    break
                if len(line) > 16384 or not line.endswith(b'\n'):
                    self.long_lines += 1
                    while line and not line.endswith(b'\n'):
                        line = self.proc.stdout.readline(16385)
                    continue
                self.lines += 1
                value = line.decode('utf-8', errors='replace')
                stamp = TS.match(value)
                event = parse(value)
                # Raw text is discarded here, including Docker error output.
                if stamp:
                    try:
                        self.events.put_nowait((stamp.group(1), event))
                    except queue.Full:
                        self.overflow.set()
        except Exception as error:
            self.error = type(error).__name__
        finally:
            self.done.set()

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=3)
        self.thread.join(timeout=3)
        self.proc.stdout.close()


def overlap(stamp):
    # Docker accepts RFC3339 seconds; overlap is deduplicated by occurrence count.
    stamp = re.sub(r'\.\d+Z$', 'Z', stamp)
    return (datetime.fromisoformat(stamp.replace('Z', '+00:00'))-timedelta(seconds=2)).isoformat().replace('+00:00', 'Z')


class LiveMultisymbolEOF(unittest.TestCase):
    def test_eof(self):
        mode = os.environ.get('ATM_MULTI_EOF')
        if mode not in ('watch', 'verify', 'replay'):
            self.skipTest('Explicit ATM_MULTI_EOF required')
        if mode == 'verify':
            from multisymbol_eof_capture import verify_capture
            verify_capture()
            line = ('2026-12-13T19:26:57.285072803Z 2026-12-13 19:26:57.284 UTC '
                    '[20940] ERROR:  unexpected data beyond EOF in block 268 of relation base/16384/13307685')
            event = parse(line)
            self.assertEqual(event['backend'], 20940)
            self.assertEqual(event['block'], 268)
            self.assertEqual(event['relation'], 'base/16384/13307685')
            self.assertIsNone(parse('sensitive non-event'))
            bursts = Bursts()
            self.assertTrue(bursts.add(event, 1)[2])
            self.assertFalse(bursts.add(event, 1.1)[2])
            self.assertEqual(bursts.add(event, 2)[1]['count'], 3)
            self.assertTrue(bursts.add(event, 8)[2])
            emit('eof_verify', status='ok', synthetic=True, parsing=True, burst_grouping=True)
            return
        stream = cap = None
        reason, count, restarts = 'failed', 0, 0
        immediate_probes = followup_probes = 0
        prefix = 'eof_replay' if mode == 'replay' else 'eof'
        try:
            now = time.time()
            since = ('2026-12-13T19:26:56Z' if mode == 'replay' else
                     (datetime.now(timezone.utc)-timedelta(seconds=2)).isoformat().replace('+00:00', 'Z'))
            if mode == 'watch':
                import psutil
                pid, created = int(os.environ['ATM_MULTI_PID']), float(os.environ['ATM_MULTI_CREATED'])
                follow = os.environ.get('ATM_MULTI_FOLLOW') == '1'
                until = math.inf if follow else float(os.environ['ATM_MULTI_UNTIL'])
                if (pid <= 0 or not math.isfinite(created) or created <= 0 or
                        (not follow and (not math.isfinite(until) or not now < until <= now+86400))):
                    raise ValueError('bounds')
                process = psutil.Process(pid)
                stop_tick = time.monotonic()+until-now
            else:
                until, stop_tick = now+60, time.monotonic()+60
            def alive():
                if time.time() >= until or time.monotonic() >= stop_tick:
                    return 'deadline'
                if mode == 'watch':
                    try:
                        if (not process.is_running() or abs(process.create_time()-created) > .01
                                or (follow and process.status() == psutil.STATUS_ZOMBIE)):
                            return 'process_identity_lost'
                    except psutil.NoSuchProcess:
                        return 'process_exited'
                return None
            reason = alive()
            if reason:
                return
            from multisymbol_eof_capture import Capture
            cap = Capture()
            preflight = cap.open()
            failed_probes = [name for name, value in preflight.items()
                             if isinstance(value, dict) and value.get('ok') is False]
            emit(prefix+'_preflight', present_snapshot=mode == 'replay',
                 status='degraded' if failed_probes else 'ready', failed_probes=failed_probes, **preflight)
            if not preflight.get('identity', {}).get('ok'):
                raise RuntimeError('capture_connection_unavailable')
            stream = LogStream(since, mode == 'replay')
            emit(prefix+'_start', until_epoch=None if mode == 'watch' and follow else until,
                 follow_process=mode == 'watch' and follow,
                 historical=mode == 'replay', capture_enabled=cap is not None,
                 pid=pid if mode == 'watch' else None, process_created_epoch=created if mode == 'watch' else None,
                 observer_pid=os.getpid())
            bursts, seen, generation = Bursts(), OrderedDict(), {}
            last_stamp, heartbeat, started = None, time.monotonic(), time.monotonic()
            ready = timestamp_ready = False
            while True:
                reason = alive()
                if reason:
                    break
                if stream.overflow.is_set() or stream.error:
                    raise RuntimeError('log_drain_failed')
                try:
                    stamp, event = stream.events.get(timeout=.2)
                    last_stamp = stamp
                    if not timestamp_ready:
                        emit(prefix+'_stream_ready', docker_timestamp=stamp, evidence='timestamped_record')
                        ready = timestamp_ready = True
                    cutoff = datetime.fromisoformat(overlap(stamp).replace('Z', '+00:00'))
                    for old_signature in list(seen):
                        if datetime.fromisoformat(old_signature[0].replace('Z', '+00:00')) < cutoff:
                            del seen[old_signature]
                            generation.pop(old_signature, None)
                    if event:
                        signature = tuple(event.values())
                        generation[signature] = generation.get(signature, 0)+1
                        occurrence = generation[signature]
                        if occurrence > seen.get(signature, 0):
                            seen[signature] = occurrence
                            count += 1
                            key, burst, fresh = bursts.add(event, time.monotonic())
                            emit(prefix+'_event', **event, received_epoch=time.time(), count=count,
                                 burst_count=burst['count'], historical=mode == 'replay')
                            if fresh and cap:
                                emit(prefix+'_capture', phase='immediate', present_snapshot=mode == 'replay', **cap.capture(*key))
                                immediate_probes += 1
                        if len(seen) > 8192:
                            raise RuntimeError('reconnect_overlap_capacity')
                except queue.Empty:
                    pass
                tick = time.monotonic()
                for key, burst in list(bursts.items.items()):
                    if burst['pending'] and tick >= burst['due']:
                        burst['pending'] = False
                        if cap:
                            emit(prefix+'_capture', phase='followup', burst_count=burst['count'], present_snapshot=mode == 'replay', **cap.capture(*key))
                            followup_probes += 1
                    if tick-burst['last'] > 10:
                        del bursts.items[key]
                if not ready and tick-started >= 2 and stream.proc.poll() is None:
                    emit(prefix+'_stream_ready', evidence='follow_process_alive', timestamped_record_seen=False)
                    ready = True
                if tick-heartbeat >= 30:
                    emit(prefix+'_heartbeat', epoch=time.time(), last_docker_timestamp=last_stamp,
                         events=count, lines=stream.lines, oversized_lines=stream.long_lines,
                         stream_alive=stream.proc.poll() is None, restarts=restarts)
                    heartbeat = tick
                if stream.done.is_set() and stream.events.empty():
                    code = stream.proc.wait(timeout=2) if mode == 'replay' else stream.proc.poll()
                    emit(prefix+'_stream_end', exit_code=code, events=count, oversized_lines=stream.long_lines)
                    if mode == 'replay':
                        self.assertEqual(code, 0)
                        self.assertEqual(count, 22, 'Historical EOF count differs from expected 22')
                        for key, burst in bursts.items.items():
                            if burst['pending']:
                                time.sleep(max(0, burst['due']-time.monotonic()))
                                emit(prefix+'_capture', phase='followup', burst_count=burst['count'],
                                     present_snapshot=True, **cap.capture(*key))
                                followup_probes += 1
                                burst['pending'] = False
                        self.assertGreater(immediate_probes, 0, 'Replay immediate probe missing')
                        self.assertGreater(followup_probes, 0, 'Replay followup probe missing')
                        emit(prefix+'_probes_verified', immediate=immediate_probes, followup=followup_probes,
                             present_snapshot=True)
                        reason = 'historical_window_complete'
                        break
                    stream.close()
                    stream = None
                    restarts += 1
                    if restarts > 5:
                        raise RuntimeError('reconnect_limit')
                    # Bounded backoff while continuing process/deadline checks.
                    retry_at = time.monotonic()+min(restarts*2, 10)
                    while time.monotonic() < retry_at and not alive():
                        time.sleep(.2)
                    if alive():
                        reason = alive()
                        break
                    since = overlap(last_stamp) if last_stamp else since
                    generation = {}
                    stream = LogStream(since)
                    started, ready, timestamp_ready = time.monotonic(), False, False
                    emit('eof_stream_reconnect', attempt=restarts, since=since)
        except Exception as error:
            emit(prefix+'_error', error_type=type(error).__name__, reason='Sanitized observer failure; raw text omitted')
            self.fail('EOF observer failed; see sanitized JSONL')
        finally:
            if stream:
                stream.close()
            if cap:
                cap.close()
            emit(prefix+'_stop', epoch=time.time(), reason=reason, events=count, restarts=restarts)
