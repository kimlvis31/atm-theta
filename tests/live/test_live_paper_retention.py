"""Explicit, conservative log retention; importing performs no filesystem I/O.

ATM_PAPER_RETENTION=check|compact enables the operator test. A JSON list in
ATM_PAPER_RETENTION_GENERATIONS names paths relative to logs with generation,
pid, created, completed=true, preserve_issue=false and the original sha256.
ATM_PAPER_RETENTION_PROTECTED optionally lists paths to preserve unconditionally.
Only completed previous generations with matching launch/header/OS identities
qualify. Errors/anomalies additionally require an explicit issue_review object in
the same candidate metadata: source_sha256, scope=all_records, unresolved=false
and resolved=true. No separate review files are created or required.

Above 17 GB compact targets 15 GB. Current/latest generations, links, sensitive
data and unresolved evidence remain untouched. Only final gzip/summary artifacts
are written. Complete decompression, original byte count and SHA-256 must match
before removing redundant raw evidence. Interrupted artifacts are never replaced.
"""
from collections import Counter
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import stat
import time
import unittest


ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / 'logs'
TRIGGER, TARGET, CEILING = 17_000_000_000, 15_000_000_000, 20_000_000_000
NAME = re.compile(r'(collector_observer|paper_test|paper_monitor|monitor|db_timing|db_stages|paper_perf)_(\d+)(?:_[0-9T]+)?\.jsonl\Z')
LAUNCH = re.compile(r'launch_(\d+)\.json\Z')
EXIT_REASONS = {'process_exited', 'process_identity_changed', 'process_exited_or_identity_changed',
                'original_target_exited'}
SECRET = re.compile(r'password|passwd|hashedpassword|secret|token|authkey|apikey|credential|privatekey', re.I)
SECRET_TEXT = re.compile(r'(?i)(?:password|passwd|secret(?:[_ -]?key)?|api[_ -]?key|auth[_ -]?key|token)\s*["\x27]?\s*[:=]|Bearer\s+\S+|\w+://[^\s/]*@')
ISSUE = re.compile(r'error|fail|anomal|abnormal|unresolved|missing|mismatch|reject|incomplete|truncat|unsampled|minute_gap|missed_scheduled|budget_stop', re.I)
START_EVENTS = {
    'monitor': {'monitor_start'}, 'db_timing': {'timing_start'}, 'db_stages': {'stage_start'},
    'paper_perf': {'performance_start'}, 'collector_observer': {'collector_observer_start'},
    'paper_test': {'paper_target_validated'},
    'paper_monitor': {'paper_target_validated', 'paper_monitor_started'}}
END_EVENTS = {
    'monitor': {'monitor_summary'}, 'db_timing': {'timing_stop'}, 'db_stages': {'timing_stop'},
    'paper_perf': {'performance_end'}, 'collector_observer': {'collector_observer_complete'},
    'paper_test': {'paper_run_complete'}, 'paper_monitor': {'paper_run_complete', 'paper_monitor_complete'}}
MAX_METRICS = 4096


class RetentionRefusal(ValueError):
    """Static refusal codes and narrowly selected evidence can be safely emitted."""
    def __init__(self, reason, **evidence):
        super().__init__(reason)
        allowed = {'issue_record_count', 'issue_fingerprint', 'sha256', 'records', 'source_bytes'}
        self.evidence = {key: value for key, value in evidence.items() if key in allowed}


def emit(event, **values):
    print(json.dumps({'event': event, 'observerEpochSeconds': time.time(), **values},
                     ensure_ascii=True, allow_nan=False), flush=True)


def relative_path(value):
    if not isinstance(value, str) or not value or any(ord(character) < 32 for character in value):
        raise RetentionRefusal('invalid_relative_path')
    normalized = value.replace('\\', '/')
    relative = PurePosixPath(normalized)
    if relative.is_absolute() or PureWindowsPath(value).drive or '..' in relative.parts or ':' in normalized:
        raise RetentionRefusal('path_outside_log_root')
    return Path(*relative.parts)


def link_metadata_safe(info, *, symlink=False, junction=False):
    return (not symlink and not junction and getattr(info, 'st_nlink', 1) == 1 and
            not (getattr(info, 'st_file_attributes', 0) & 0x400))


def safe_path(value, *, regular=True):
    """Inspect original components before resolving symlinks or junctions."""
    relative = relative_path(value)
    base, current = LOGS.absolute(), LOGS.absolute()
    for part in (None, *relative.parts):
        if part is not None:
            current = current / part
        info = current.lstat()
        if (current.is_symlink() or getattr(current, 'is_junction', lambda: False)() or
                getattr(info, 'st_file_attributes', 0) & 0x400):
            raise RetentionRefusal('linked_path_protected')
    if not current.resolve().is_relative_to(base.resolve()):
        raise RetentionRefusal('path_outside_log_root')
    info = current.stat()
    if regular and (not stat.S_ISREG(info.st_mode) or not link_metadata_safe(info)):
        raise RetentionRefusal('nonregular_or_hardlinked_file_protected')
    return current


def eligible(metadata, *, active_generation, latest_generation, alive, unchanged, protected=False):
    """Filesystem-free policy; identity and completion proof are checked separately."""
    try:
        relative = relative_path(metadata.get('path'))
        match = NAME.fullmatch(relative.name) if legacy_test_path(relative) else None
    except (RetentionRefusal, TypeError):
        return False
    return bool(match and not protected and type(metadata.get('generation')) is int and
                0 < int(match.group(2)) == metadata['generation'] < active_generation and
                metadata['generation'] < latest_generation and metadata.get('completed') is True and
                metadata.get('preserve_issue') is False and type(metadata.get('pid')) is int and
                metadata['pid'] > 0 and type(metadata.get('created')) in (int, float) and
                math.isfinite(metadata['created']) and metadata['created'] > 0 and not alive and unchanged and
                isinstance(metadata.get('sha256'), str) and re.fullmatch('[0-9a-f]{64}', metadata['sha256']))


def legacy_test_path(relative):
    """The legacy operator must never adopt central archive-managed evidence."""
    parent = relative.parts[:-1]
    return (parent == ('live', 'core') or len(parent) == 3 and parent[:2] == ('live', 'core')
            and re.fullmatch(r'collection\d+_\d{8}_\d{4}', parent[2]) is not None)


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _walk(value, path='', depth=0):
    if depth > 20:
        raise RetentionRefusal('unexpected_evidence_nesting')
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or SECRET.search(key):
                raise RetentionRefusal('sensitive_evidence_protected')
            key_path = (path + '.' if path else '') + key
            yield key_path, item
            yield from _walk(item, key_path, depth+1)
    elif isinstance(value, list):
        for item in value:
            yield path + '[]', item
            yield from _walk(item, path + '[]', depth+1)
    elif isinstance(value, str) and SECRET_TEXT.search(value):
        raise RetentionRefusal('sensitive_evidence_protected')
    elif type(value) is float and not math.isfinite(value):
        raise RetentionRefusal('nonfinite_evidence_protected')


def _metric(metrics, path, value):
    if path not in metrics and len(metrics) >= MAX_METRICS:
        return False
    entry = metrics.setdefault(path, {'count': 0, 'minimum': value, 'maximum': value,
                                      'first': value, 'last': value, 'mean': 0.0})
    entry['count'] += 1
    entry['minimum'] = min(entry['minimum'], value)
    entry['maximum'] = max(entry['maximum'], value)
    entry['last'] = value
    entry['mean'] = entry['mean'] * ((entry['count']-1)/entry['count']) + value/entry['count']
    if not math.isfinite(entry['mean']):
        raise RetentionRefusal('metric_aggregation_overflow')
    return True


def completion_evidence(first, last, family, pid, created, generation, recorded_pid=False):
    if first.get('event') not in START_EVENTS[family] or last.get('event') not in END_EVENTS[family]:
        raise RetentionRefusal('missing_generation_start_or_completion')
    header_created = first.get('process_created_epoch', first.get('created'))
    header_pid = first.get('pid')
    if (not finite_number(header_created) or abs(header_created-created) > 0.1 or
            header_pid not in (None, pid) or (family == 'monitor' and not recorded_pid) or
            (family != 'monitor' and header_pid != pid)):
        raise RetentionRefusal('recorded_process_identity_mismatch')
    if family in ('monitor', 'db_timing', 'db_stages') and first.get('follow_process') is not True:
        raise RetentionRefusal('observer_not_bound_to_process_identity')
    if family == 'paper_perf' and first.get('launch') != generation:
        raise RetentionRefusal('recorded_launch_generation_mismatch')
    reason = last.get('stop_reason', last.get('reason'))
    if family in ('monitor', 'db_timing', 'db_stages') and reason not in EXIT_REASONS:
        raise RetentionRefusal('observer_did_not_follow_target_exit')
    ended = last.get('completed_at', last.get('epoch', last.get('observerEpochSeconds')))
    if not finite_number(ended) or ended < created:
        raise RetentionRefusal('invalid_generation_completion_time')
    return {'pid': pid, 'created': created, 'recorded_created': header_created,
            'start_event': first['event'], 'completion_event': last['event'],
            'completion_epoch': ended, 'stop_reason': reason}


def summarize(stream, *, family, pid, created, generation):
    """Read every record; retain event/boolean/nested numeric statistics, not raw text."""
    events, booleans, metrics = Counter(), {}, {}
    issues = hashlib.sha256()
    first = last = None
    count = issue_count = omitted = 0
    issue_examples, recorded_pid = [], False
    for raw in stream:
        if not raw.strip():
            continue
        try:
            item = json.loads(raw)
        except (ValueError, UnicodeError):
            raise RetentionRefusal('malformed_evidence_protected') from None
        if not isinstance(item, dict) or not isinstance(item.get('event'), str):
            raise RetentionRefusal('unstructured_evidence_protected')
        event = item['event']
        if SECRET.search(event):
            raise RetentionRefusal('sensitive_evidence_protected')
        count += 1
        first = item if first is None else first
        last = item
        events[event] += 1
        issue_paths = {'event'} if ISSUE.search(event) else set()
        if family == 'monitor' and event == 'resources':
            members = item.get('report', {}).get('process_tree', {}).get('members', [])
            recorded_pid = recorded_pid or any(member.get('pid') == pid for member in members)
        for path, value in _walk(item):
            if ISSUE.search(path) and value not in (None, False, 0, '', [], {}):
                issue_paths.add(path)
            if path.rsplit('.', 1)[-1] in ('status', 'outcome') and value in ('error', 'failed', 'rejected', 'unknown'):
                issue_paths.add(path)
            if type(value) is bool:
                if path not in booleans and len(booleans) < MAX_METRICS:
                    booleans[path] = {'true': 0, 'false': 0}
                if path in booleans:
                    booleans[path]['true' if value else 'false'] += 1
            elif finite_number(value):
                omitted += int(not _metric(metrics, path, value))
        if issue_paths:
            issue_count += 1
            issues.update(json.dumps([count, event, sorted(issue_paths)], ensure_ascii=True).encode())
            if len(issue_examples) < 20:
                issue_examples.append({'record': count, 'event': event, 'fields': sorted(issue_paths)[:20]})
    if first is None:
        raise RetentionRefusal('empty_evidence_protected')
    identity = completion_evidence(first, last, family, pid, created, generation, recorded_pid)
    return {'records': count, 'events': dict(events), 'metrics': metrics, 'boolean_counts': booleans,
            'metric_values_omitted_from_summary': omitted, 'identity': identity,
            'issue_record_count': issue_count, 'issue_fingerprint': issues.hexdigest(),
            'issue_examples': issue_examples,
            'statistics_scope': 'Numeric/boolean fields including nested samples; arrays aggregate by field path. '
                                'Metrics beyond the summary cap remain intact in the complete gzip original.'}


def review_covers(summary, review, source_hash):
    if not summary['issue_record_count']:
        return True
    return bool(isinstance(review, dict) and review.get('source_sha256') == source_hash and
                review.get('scope') == 'all_records' and review.get('unresolved') is False and
                review.get('resolved') is True)


def digest(stream):
    result, size = hashlib.sha256(), 0
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        result.update(block)
        size += len(block)
    return result.hexdigest(), size


def verify_gzip(stream, expected_hash, expected_size):
    with gzip.GzipFile(fileobj=stream, mode='rb') as restored:
        actual_hash, actual_size = digest(restored)
    if actual_hash != expected_hash or actual_size != expected_size:
        raise RetentionRefusal('gzip_roundtrip_verification_failed_raw_retained')


def total_bytes():
    return sum(path.stat().st_size for path in LOGS.rglob('*') if path.is_file())


def identity_exited(pid, created):
    import psutil
    try:
        process = psutil.Process(pid)
        observed_created = process.create_time()
        if process.is_running() and abs(observed_created-created) <= 0.1:
            raise RetentionRefusal('original_process_identity_still_running')
        return {'pid': pid, 'created': created, 'checked_epoch': time.time(),
                'state': 'pid_reused_original_identity_exited' if abs(observed_created-created) > 0.1 else 'exited'}
    except psutil.NoSuchProcess:
        return {'pid': pid, 'created': created, 'checked_epoch': time.time(), 'state': 'exited'}


def load_launch(path):
    path = safe_path(path.relative_to(LOGS).as_posix())
    launch = json.loads(path.read_text(encoding='utf-8-sig'))
    if (type(launch.get('main')) is not int or launch['main'] <= 0 or
            not finite_number(launch.get('created')) or launch['created'] <= 0 or
            launch.get('selection_count') != 50):
        raise RetentionRefusal('invalid_launch_identity_record')
    return launch


def generation_context(path):
    launches = {}
    for launch_path in path.parent.glob('launch_*.json'):
        match = LAUNCH.fullmatch(launch_path.name)
        if not match:
            continue
        number = int(match.group(1))
        if number in launches:
            raise RetentionRefusal('ambiguous_launch_generation')
        launches[number] = launch_path
    family, generation_text = NAME.fullmatch(path.name).groups()
    generation = int(generation_text)
    if generation not in launches:
        raise RetentionRefusal('generation_has_no_recorded_launch_identity')
    launch = load_launch(launches[generation])
    active = max(launches)
    load_launch(launches[active])
    latest = max(int(match.group(2)) for candidate in path.parent.glob('*.jsonl')
                 if (match := NAME.fullmatch(candidate.name)) and match.group(1) == family)
    return family, generation, active, latest, launch


def inspect_candidate(metadata, protected=()):
    relative = relative_path(metadata.get('path')).as_posix()
    if not legacy_test_path(relative_path(relative)):
        raise RetentionRefusal('managed_or_nonlegacy_evidence_protected')
    if relative in protected:
        raise RetentionRefusal('explicitly_protected_evidence')
    path = safe_path(relative)
    if not NAME.fullmatch(path.name):
        raise RetentionRefusal('non_test_evidence_protected')
    family, generation, active, latest, launch = generation_context(path)
    if (metadata.get('pid') != launch['main'] or not finite_number(metadata.get('created')) or
            abs(metadata['created']-launch['created']) > 0.1):
        raise RetentionRefusal('manifest_launch_identity_mismatch')
    if not eligible(metadata, active_generation=active, latest_generation=latest,
                    alive=False, unchanged=True):
        raise RetentionRefusal('current_latest_or_unapproved_generation_protected')
    exit_proof = identity_exited(metadata['pid'], metadata['created'])
    before = path.stat()
    with path.open('rb') as stream:
        source_hash, source_size = digest(stream)
    if source_hash != metadata['sha256'] or source_size != before.st_size:
        raise RetentionRefusal('original_sha256_or_size_mismatch')
    with path.open('rb') as stream:
        summary = summarize(stream, family=family, pid=metadata['pid'], created=metadata['created'],
                            generation=generation)
    review = metadata.get('issue_review')
    if not review_covers(summary, review, source_hash):
        raise RetentionRefusal('unresolved_or_unreviewed_issue_evidence_protected',
                               issue_record_count=summary['issue_record_count'],
                               issue_fingerprint=summary['issue_fingerprint'], sha256=source_hash,
                               records=summary['records'], source_bytes=source_size)
    summary.update({'schema': 2, 'source': relative, 'sha256': source_hash, 'source_bytes': source_size,
                    'generation': generation, 'family': family, 'exit_proof': exit_proof,
                    'issue_review': {'resolved': True, 'unresolved': False, 'scope': 'all_records',
                                     'source_sha256': source_hash} if summary['issue_record_count'] else None})
    return path, before, summary


def unchanged_source(path, before, source_hash):
    path = safe_path(path.relative_to(LOGS).as_posix())
    after = path.stat()
    if (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) != \
            (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns):
        raise RetentionRefusal('raw_evidence_changed_raw_retained')
    with path.open('rb') as stream:
        if digest(stream) != (source_hash, before.st_size):
            raise RetentionRefusal('raw_evidence_changed_raw_retained')


def compact(metadata, protected=()):
    path, before, summary = inspect_candidate(metadata, protected)
    archive, summary_path = path.with_suffix('.jsonl.gz'), path.with_suffix('.jsonl.summary.json')
    if archive.exists() or archive.is_symlink() or summary_path.exists() or summary_path.is_symlink():
        raise RetentionRefusal('existing_archive_artifacts_require_review_raw_retained')
    if total_bytes() + before.st_size + 1_000_000 >= CEILING:
        raise RetentionRefusal('insufficient_archive_headroom_raw_retained')
    unchanged_source(path, before, summary['sha256'])
    with path.open('rb') as source, archive.open('xb') as destination:
        written = 0
        with gzip.GzipFile(filename=path.name, fileobj=destination, mode='wb', mtime=0) as compressed:
            for block in iter(lambda: source.read(1024 * 1024), b''):
                compressed.write(block)
                written += len(block)
                if written >= 16 * 1024 * 1024:
                    written = 0
                    if total_bytes() >= CEILING-1_000_000:
                        raise RetentionRefusal('archive_budget_exhausted_raw_retained')
        destination.flush()
        os.fsync(destination.fileno())
    with archive.open('rb') as stream:
        verify_gzip(stream, summary['sha256'], summary['source_bytes'])
    with archive.open('rb') as stream:
        archive_hash, archive_size = digest(stream)
    summary.update({'gzip_bytes': archive_size, 'archive_sha256': archive_hash, 'roundtrip_verified': True,
                    'restoration': {'codec': 'gzip', 'original_relative_path': summary['source'],
                                    'sha256': summary['sha256'], 'bytes': summary['source_bytes']}})
    with summary_path.open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, ensure_ascii=True, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    # Compression can be long: repeat launch/latest, OS identity, review and link
    # checks before deleting anything. All ambiguous outcomes retain the raw file.
    current_path, _, current = inspect_candidate(metadata, protected)
    if current['sha256'] != summary['sha256']:
        raise RetentionRefusal('raw_evidence_changed_raw_retained')
    safe_path(archive.relative_to(LOGS).as_posix())
    safe_path(summary_path.relative_to(LOGS).as_posix())
    with archive.open('rb') as stream:
        verify_gzip(stream, summary['sha256'], summary['source_bytes'])
    with archive.open('rb') as stream:
        if digest(stream) != (archive_hash, archive_size):
            raise RetentionRefusal('archive_changed_raw_retained')
    with summary_path.open(encoding='utf-8') as stream:
        if json.load(stream) != summary:
            raise RetentionRefusal('summary_verification_failed_raw_retained')
    unchanged_source(current_path, before, summary['sha256'])
    path.unlink()
    emit('paper_retention_compacted', source=summary['source'], generation=summary['generation'],
         records=summary['records'], source_bytes=summary['source_bytes'], gzip_bytes=archive_size,
         sha256=summary['sha256'], roundtrip_verified=True,
         summary=summary_path.relative_to(LOGS).as_posix())


class RetentionPolicyTests(unittest.TestCase):
    def metadata(self, family='monitor'):
        return {'path': 'live/core/' + family + '_01.jsonl', 'generation': 1,
                'pid': 123, 'created': 1000.0, 'completed': True,
                'preserve_issue': False, 'sha256': 'a' * 64}

    def records(self, family):
        first = {'event': next(iter(START_EVENTS[family])), 'pid': 123, 'created': 1000.0,
                 'process_created_epoch': 1000.0, 'follow_process': True, 'launch': 1}
        last = {'event': next(iter(END_EVENTS[family])), 'epoch': 2000.0, 'completed_at': 2000.0,
                'reason': 'process_identity_changed', 'stop_reason': 'process_exited_or_identity_changed'}
        return [first, {'event': 'resources', 'report': {'process_tree': {'members': [{'pid': 123, 'rss_bytes': 16}]}},
                        'query': {'duration_ms': 3}, 'healthy': True}, last]

    def inspect_memory(self, family, records):
        raw = b''.join(json.dumps(record).encode() + b'\r\n' for record in records)
        return summarize(io.BytesIO(raw), family=family, pid=123, created=1000.0, generation=1)

    def testActualFamiliesRequireOldApprovedGeneration(self):
        for family in START_EVENTS:
            base = self.metadata(family)
            self.assertTrue(eligible(base, active_generation=3, latest_generation=2, alive=False, unchanged=True))
            self.assertFalse(eligible(base, active_generation=1, latest_generation=2, alive=False, unchanged=True))
            self.assertFalse(eligible(base, active_generation=3, latest_generation=1, alive=False, unchanged=True))
            self.assertFalse(eligible(base, active_generation=3, latest_generation=2, alive=True, unchanged=True))
            self.assertFalse(eligible(base, active_generation=3, latest_generation=2, alive=False, unchanged=False))
            self.assertFalse(eligible(base, active_generation=3, latest_generation=2, alive=False, unchanged=True, protected=True))
        for change in ({'path': '../monitor_01.jsonl'}, {'path': 'C:\\logs\\monitor_01.jsonl'},
                       {'path': '\\\\host\\logs\\monitor_01.jsonl'}, {'path': 'live.log'},
                       {'completed': False}, {'preserve_issue': True}, {'generation': 2},
                       {'sha256': 'bad'}, {'pid': -1}, {'created': float('nan')}):
            self.assertFalse(eligible({**self.metadata(), **change}, active_generation=3,
                                      latest_generation=2, alive=False, unchanged=True))

    def testManagedLogsCannotBeAdoptedByLegacyRetention(self):
        for path in ('live/diagnostics/run/monitor_01.jsonl', 'live/core/normal/monitor_01.jsonl',
                     'live/core/abnormal/monitor_01.jsonl', 'live/core/trace/monitor_01.jsonl',
                     'research/core/monitor_01.jsonl', 'live/core/paper_samples_20261129.jsonl',
                     'live/core/2026-11-29.log', 'live/core/collection50_20261214_2321/2026-11-29.log'):
            self.assertFalse(eligible({**self.metadata(), 'path': path}, active_generation=3,
                                      latest_generation=2, alive=False, unchanged=True))
        self.assertTrue(eligible({**self.metadata(), 'path': 'live/core/collection50_20261214_2321/monitor_01.jsonl'},
                                active_generation=3, latest_generation=2, alive=False, unchanged=True))

    def testRecordedFormatsBindHeaderFooterAndPidWithoutFiles(self):
        for family in START_EVENTS:
            records = self.records(family)
            summary = self.inspect_memory(family, records)
            self.assertEqual(summary['identity']['pid'], 123)
            self.assertEqual(summary['metrics']['query.duration_ms']['mean'], 3)
            self.assertEqual(summary['metrics']['report.process_tree.members[].rss_bytes']['maximum'], 16)
            records[0]['process_created_epoch'] = 999.0
            with self.assertRaises(RetentionRefusal):
                self.inspect_memory(family, records)
        records = self.records('monitor')
        records[1]['report']['process_tree']['members'][0]['pid'] = 456
        with self.assertRaises(RetentionRefusal):
            self.inspect_memory('monitor', records)
        records = self.records('db_timing')
        records[-1].update(reason='deadline', stop_reason='deadline')
        with self.assertRaises(RetentionRefusal):
            self.inspect_memory('db_timing', records)
        with self.assertRaises(RetentionRefusal):
            self.inspect_memory('paper_perf', self.records('paper_perf')[:-1])

    def testOsIdentityCheckDistinguishesRunningExitedAndReusedPid(self):
        import psutil
        from unittest import mock
        process = mock.Mock()
        process.is_running.return_value = True
        process.create_time.return_value = 1000.0
        with mock.patch.object(psutil, 'Process', return_value=process):
            with self.assertRaises(RetentionRefusal):
                identity_exited(123, 1000.0)
            process.create_time.return_value = 2000.0
            self.assertEqual(identity_exited(123, 1000.0)['state'], 'pid_reused_original_identity_exited')
        with mock.patch.object(psutil, 'Process', side_effect=psutil.NoSuchProcess(123)):
            self.assertEqual(identity_exited(123, 1000.0)['state'], 'exited')

    def testUnresolvedIssuesNeedExactReviewAndSecretsNeverQualify(self):
        records = self.records('monitor')
        records.insert(2, {'event': 'component_error', 'component': 'physical_volume'})
        summary = self.inspect_memory('monitor', records)
        self.assertEqual(summary['issue_record_count'], 1)
        self.assertFalse(review_covers(summary, None, 'a'*64))
        review = {'source_sha256': 'a'*64, 'scope': 'all_records',
                  'unresolved': False, 'resolved': True}
        self.assertTrue(review_covers(summary, review, 'a'*64))
        for change in ({'unresolved': True}, {'resolved': False}, {'source_sha256': 'b'*64},
                       {'scope': 'some_records'}):
            self.assertFalse(review_covers(summary, {**review, **change}, 'a'*64))
        for secret in ({'nested': [{'apiKey': 'x'}]}, {'text': 'password=x'}, {'text': 'postgres://name:pass@host'}):
            records = self.records('monitor')
            records[1].update(secret)
            with self.assertRaises(RetentionRefusal):
                self.inspect_memory('monitor', records)

    def testAllOriginalBytesRestoreAndCorruptionOrLinksAreRejected(self):
        raw = ('{"event":"sample","text":"한글"}\r\n\n' * 3).encode()
        original_hash, size = digest(io.BytesIO(raw))
        compressed = gzip.compress(raw, mtime=0)
        verify_gzip(io.BytesIO(compressed), original_hash, size)
        self.assertEqual(gzip.decompress(compressed), raw)
        for expected_hash, expected_size in (('b'*64, size), (original_hash, size+1)):
            with self.assertRaises(RetentionRefusal):
                verify_gzip(io.BytesIO(compressed), expected_hash, expected_size)
        with self.assertRaises((OSError, EOFError)):
            verify_gzip(io.BytesIO(compressed[:-5]), original_hash, size)
        from types import SimpleNamespace
        regular = SimpleNamespace(st_nlink=1, st_file_attributes=0)
        self.assertTrue(link_metadata_safe(regular))
        self.assertFalse(link_metadata_safe(regular, symlink=True))
        self.assertFalse(link_metadata_safe(regular, junction=True))
        self.assertFalse(link_metadata_safe(SimpleNamespace(st_nlink=2, st_file_attributes=0)))
        self.assertFalse(link_metadata_safe(SimpleNamespace(st_nlink=1, st_file_attributes=0x400)))


class RetentionOperatorTests(unittest.TestCase):
    def test_explicit_retention_operation(self):
        mode = os.environ.get('ATM_PAPER_RETENTION')
        if mode not in ('check', 'compact'):
            self.skipTest('ATM_PAPER_RETENTION=check|compact required')
        entries = json.loads(os.environ.get('ATM_PAPER_RETENTION_GENERATIONS', '[]'))
        protected = json.loads(os.environ.get('ATM_PAPER_RETENTION_PROTECTED', '[]'))
        self.assertIsInstance(entries, list)
        self.assertIsInstance(protected, list)
        protected = {relative_path(value).as_posix() for value in protected}
        total = total_bytes()
        emit('paper_retention_budget', bytes=total, trigger=TRIGGER, target=TARGET, ceiling=CEILING, mode=mode)
        seen = set()
        for metadata in sorted(entries, key=lambda item: item.get('generation', 0)):
            if mode == 'compact' and (total <= TRIGGER or total_bytes() <= TARGET):
                break
            source = None
            try:
                source = relative_path(metadata.get('path')).as_posix()
                if source in seen:
                    raise RetentionRefusal('duplicate_manifest_source')
                seen.add(source)
                if mode == 'compact':
                    compact(metadata, protected)
                else:
                    _, _, summary = inspect_candidate(metadata, protected)
                    emit('paper_retention_candidate', source=source, eligible=True,
                         generation=summary['generation'], records=summary['records'],
                         source_bytes=summary['source_bytes'], sha256=summary['sha256'])
            except Exception as error:
                emit('paper_retention_candidate_protected', source=source,
                     reason=str(error) if type(error) is RetentionRefusal else 'inspection_failed_raw_retained',
                     error_type=type(error).__name__,
                     **(error.evidence if type(error) is RetentionRefusal else {}))
        remaining = total_bytes()
        emit('paper_retention_result', bytes=remaining, target_met=remaining <= TARGET,
             warning='Protected or active evidence prevents further compaction' if remaining > TRIGGER else None)
        self.assertLess(remaining, CEILING, '20 GB ceiling reached; protected sources remain untouched')
