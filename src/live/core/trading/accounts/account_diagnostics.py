"""Shared, value-free AccountShadow reports for live account observers."""
from common import diagnostics


_FIELDS = ('walletBalance', 'crossWalletBalance', 'quantity', 'entryPrice',
           'isolatedWalletBalance', 'isolated', 'leverage',
           'positionInitialMargin', 'openOrderInitialMargin', 'unrealizedPNL',
           'availableBalance', 'marginBalance', 'asset', 'position')
_REASONS = ('event-in-flight', 'not-observable', 'missing-stream-state',
            'value-mismatch', 'missing-baseline-row', 'missing-account-update')
_REASON_KEYS = frozenset(field+':'+reason for field in _FIELDS for reason in _REASONS) | frozenset(
    ('state:initial-seed', 'state:stream-invalidated'))
_COVERAGE_KEYS = frozenset(group+'.'+field for group in ('asset', 'position') for field in _FIELDS)
_COUNTS = ('seeded', 'compared', 'mismatches', 'missing', 'notVerified', 'inFlight',
           'skipped', 'events', 'orders', 'fills', 'duplicates', 'stale', 'malformed', 'invalidations')


def comparisonReport(report):
    """Keep fixed classifications and counts; never disclose account values/IDs."""
    safe = {key: report[key] for key in _COUNTS
            if key in report and isinstance(report[key], (int, float, bool))}
    if report.get('status') in ('seeded', 'matched', 'partial', 'in-flight', 'mismatch'):
        safe['status'] = report['status']
    counts = report.get('reasonCounts', {})
    if isinstance(counts, dict) and 'reasonCounts' in report:
        safe['reasonCounts'] = {key: value for key, value in counts.items()
            if isinstance(key, str) and key in _REASON_KEYS and isinstance(value, int) and value >= 0}
    coverage = report.get('coverage', {})
    if isinstance(coverage, dict) and 'coverage' in report:
        safe['coverage'] = {key: {name: value[name] for name in ('compared', 'notVerified')
            if isinstance(value.get(name), int) and value[name] >= 0}
            for key, value in coverage.items() if key in _COVERAGE_KEYS and isinstance(value, dict)}
    return safe


def publishComparison(report, mismatched=False, *, worker=None, counters=None):
    """Publish the same reconciliation health for either account event source."""
    tags = {} if worker is None else {'worker': worker}
    bad = bool(report.get('mismatches', 0) or report.get('missing', 0))
    healthy = (not bad and report.get('compared', 0) and not report.get('notVerified', 0)
               and not report.get('inFlight', 0) and not report.get('seeded', False))
    try:
        if diagnostics.enabled():
            diagnostics.observe('account_stream_comparisons', stage='shadow', **tags)
            for field in ('compared', 'mismatches', 'missing', 'notVerified', 'inFlight'):
                count = report.get(field, 0)
                if isinstance(count, int) and count >= 0:
                    diagnostics.observe('account_stream_comparison_rows', count, stage=field, **tags)
            for reason, count in report.get('reasonCounts', {}).items():
                diagnostics.observe('account_stream_comparison_rows', count, stage='reason', reason=reason, **tags)
            if counters is not None:
                for field in ('duplicates', 'stale', 'malformed', 'invalidations'):
                    count = report.get(field, 0)
                    if isinstance(count, int) and count >= 0:
                        delta = max(0, count-counters.get(field, 0))
                        if delta:
                            diagnostics.observe('account_stream_comparison_rows', delta, stage=field, **tags)
                        counters[field] = count
            if bad and not mismatched:
                diagnostics.incident('account_stream_mismatch', stage='shadow', **tags)
            elif healthy and mismatched:
                diagnostics.recover('account_stream_mismatch', stage='shadow', **tags)
    except Exception:
        # Observation failure must not change either account's trading path.
        return mismatched
    return True if bad else False if healthy else mismatched
