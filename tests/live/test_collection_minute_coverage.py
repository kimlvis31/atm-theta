"""Offline collection metadata coverage; run through tests/run_tests.py."""
import unittest


def minute_coverage(rows, lower, upper):
    """Timestamp/count metadata only, with the latest ten missing ranges."""
    saved = {int(row[0]) for row in rows}
    expected = list(range(lower, upper, 60))
    if not saved.issubset(expected):
        raise ValueError('Unexpected coverage timestamp')
    gaps = []
    for minute in expected:
        if minute in saved:
            continue
        if gaps and gaps[-1][1] + 60 == minute:
            gaps[-1][1] = minute
            gaps[-1][2] += 1
        else:
            gaps.append([minute, minute, 1])
    tail = 0
    for minute in reversed(expected):
        if minute not in saved:
            break
        tail += 1
    latest_run = 0
    if saved:
        minute = max(saved)
        while minute in saved:
            latest_run += 1
            minute -= 60
    return dict(firstEpochSeconds=min((int(row[2]) for row in rows), default=None),
                lastEpochSeconds=max((int(row[3]) for row in rows), default=None),
                rowCount=sum(int(row[1]) for row in rows), distinctMinutes=len(saved),
                latestClosedMinuteContiguousCount=tail,
                lastStoredMinuteContiguousCount=latest_run,
                gapRangeCount=len(gaps), recentGapRanges=[dict(
                    firstEpochSeconds=start, lastEpochSeconds=end, minutes=count)
                    for start, end, count in gaps[-10:]])


class CollectionMinuteCoverageTests(unittest.TestCase):
    def test_metadata_coverage_reports_recent_gaps_and_both_tail_counts(self):
        rows = [(minute, 1, minute, minute) for minute in (0, 60, 180, 240)]
        state = minute_coverage(rows, 0, 360)
        self.assertEqual(state['distinctMinutes'], 4)
        self.assertEqual(state['latestClosedMinuteContiguousCount'], 0)
        self.assertEqual(state['lastStoredMinuteContiguousCount'], 2)
        self.assertEqual(state['recentGapRanges'], [
            dict(firstEpochSeconds=120, lastEpochSeconds=120, minutes=1),
            dict(firstEpochSeconds=300, lastEpochSeconds=300, minutes=1)])
        rows = [(minute, 1, minute, minute) for minute in range(0, 1800, 120)]
        self.assertEqual(len(minute_coverage(rows, 0, 1800)['recentGapRanges']), 10)
