"""Local USDT wallet reflection observation; exported values contain no money."""
from collections import deque
from decimal import Decimal, InvalidOperation


def _amount(value):
    try:
        result = Decimal(str(value))
        return result if result.is_finite() else None
    except (InvalidOperation, ValueError, TypeError):
        return None


class WalletReflection:
    def __init__(self):
        self.baseline = None
        self.pending = None
        self.lastStamp = None
        self.lastEventValue = None
        self.seen = deque(maxlen=128)
        self.status = 'unverified_no_event'
        self.counts = dict.fromkeys(('matched', 'mismatched', 'recovered', 'superseded',
            'duplicates', 'gaps', 'outOfOrder', 'unchanged', 'restPrecededEvent',
            'unverifiedSnapshots', 'malformed'), 0)
        self.lastDelay = None

    def gap(self):
        self.counts['gaps'] += 1
        self.pending = self.baseline = self.lastStamp = None
        self.lastEventValue = None
        self.seen.clear()
        self.status = 'unverified_gap'
        self.lastDelay = None

    def event(self, event, received, connected):
        if not connected or event.get('e') != 'ACCOUNT_UPDATE':
            return
        account = event.get('a')
        if not isinstance(account, dict) or not isinstance(account.get('B'), list):
            return
        rows = [row for row in account['B'] if isinstance(row, dict) and row.get('a') == 'USDT']
        if not rows:
            return
        value = _amount(rows[0].get('wb'))
        stamp = event.get('T', event.get('E'))
        if len(rows) != 1 or value is None or type(stamp) not in (int, float):
            self.counts['malformed'] += 1
            self.status = 'unverified_malformed'
            return
        signature = (stamp, value)
        if signature in self.seen:
            self.counts['duplicates'] += 1
            return
        self.seen.append(signature)
        if self.lastStamp is not None and stamp <= self.lastStamp:
            self.counts['outOfOrder'] += 1
            return
        self.lastStamp = stamp
        previousValue = self.lastEventValue
        self.lastEventValue = value
        if previousValue == value:
            self.counts['unchanged'] += 1
            if self.pending is None:
                self.status = 'unchanged_no_change_proven'
            return
        if self.pending is not None:
            self.counts['superseded'] += 1
        self.pending = None
        self.lastDelay = None
        if self.baseline is not None and value == self.baseline[0]:
            self.counts['restPrecededEvent'] += 1
            self.status = 'unverified_unchanged_or_rest_preceded_event'
            return
        self.pending = dict(value=value, received=received, mismatch=False)
        self.status = 'awaiting_following_rest'

    def rest(self, assets, started, received):
        rows = [row for row in assets if isinstance(row, dict) and row.get('asset') == 'USDT']
        value = _amount(rows[0].get('walletBalance')) if len(rows) == 1 else None
        if value is None:
            self.counts['unverifiedSnapshots'] += 1
            return
        pending = self.pending
        self.baseline = (value, started, received)
        if pending is None:
            self.counts['unverifiedSnapshots'] += 1
            return
        if started <= pending['received'] or received < started:
            self.counts['unverifiedSnapshots'] += 1
            return
        if value != pending['value']:
            self.counts['mismatched'] += 1
            pending['mismatch'] = True
            self.status = 'following_rest_mismatch'
            return
        self.counts['matched'] += 1
        if pending['mismatch']:
            self.counts['recovered'] += 1
        self.lastDelay = received-pending['received']
        self.pending = None
        self.status = 'matched_after_mismatch' if pending['mismatch'] else 'matched_following_rest'

    def checkpoint(self):
        return dict(status=self.status, counts=self.counts.copy(),
                    eventReceiptToMatchingREST_ms=self.lastDelay,
                    pending=self.pending is not None)
