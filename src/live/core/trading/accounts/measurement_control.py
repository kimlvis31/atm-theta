"""Account-local measurement guard. No network or order execution lives here."""
import math
import secrets
from decimal import Decimal


SYMBOLS = ('XRPUSDT', 'RKLBUSDT')


class MeasurementControl:
    def __init__(self):
        self.session = secrets.token_hex(8)
        self.armed = False
        self.halted = False
        self.received = None
        self.balance = None
        self.history = []
        self.level = 0
        self.next_review = None
        self.origin = None
        self.revisions = dict.fromkeys(SYMBOLS, 0)
        self.quantities = {}
        self.started = {}
        self.owned = set()
        self.slot = 0
        self.last_entry = None
        self.uncertain = False
        self.events = []
        self.paper = {'requests': 0, 'acknowledged': 0, 'post_only_rejected': 0,
                      'fill_events': 0, 'filled_quantity': 0.0, 'fees': 0.0,
                      'realized_profit': 0.0, 'round_trips': 0,
                      'clear_requests': 0, 'open_positions': 0, 'pending_orders': 0,
                      'response_latency_count': 0, 'response_latency_total_ms': 0.0,
                      'response_latency_max_ms': 0.0}
        self.request_times = {}
        self.open_rounds = set()
        self.clear_attempts = {}
        self.paper_retries = {}

    def request(self, now, symbol, action):
        self.paper['requests'] += 1
        if action == 'CLEAR':
            self.paper['clear_requests'] += 1
            self.clear_attempts[symbol] = self.clear_attempts.get(symbol, 0)+1
            self.paper_retries.pop(symbol, None)
        self.request_times[symbol] = now

    def response(self, now, symbol, accepted, post_only_rejected=False):
        self.paper['acknowledged'] += int(accepted)
        self.paper['post_only_rejected'] += int(post_only_rejected)
        started = self.request_times.pop(symbol, None)
        if started is not None and now >= started:
            elapsed = (now-started)*1000
            self.paper['response_latency_count'] += 1
            self.paper['response_latency_total_ms'] += elapsed
            self.paper['response_latency_max_ms'] = max(self.paper['response_latency_max_ms'], elapsed)

    def fill(self, symbol, action, quantity, fee, remaining, profit):
        self.paper['fill_events'] += 1
        self.paper['filled_quantity'] += abs(quantity)
        self.paper['fees'] += fee
        self.paper['realized_profit'] += profit
        if action == 'ENTRY':
            self.open_rounds.add(symbol)
        elif action == 'CLEAR' and remaining == 0 and symbol in self.open_rounds:
            self.open_rounds.remove(symbol)
            self.paper['round_trips'] += 1
            self.clear_attempts.pop(symbol, None)

    def retry_clear(self, now, symbol, remaining, limit):
        if self.clear_attempts.get(symbol, 0) >= limit:
            self.lock('virtual_clear_attempt_limit')
            return False
        self.paper_retries[symbol] = {'after': now, 'remaining': remaining}
        return True

    def lock(self, reason):
        self.uncertain = True
        self.armed = False
        self.events.append({'event': reason})
        self.events = self.events[-16:]

    def observe(self, now, balance, positions, completed=None):
        valid = (type(completed) in (int, float) and math.isfinite(completed)
                 and 0 <= now-completed <= 10 and type(balance) in (int, float)
                 and math.isfinite(balance))
        if not valid:
            self.received = None
            return
        if self.received is not None and completed <= self.received:
            return
        self.received = completed
        self.balance = balance
        if balance < 40:
            if not self.halted:
                self.events.append({'event': 'balance_floor_halt'})
            self.halted = True
            self.armed = False
        self.history.append((completed, balance))
        if self.next_review is None:
            self.next_review = completed+3600
        cutoff = completed-3600
        prior = [sample for sample in self.history if sample[0] <= cutoff]
        if prior and cutoff-prior[-1][0] <= 10:
            decline = Decimal(str(prior[-1][1]))-Decimal(str(balance))
            if self.level == 0 and decline > Decimal('0.10'):
                self.level = 1
                self.events.append({'event': 'interval_increased', 'level': self.level})
                self.next_review = completed+3600
            elif self.level and completed >= self.next_review:
                if decline > Decimal('0.10'):
                    self.level += 1
                else:
                    self.level = max(0, self.level-1)
                self.events.append({'event': 'hourly_interval_review', 'level': self.level})
                self.next_review = completed+3600
        self.events = self.events[-16:]
        self.history = [sample for sample in self.history if sample[0] >= completed-3610]
        for symbol in SYMBOLS:
            position = positions.get(symbol, {})
            quantity = position.get('quantity')
            if quantity != self.quantities.get(symbol):
                self.revisions[symbol] += 1
                self.quantities[symbol] = quantity
            ocr = position.get('_orderCreationRequest')
            if ocr and ocr.get('strategyID') == 'two_symbol_measurement':
                self.owned.add(symbol)
            if symbol in self.owned and (quantity or ocr):
                self.started.setdefault(symbol, completed)
            else:
                self.started.pop(symbol, None)
                self.owned.discard(symbol)
        self.paper['open_positions'] = sum(bool(positions.get(s, {}).get('quantity')) for s in SYMBOLS)
        self.paper['pending_orders'] = sum(positions.get(s, {}).get('_orderCreationRequest') is not None for s in SYMBOLS)

    def entry(self, now, symbol):
        self.last_entry = now
        self.started[symbol] = now
        self.owned.add(symbol)
        self.slot += 1

    def release_entry_reservation(self, state, control):
        # Evaluation reserves a key before an OCR exists. Only a fresh,
        # account-wide idle observation proves that reservation never reached
        # an outstanding handler/request. Actual OCR creation advances slot.
        if (control['new_entry_allowed'] and
                state.get('entryKey') == (self.session, self.slot)):
            state.pop('entryKey')

    def resume(self, now, positions):
        if (self.received is None or not 0 <= now-self.received <= 10 or
                self.balance is None or self.balance < 40 or
                any(positions.get(s, {}).get('quantity') != 0 or
                    positions.get(s, {}).get('_orderCreationRequest') is not None for s in SYMBOLS)):
            return False
        self.armed = True
        self.halted = False
        self.uncertain = False
        self.events.append({'event': 'manual_resume'})
        self.paper_retries.clear()
        self.clear_attempts.clear()
        self.request_times.clear()
        self.open_rounds.clear()
        self.origin = now
        return True

    def snapshot(self, now, timestamp, symbol, positions, configured):
        fresh = self.received is not None and 0 <= now-self.received <= 10
        position = positions.get(symbol, {})
        ocr = position.get('_orderCreationRequest')
        interval = 360*(2**min(self.level, 20))
        slot = self.slot
        selected = SYMBOLS[slot % 2]
        known = fresh and configured and self.origin is not None and not self.uncertain
        for retry_symbol, retry in self.paper_retries.items():
            if (self.received is None or self.received <= retry['after'] or
                    positions.get(retry_symbol, {}).get('quantity') != retry['remaining']):
                known = False
        unknown = any(positions.get(s, {}).get('quantity') and s not in self.owned for s in SYMBOLS)
        known = known and not unknown
        cancel_confirmed = known and ocr is None
        idle = all(not positions.get(s, {}).get('quantity') and
                   positions.get(s, {}).get('_orderCreationRequest') is None and
                   not positions.get(s, {}).get('_tradeHandlers') for s in SYMBOLS)
        return {'enabled': configured, 'state_known': known,
                'risk_halted': self.halted, 'cleanup_pending': self.halted,
                'entry_cancel_confirmed': cancel_confirmed,
                'fills_reconciled': cancel_confirmed,
                'new_entry_allowed': known and self.armed and not self.halted and idle,
                'round_trip_index': slot, 'entry_due': selected == symbol and
                    (self.last_entry is None or now-self.last_entry >= interval),
                'clear_due': symbol in self.started and now-self.started[symbol] >= 180,
                'position_revision': self.revisions.get(symbol, 0),
                'session_id': self.session, 'timestamp': timestamp}

    def status(self):
        return {'armed': self.armed, 'risk_halted': self.halted,
                'interval_multiplier': 2**min(self.level, 20),
                'snapshot_known': self.received is not None,
                'restart_requires_manual_resume': self.origin is None,
                'uncertain': self.uncertain, 'events': [event.copy() for event in self.events[-16:]],
                'virtual_observations': self.paper.copy()}
