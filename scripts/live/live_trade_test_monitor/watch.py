"""Risk and scheduling supervision; construction performs no live operations."""

from decimal import Decimal
import math
import time


SYMBOLS = frozenset(("XRPUSDT", "RKLBUSDT"))
EVENTS = frozenset((
    "MONITOR_STARTED", "MONITOR_HEARTBEAT", "ENTRY_HOLD", "SET_CHANGED",
    "COOLDOWN_CHANGED", "STOP_DEADLINE", "STOP_EQUITY_FLOOR",
    "STOP_VERIFIED_FLAT", "EMERGENCY_MASTER_OFF_CONFIRMED",
    "UNRESOLVED_RISK_MASTER_OFF_UNCONFIRMED",
    "UNRESOLVED_RISK_POSITIONS_AND_ORDERS_REQUIRE_REVIEW",
))


class WatchError(RuntimeError):
    """Fixed diagnostics only; never attach an underlying exception message."""


class _StopRequested(Exception):
    def __init__(self, reason):
        self.reason = reason
        super().__init__("Verified stopping threshold reached")


def _require(condition, message):
    if not condition:
        raise WatchError(message)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


class Watch:
    """Adopt a manually enabled TS01 account and supervise it once.

    control.start() verifies initial state without enabling any trade controls;
    configure(index, minutes) requires flat/no orders and monitor-owned hold;
    hold() permits exits while preventing entries; check() returns bool master,
    bool managed and a fresh observedUtc; off(emergency=True) sends OFF once;
    finish() confirms OFF/cancellation and clears only verified managed positions
    at the existing deadline/equity stopping thresholds.
    exchange.read(orders=False) returns Decimal equity, nonzero signed Decimal
    positions, and orders=None; orders=True returns symbol/owned order rows.
    """

    def __init__(self, control, exchange, clock=time.time, sleep=time.sleep, output=print):
        self.control = control
        self.exchange = exchange
        self.clock = clock
        self.sleep = sleep
        self.output = output
        self._used = False
        self._armed = False
        self._emergency_sent = False
        self._last_wall = None
        self._next_equity = 0.0
        self._next_check = 0.0
        self._next_orders = 0.0
        self._next_heartbeat = 0.0
        self._equity = None
        self._positions = None
        self._hour_equity = None
        self._hour_at = None
        self._minutes = 0
        self._index = 0
        self._holding = False
        self._started = None
        self._deadline = None
        self._set_deadline = None
        self._finishing = False
        self._previous_hook = None

    def _guard(self):
        """Called by Control waits/mutations; never reenter control operations."""
        if self._finishing:
            return
        if self._previous_hook is not None:
            self._previous_hook()
        if not self._armed:
            return
        now = self._now()
        reason = self._stop_reason(now)
        if reason:
            raise _StopRequested(reason)
        if now >= self._next_equity:
            self._read()
            reason = self._stop_reason(self._now())
            if reason:
                raise _StopRequested(reason)

    def _now(self):
        value = self.clock()
        _require(_number(value) and value >= 0, "Supervision clock is invalid")
        _require(self._last_wall is None or value >= self._last_wall,
                 "Supervision clock moved backwards")
        self._last_wall = value
        return value

    def _emit(self, event):
        _require(event in EVENTS, "Supervision event is invalid")
        self.output(event)

    def _alert(self, event):
        # An output failure or second Ctrl+C must not prevent an OFF attempt.
        try:
            self.output(event)
        except BaseException:
            pass

    def _status(self, *, master):
        row = self.control.check()
        now = self._now()
        _require(type(row) is dict and type(row.get("master")) is bool
                 and type(row.get("managed")) is bool
                 and _number(row.get("observedUtc"))
                 and now - 90 <= row["observedUtc"] <= now,
                 "Control status is invalid or stale")
        _require(row["master"] is master, "Account master state is unexpected")
        if master:
            _require(row["managed"] is True, "Managed trading settings are unverified")
        self._next_check = now + 60
        return row

    def _read(self, *, orders=False, observation=None):
        started = self._now()
        row = self.exchange.read(orders=orders) if observation is None else observation
        now = self._now()
        _require(now - started <= 30, "Exchange observation exceeded its freshness deadline")
        _require(type(row) is dict and type(row.get("equity")) is Decimal
                 and row["equity"].is_finite() and type(row.get("positions")) is dict,
                 "Exchange observation is invalid")
        positions = row["positions"]
        for symbol, quantity in positions.items():
            _require(type(symbol) is str and type(quantity) is Decimal
                     and quantity.is_finite() and quantity != 0,
                     "Exchange position observation is invalid")
            _require(symbol in SYMBOLS, "External position detected; clearing is prohibited")
        if orders:
            _require(type(row.get("orders")) is list, "Complete open-order observation is required")
            for order in row["orders"]:
                _require(type(order) is dict and type(order.get("symbol")) is str
                         and type(order.get("owned")) is bool,
                         "Open-order observation is invalid")
                _require(order["symbol"] in SYMBOLS and order["owned"] is True,
                         "External order detected; clearing is prohibited")
            self._next_orders = now + 60
        else:
            _require(row.get("orders") is None, "Exchange observation mode is invalid")
        self._equity, self._positions = row["equity"], dict(positions)
        self._next_equity = started + 10
        return row

    def _stop_reason(self, now):
        if now >= self._deadline:
            return "deadline"
        if self._equity is not None and self._equity < Decimal("40"):
            return "equity_floor"
        return None

    def _hour(self, now):
        if now < self._hour_at:
            return
        _require(now - self._hour_at < 3600,
                 "An hourly equity observation was missed")
        # Absolute USDT decline: exactly 0.10 is permitted.
        if self._hour_equity - self._equity > Decimal("0.10"):
            minutes = 1 if self._minutes == 0 else self._minutes * 2
        else:
            minutes = self._minutes * 9 // 10
        if minutes != self._minutes:
            self._minutes = minutes
            self._emit("COOLDOWN_CHANGED")
        self._hour_equity = self._equity
        self._hour_at += 3600

    def _finish(self, reason):
        self._finishing = True
        self._emit("STOP_DEADLINE" if reason == "deadline" else "STOP_EQUITY_FLOOR")
        # Inspect ownership before asking the control layer to clear anything.
        # The control layer repeats ownership checks immediately before clearing.
        self._read(orders=True)
        self.control.finish()
        self._status(master=False)
        final = self._read(orders=True)
        _require(not final["positions"] and not final["orders"],
                 "Flat positions and cancelled orders are not verified")
        self._armed = False
        self._emit("STOP_VERIFIED_FLAT")
        return {"state": "stopped", "reason": reason, "verifiedFlat": True,
                "set": "TS" + str(self._index + 1).zfill(2)}

    def _emergency(self):
        if not self._armed or self._emergency_sent:
            return
        self._emergency_sent = True
        confirmed = False
        try:
            self.control.off(emergency=True)
            self._status(master=False)
            confirmed = True
        except BaseException:
            pass
        self._alert("EMERGENCY_MASTER_OFF_CONFIRMED" if confirmed
                    else "UNRESOLVED_RISK_MASTER_OFF_UNCONFIRMED")
        # Master OFF alone does not establish cancellation or flat positions.
        self._alert("UNRESOLVED_RISK_POSITIONS_AND_ORDERS_REQUIRE_REVIEW")

    def run(self):
        """Block until verified stop; any failure attempts one emergency OFF.

        No automatic restart, retry, resumption or external-position clearing is
        performed. All emitted values are fixed events from EVENTS.
        """
        _require(not self._used, "This supervisor cannot be restarted")
        self._used = True
        try:
            self._previous_hook = getattr(self.control, "wait_hook", None)
            _require(self._previous_hook is None or callable(self._previous_hook),
                     "Control wait guard is invalid")
            self.control.wait_hook = self._guard
            self._started = self._now()
            self._deadline = self._started + 12 * 24 * 3600
            initial = self.control.start()
            self._armed = True
            initial = self._read(orders=True, observation=initial)
            self._status(master=True)
            reason = self._stop_reason(self._now())
            if reason:
                return self._finish(reason)
            _require(not initial["positions"] and not initial["orders"],
                     "Initial positions and orders must be empty")
            self._hour_equity = self._equity
            self._hour_at = self._now() + 3600
            self._emit("MONITOR_STARTED")
            now = self._now()
            self._set_deadline = now + 48 * 3600
            self._next_heartbeat = now + 300
            applied = (0, 0)
            while True:
                now = self._now()
                reason = self._stop_reason(now)
                if reason:
                    return self._finish(reason)
                if now >= self._next_equity:
                    self._read()
                    now = self._now()
                    reason = self._stop_reason(now)
                    if reason:
                        return self._finish(reason)
                    self._hour(now)
                if now >= self._next_check:
                    self._status(master=True)
                    now = self._now()
                target_index = self._index + int(now >= self._set_deadline and self._index < 5)
                target = (target_index, self._minutes)
                if self._holding or target != applied:
                    if not self._holding:
                        self.control.hold()
                        self._holding = True
                        self._emit("ENTRY_HOLD")
                    now = self._now()
                    reason = self._stop_reason(now)
                    if reason:
                        return self._finish(reason)
                    if not self._positions and now >= self._next_orders:
                        current = self._read(orders=True)
                        reason = self._stop_reason(self._now())
                        if reason:
                            return self._finish(reason)
                        if not current["positions"] and not current["orders"]:
                            self.control.configure(*target)
                            self._status(master=True)
                            changed_set = target_index != self._index
                            self._index = target_index
                            if changed_set:
                                self._set_deadline = self._now() + 48 * 3600
                                self._emit("SET_CHANGED")
                            applied = target
                            self._holding = False
                now = self._now()
                if now >= self._next_heartbeat:
                    self._emit("MONITOR_HEARTBEAT")
                    self._next_heartbeat = now + 300
                # Keep the equity cadence without polling open orders while held.
                # Sleeps are positive and bounded, so Ctrl+C remains responsive.
                delay = min(10.0, self._deadline - now, self._next_equity - now)
                if delay > 0:
                    self.sleep(delay)
        except _StopRequested as requested:
            try:
                return self._finish(requested.reason)
            except BaseException:
                self._emergency()
                raise WatchError("Supervision stopped; review the fixed risk events before any manual action") from None
        except BaseException:
            self._emergency()
            raise WatchError("Supervision stopped; review the fixed risk events before any manual action") from None
        finally:
            try:
                self.control.wait_hook = self._previous_hook
            except BaseException:
                pass
