"""Read-only USD-M snapshots. Construction never contacts the exchange."""
from decimal import Decimal, InvalidOperation
from pathlib import Path
import re
import time


class ExchangeError(RuntimeError):
    """Fixed diagnostics only; exchange exceptions can contain signed URLs."""


def _require(condition, message='Malformed exchange snapshot'):
    if not condition:
        raise ExchangeError(message)


def _decimal(value):
    _require(type(value) is str)
    try:
        result = Decimal(value)
    except InvalidOperation:
        raise ExchangeError('Malformed exchange numeric value') from None
    _require(result.is_finite())
    return result


def _symbol(value):
    _require(type(value) is str and 1 < len(value) <= 256
             and all(character.isalnum() or character == '_' for character in value))
    return value


class Exchange:
    def __init__(self, root: Path, uid: int, password: str):
        self._client = None
        self._ready = False
        self._failed = False
        self._closed = False
        self._last_call = 0.0
        _require(type(uid) is int and uid > 0, 'Invalid expected exchange UID')
        self._uid = uid
        try:
            from live.core.cli.aaf import readAAF, decryptAAF
            from binance.client import Client
            key, secret = decryptAAF(readAAF(Path(root), 'MyAccount'), password)
            self._client = Client(api_key=key, api_secret=secret,
                                  requests_params={'timeout': (3.05, 7)}, ping=False)
        except Exception:
            self.close()
            raise ExchangeError('Unable to initialize MyAccount read-only exchange access') from None

    def __repr__(self):
        return '<Exchange read-only>'

    def _call(self, operation, **params):
        _require(not self._closed and not self._failed, 'Exchange access is stopped')
        delay = .25 - (time.monotonic() - self._last_call)
        if delay > 0:
            time.sleep(delay)
        start = time.monotonic()
        try:
            result = operation(**params)
        except Exception as exc:
            self._failed = True
            status = getattr(exc, 'status_code', None)
            if status in (418, 429):
                raise ExchangeError('Exchange rate limit or ban response; access stopped without retry') from None
            raise ExchangeError('Exchange read failed; access stopped without retry') from None
        finally:
            self._last_call = time.monotonic()
        if self._last_call - start > 12:
            self._failed = True
            raise ExchangeError('Exchange response exceeded freshness deadline')
        return result

    def _clock(self):
        start = time.time()
        response = self._call(self._client.futures_time)
        end = time.time()
        _require(isinstance(response, dict) and type(response.get('serverTime')) is int)
        _require(end - start <= 5 and abs(response['serverTime'] / 1000 - (start + end) / 2) <= 5,
                 'Exchange clock or response freshness is unverified')

    def preflight(self):
        self._ready = False
        try:
            self._clock()
            account = self._call(self._client.get_account, recvWindow=5000)
            _require(isinstance(account, dict) and str(account.get('uid')) == str(self._uid),
                     'MyAccount exchange UID does not match expected UID')
            mode = self._call(self._client.futures_get_position_mode, recvWindow=5000)
            _require(isinstance(mode, dict) and mode.get('dualSidePosition') is False,
                     'One-way futures position mode is required')
            assets = self._call(self._client.futures_get_multi_assets_mode)
            _require(isinstance(assets, dict) and assets.get('multiAssetsMargin') is False,
                     'Single-asset futures margin mode is required')
            self._ready = True
        except Exception:
            self._failed = True
            raise

    def read(self, orders=False):
        _require(type(orders) is bool and self._ready, 'Exchange preflight is required')
        started = time.monotonic()
        try:
            self._clock()
            account = self._call(self._client.futures_account, recvWindow=5000)
            _require(isinstance(account, dict) and account.get('multiAssetsMargin') is False)
            assets, positions = account.get('assets'), account.get('positions')
            _require(isinstance(assets, list) and isinstance(positions, list))
            usdt = [row for row in assets if isinstance(row, dict) and row.get('asset') == 'USDT']
            _require(len(usdt) == 1)
            equity = _decimal(usdt[0].get('marginBalance'))
            quantities, seen = {}, set()
            for row in positions:
                _require(isinstance(row, dict) and row.get('positionSide') == 'BOTH')
                symbol = _symbol(row.get('symbol'))
                _require(symbol not in seen)
                seen.add(symbol)
                quantity = _decimal(row.get('positionAmt'))
                if quantity:
                    quantities[symbol] = quantity
            result_orders = None
            if orders:
                ordinary = self._call(self._client.futures_get_open_orders, recvWindow=5000)
                # Installed python-binance has no USD-M algo convenience method.
                # Its existing signer/transport is used for this GET only.
                algo = self._call(self._client._request_futures_api, method='get',
                                  path='openAlgoOrders', signed=True, version=1,
                                  data={'recvWindow': 5000})
                if isinstance(algo, dict):
                    rows = algo.get('orders')
                    _require(isinstance(rows, list) and type(algo.get('total')) is int
                             and algo['total'] == len(rows), 'Incomplete algo order snapshot')
                    algo = rows
                _require(isinstance(ordinary, list) and isinstance(algo, list))
                result_orders = []
                for rows, field in ((ordinary, 'clientOrderId'), (algo, 'clientAlgoId')):
                    for row in rows:
                        _require(isinstance(row, dict))
                        symbol = _symbol(row.get('symbol'))
                        client_id = row.get(field)
                        _require(type(client_id) is str)
                        # Account.__nextClientOrderID: prefix + token_hex(8) + 12 hex digits.
                        owned = re.fullmatch(r'ATMTHETA[0-9a-f]{28}', client_id) is not None
                        result_orders.append({'symbol': symbol, 'owned': owned})
            _require(time.monotonic() - started <= 20, 'Exchange snapshot exceeded freshness deadline')
            return {'equity': equity, 'positions': quantities, 'orders': result_orders}
        except ExchangeError:
            self._failed = True
            raise
        except Exception:
            self._failed = True
            raise ExchangeError('Malformed exchange snapshot; access stopped') from None

    def close(self):
        self._closed = True
        self._ready = False
        client, self._client = self._client, None
        if client is not None:
            try:
                client.close_connection()
            except Exception:
                pass
