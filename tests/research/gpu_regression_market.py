"""Frozen public market replay for the opt-in ten-symbol GPU regression.

Export only through tests/run_tests.py gpu_regression_market with
ATM_GPU_REGRESSION_MARKET_EXPORT=confirm and ATM_PORTFOLIO_TEST=confirm.
The existing local read-only DB connection uses ATM_COLLECTION_PORT and the
installed dmConfig.config. No credentials, account records or settings enter
the archive. An existing archive is never replaced or deleted.
"""
from collections import OrderedDict, deque
from contextlib import closing
import hashlib
import json
import math
import os
from pathlib import Path
import re
import threading
import unittest
import zipfile


START = 1719792000
BARS = 43201
TARGETS = ('kline', 'depth', 'metric', 'aggTrade')
WIDTHS = {'kline': 13, 'depth': 16, 'metric': 7, 'aggTrade': 10}
DEFAULT_ARCHIVE = Path(__file__).resolve().parent / 'result_gpu_regression' / 'market.zip'


def archive_path():
    return Path(os.environ.get('ATM_GPU_REGRESSION_MARKET', str(DEFAULT_ARCHIVE))).resolve()


def _json(value):
    return json.dumps(value, separators=(',', ':'), allow_nan=False).encode('utf-8')


def _parts(first, last):
    for day in range((first-START)//86400, (last-START)//86400+1):
        yield day, max(first, START+day*86400), min(last, START+(day+1)*86400-60)


def _precision(value):
    if not isinstance(value, dict) or set(value) != {'price', 'quantity', 'quote'}:
        raise ValueError('Archive precisions must contain only price/quantity/quote')
    if any(type(bits) is not int or bits < 0 for bits in value.values()):
        raise ValueError('Invalid symbol precision')
    return value


def _check_rows(rows, target, first, last):
    if not isinstance(rows, list) or len(rows) != (last-first)//60+1:
        raise ValueError('Incomplete archived minute window: '+target)
    for timestamp, row in zip(range(first, last+1, 60), rows):
        if (not isinstance(row, (tuple, list)) or len(row) != WIDTHS[target]
                or row[0] != timestamp or row[1] != timestamp+59):
            raise ValueError('Invalid archived market row: '+target+' '+str(timestamp))
        if any(value is not None and (not isinstance(value, (bool, int, float))
                or isinstance(value, float) and not math.isfinite(value)) for value in row):
            raise ValueError('Only finite public numeric market fields or null are allowed')


class Market:
    """Read-only archive with inclusive second-based row and Research IPC APIs."""
    def __init__(self, path):
        self.path = Path(path)
        self.archive = zipfile.ZipFile(self.path, 'r')
        self._lock = threading.RLock()
        self._sequence = 0
        self._cache = OrderedDict()
        self._responses = deque()
        try:
            self.manifest = json.loads(self.archive.read('manifest.json'))
            manifest = self.manifest
            self.start, self.bars = manifest['start'], manifest['bars']
            self.history_start = manifest.get('history_start', self.start)
            self.last = self.start+(self.bars-1)*60
            self.markets = manifest['markets']
            if (self.start != START or self.bars != BARS or len(self.markets) != 10
                    or self.history_start not in (START-7*86400, START)):
                raise ValueError('Expected ten symbols, 2024-07-01 UTC, 30 days plus one minute')
            for symbol, precision in self.markets.items():
                if not isinstance(symbol, str) or not re.fullmatch(r'\w+USDT', symbol):
                    raise ValueError('Invalid public symbol')
                _precision(precision)
            expected = {f'{symbol}/{target}/{day}.json' for symbol in self.markets
                for target in TARGETS for day, _, _ in _parts(self.history_start, self.last)}
            names = self.archive.namelist()
            if len(names) != len(set(names)) or set(names) != expected | {'manifest.json'}:
                raise ValueError('Archive has missing, duplicate or unexpected members')
            if set(manifest.get('files', {})) != expected:
                raise ValueError('Archive member checksums are missing or inconsistent')
            with self.path.open('rb') as source:
                self.archive_id = hashlib.file_digest(source, 'sha256').hexdigest()
        except Exception:
            self.archive.close()
            raise

    def close(self):
        with self._lock:
            self._cache.clear()
            self._responses.clear()
            self.archive.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def coverage(self, start, bars):
        self._range(start, start+(bars-1)*60)
        return self.markets

    def _range(self, first, last):
        if type(first) is not int or type(last) is not int or first > last:
            raise ValueError('Market ranges require ordered integer seconds')
        lower, upper = (first+59)//60*60, last//60*60
        if not self.history_start <= lower <= upper <= self.last:
            raise ValueError('Requested minutes fall outside the fixed public archive')
        return lower, upper

    def _day(self, symbol, target, day):
        name = f'{symbol}/{target}/{day}.json'
        with self._lock:
            if name in self._cache:
                self._cache.move_to_end(name)
                return self._cache[name]
            payload = self.archive.read(name)
            metadata = self.manifest['files'][name]
            if hashlib.sha256(payload).hexdigest() != metadata['sha256']:
                raise ValueError('Archived market checksum mismatch: '+name)
            first = max(self.history_start, START+day*86400)
            last = min(self.last, START+(day+1)*86400-60)
            rows = json.loads(payload)
            _check_rows(rows, target, first, last)
            if metadata['rows'] != len(rows):
                raise ValueError('Archived market count mismatch: '+name)
            rows = tuple(tuple(row) for row in rows)
            self._cache[name] = rows
            # Bound archive parsing memory independently of 1-day/7-day callers.
            while len(self._cache) > 8:
                self._cache.popitem(last=False)
            return rows

    def rows(self, symbol, target, first, last):
        if symbol not in self.markets or target not in TARGETS:
            raise ValueError('Unknown archived public symbol or target')
        first, last = self._range(first, last)
        result = {}
        for day, lower, upper in _parts(first, last):
            result.update((row[0], row) for row in self._day(symbol, target, day)
                if lower <= row[0] <= upper)
        return result

    def sendFAR(self, *, targetProcess, functionID, functionParams, farrHandler,
                farrHandlerThread=None):
        if targetProcess != 'DATAMANAGER' or functionID not in ('fetchMarketData','fetchMarketDataArrays'):
            raise ValueError('Frozen archive supports only public market fetches')
        symbol, target = functionParams['symbol'], functionParams['target']
        first, last = functionParams['fetchRange']
        rows = self.rows(symbol, target, first, last)
        result = dict(result='SDF',data=list(rows.values()),fetchRange=[first,last])
        if functionID == 'fetchMarketDataArrays':
            from research.core.simulation.gpu.market_input import array_payload
            result['data'] = array_payload(rows.values(), target)
            if functionParams.get('shared') is not None:
                from research.core.market_data.shared_transport import write_shared
                try:
                    result['data'] = write_shared(result['data'], functionParams['shared'])
                except Exception as error:
                    # The consumer releases its own slot even for queue fallback.
                    result['sharedFallback'] = type(error).__name__
        with self._lock:
            self._sequence += 1
            request = self._sequence
            if farrHandler is not None and farrHandlerThread != 0:
                self._responses.append((request,farrHandler,result))
        if farrHandler is not None and farrHandlerThread == 0:
            farrHandler('DATAMANAGER',request,result)
        return request

    def processFARRs(self):
        while True:
            with self._lock:
                if not self._responses:
                    return
                request,handler,result = self._responses.popleft()
            handler('DATAMANAGER',request,result)

    def cancelFAR(self, requestID):
        with self._lock:
            self._responses = deque(item for item in self._responses if item[0] != requestID)

    def verify(self):
        for symbol in self.markets:
            for target in TARGETS:
                for day, _, _ in _parts(self.history_start, self.last):
                    self._day(symbol, target, day)
        return dict(symbols=list(self.markets), start=self.start, bars=self.bars,
            history_start=self.history_start, members=len(self.manifest['files']),sha256=self.archive_id)


def export_public_market(path=DEFAULT_ARCHIVE):
    """Read only descriptors and four explicitly selected public market tables."""
    if (os.environ.get('ATM_GPU_REGRESSION_MARKET_EXPORT') != 'confirm'
            or os.environ.get('ATM_PORTFOLIO_TEST') != 'confirm'):
        raise ValueError('Public DB export requires both explicit confirmation flags')
    from test_live_multisymbol_recheck import connect
    from common.market_data import reader
    from common.trade_core import margin

    path = Path(path).resolve()
    allowed = DEFAULT_ARCHIVE.parent.resolve()
    if path.parent != allowed or path.suffix != '.zip':
        raise ValueError('Export destination must be a zip in tests/research/result_gpu_regression')
    if path.exists():
        raise FileExistsError('Preserved archive already exists; refusing to overwrite: '+str(path))
    last = START+(BARS-1)*60
    with closing(connect()) as connection, connection.cursor() as cursor:
        cursor.execute('SHOW transaction_read_only')
        if cursor.fetchone()[0] != 'on':
            raise RuntimeError('Read-only PostgreSQL session is required')
        cursor.execute("""SELECT symbol, contracttype, precisions, klines_availableranges,
            depths_availableranges, aggtrades_availableranges, metrics_availableranges
            FROM descriptors WHERE symbol LIKE '%USDT' ORDER BY symbol""")
        descriptors = cursor.fetchall()
        def covers(ranges, first):
            return all(any(left <= first and right >= last for left, right in spans or ())
                for spans in ranges)
        eligible, historical = {}, {}
        for symbol, contract, precision, *ranges in descriptors:
            if contract != 'PERPETUAL' or symbol not in margin._LEVERAGEMARGINTABLE:
                continue
            if covers(ranges, START):
                public = _precision({key: precision[key] for key in ('price','quantity','quote')})
                eligible[symbol] = public
                if covers(ranges, START-7*86400):
                    historical[symbol] = public
        if len(eligible) < 10:
            raise ValueError('Fewer than ten supported public markets cover the complete 30-day+1-minute range')
        use_history = len(historical) >= 10
        markets = dict(list((historical if use_history else eligible).items())[:10])
        first = START-7*86400 if use_history else START
        manifest = dict(format='atm-gpu-regression-public-v1', start=START, bars=BARS,
            history_start=first, history_bars=(START-first)//60, markets=markets,
            targets=list(TARGETS), files={},
            history_note=('Seven pre-start days present for all ten symbols' if use_history else
                'Fewer than ten eligible symbols also have complete seven-day pre-start coverage'),
            availability_note='Historical source rows and closed/type flags are preserved; public receipt times are unavailable')
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, 'x', zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for index, symbol in enumerate(markets, 1):
                for target in TARGETS:
                    for day, lower, upper in _parts(first, last):
                        cursor.execute(reader.PGQUERY_READFROMDB[target], (symbol, lower, upper))
                        original = cursor.fetchall()
                        rows = reader.formatMarketRows(original, target, (lower, upper))
                        _check_rows(rows, target, lower, upper)
                        payload = _json(rows)
                        name = f'{symbol}/{target}/{day}.json'
                        archive.writestr(name, payload)
                        manifest['files'][name] = dict(sha256=hashlib.sha256(payload).hexdigest(),
                            rows=len(rows), database_rows=len(original),
                            dummy_rows=sum(row[-1] == 2 for row in rows))
                print('REGRESSION_PUBLIC_EXPORT',index,len(markets),symbol,flush=True)
            archive.writestr('manifest.json', _json(manifest))
    with Market(path) as market:
        report = market.verify()
    with path.open('rb') as source:
        report.update(bytes=path.stat().st_size, sha256=hashlib.file_digest(source,'sha256').hexdigest())
    print('REGRESSION_PUBLIC_ARCHIVE',json.dumps(report,sort_keys=True),flush=True)
    return path


class PublicRegressionMarketTests(unittest.TestCase):
    def test_export_or_verify_preserved_public_market(self):
        path = archive_path()
        if os.environ.get('ATM_GPU_REGRESSION_MARKET_EXPORT') == 'confirm':
            export_public_market(path)
        else:
            with Market(path) as market:
                print('REGRESSION_PUBLIC_VERIFIED',json.dumps(market.verify(),sort_keys=True),flush=True)
