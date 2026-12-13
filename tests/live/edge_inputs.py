"""Synthetic inputs for the opt-in Live function timings. No file fixtures."""

from contextlib import contextmanager, redirect_stdout
import builtins
import io
import json
import os
from pathlib import Path
import re
from unittest.mock import patch
import uuid


T = 1796515200
S = 'BTCUSDT'


def kline(t=T, source=0, closed=True):
    return (t, t+59, 100.0, 103.0, 98.0, 101.0, 5, 2.0, 201.0,
            1.0, 100.0, closed, source)


class IPC:
    """Record only the local boundary, without running a peer or sending orders."""
    def __init__(self):
        self.calls = []
        self.requestID = 0

    def sendFAR(self, *args, **kwargs):
        self.calls.append(('sendFAR', args, kwargs))
        self.requestID += 1
        return self.requestID

    def sendFARR(self, *args, **kwargs):
        self.calls.append(('sendFARR', args, kwargs))

    def sendPRDEDIT(self, *args, **kwargs):
        self.calls.append(('sendPRDEDIT', args, kwargs))

    def sendPRDREMOVE(self, *args, **kwargs):
        self.calls.append(('sendPRDREMOVE', args, kwargs))

    def addFARHandler(self, *args, **kwargs):
        self.calls.append(('addFARHandler', args, kwargs))

    def requesterMatches(self, requester, name):
        return requester == name


@contextmanager
def config_io(mapping):
    """Only virtual config paths resolve in memory; leave the original JSON code intact."""
    root = Path(__file__).resolve().parent / ('virtual_'+uuid.uuid4().hex)
    configDir = root / 'sys' / 'configs' / 'live' / 'core'
    previous = builtins.open
    payloads = {key: json.dumps(value) for key, value in mapping.items()}

    class Output(io.StringIO):
        def __init__(self, name):
            super().__init__()
            self.name = name

        def close(self):
            if not self.closed:
                payloads[self.name] = self.getvalue()
                mapping[self.name] = json.loads(self.getvalue())
            super().close()

    def local_open(file, mode='r', *args, **kwargs):
        if isinstance(file, (str, os.PathLike)) and Path(file).parent == configDir:
            name = Path(file).name
            if mode == 'w':
                return Output(name)
            if mode == 'r' and name in payloads:
                return io.StringIO(payloads[name])
            raise FileNotFoundError(name)
        if any(flag in mode for flag in 'wax+'):
            raise PermissionError('Unexpected disk write in configuration benchmark')
        return previous(file, mode, *args, **kwargs)

    with patch('builtins.open', local_open):
        yield str(root)


def exchange():
    from live.core.exchange.binance_api import BinanceAPIManager
    config = {'print_Update': False, 'print_Error': False, 'print_Warning': False}
    with config_io({'binanceAPIConfig.config': config}) as path, redirect_stdout(io.StringIO()):
        api = BinanceAPIManager(path, IPC())
    api._BinanceAPIManager__binance_MarketExchangeInfo_Symbols[S] = {
        'pricePrecision': 2, 'quantityPrecision': 3, 'quotePrecision': 8}
    api._BinanceAPIManager__initializeStreamingDataForSymbol(S)
    api.ipcA.calls.clear()
    return api


def close_exchange(api):
    api._BinanceAPIManager__binance_visionExecutor.shutdown(wait=True)
    api._BinanceAPIManager__binance_visionSession.close()
    api.ipcA.calls.clear()


@contextmanager
def lab(initialize=True):
    """Require the pre-approved lab identity before any schema creation."""
    import psycopg2
    from psycopg2 import sql
    from test_live_history_writer import guard, initialize_schema

    port = int(os.environ['ATM_WRITER_PORT'])
    probe = os.environ['ATM_WRITER_ID']
    if not 20000 <= port <= 65000 or not re.fullmatch('[0-9a-f]{32}', probe):
        raise ValueError('Invalid lab port or identity')
    schema = 'edge_'+uuid.uuid4().hex
    options = f'-c statement_timeout=15000 -c lock_timeout=3000 -c search_path={schema},public'
    settings = dict(host='127.0.0.1', dbname='atm_pressure_lab', user='atm_probe', port=port,
                    password=os.environ['ATM_WRITER_PASSWORD'], options=options, connect_timeout=5)
    conn = psycopg2.connect(**settings)
    try:
        guard(conn, probe)
        with conn.cursor() as cur:
            cur.execute("SELECT tablename FROM pg_tables WHERE schemaname='public' AND "
                        "tablename IN ('descriptors','klines','depths','aggtrades','metrics')")
            if cur.fetchall():
                raise ValueError('Lab has conflicting public market tables')
            if not initialize:
                cur.execute('CREATE EXTENSION IF NOT EXISTS timescaledb SCHEMA public')
                cur.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(schema)))
                conn.commit()
        if initialize:
            initialize_schema(conn, schema)
        with conn.cursor() as cur:
            cur.execute('SELECT current_schema()')
            if cur.fetchone() != (schema,):
                raise ValueError('Unexpected lab search path')
    finally:
        conn.close()
    # The original Worker builds its own connection pool from dmConfig.
    previous = os.environ.get('PGOPTIONS')
    os.environ['PGOPTIONS'] = options
    try:
        yield settings, schema
    finally:
        if previous is None:
            os.environ.pop('PGOPTIONS', None)
        else:
            os.environ['PGOPTIONS'] = previous
