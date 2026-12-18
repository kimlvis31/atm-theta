"""Offline shared-wallet inputs, with no exchange or account connection."""
from contextlib import closing
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import importlib
import os

import numpy as np

from test_live_multisymbol_recheck import connect
from common.market_data import aggregators, reader
from common.trade_core import fees, margin
from research.core.simulation.gpu.engine import SymbolConfig

SYMBOLS = ('BTCUSDT','ETHUSDT','XRPUSDT')


@lru_cache(maxsize=6)
def _history(symbol, start, bars):
    if os.getenv('ATM_PORTFOLIO_TEST') != 'confirm' or symbol not in SYMBOLS or not 2 <= bars <= 44640:
        raise ValueError('Requires explicit offline replay with bounded data')
    last = start + (bars-1)*60
    with closing(connect()) as conn, conn.cursor() as cur:
        cur.execute('SHOW transaction_read_only')
        if cur.fetchone()[0] != 'on':
            raise RuntimeError('Requires read-only DB access')
        cur.execute('SELECT contracttype, precisions FROM descriptors WHERE symbol=%s',(symbol,))
        contract, precision = cur.fetchone()
        tables = {}
        for table, query in reader.PGQUERY_READFROMDB.items():
            cur.execute(query,(symbol, start, last))
            rows = reader.formatMarketRows(cur.fetchall(),table,(start,last))
            tables[table] = {r[0]:r for r in rows}
    prices = np.array([r[2:6] for r in tables['kline'].values()],dtype=np.float64)
    if prices.shape != (bars,4) or not np.isfinite(prices).all() or (prices<=0).any():
        raise ValueError('Incomplete OHLC window for '+symbol)
    rates = fees.TRADINGFEE[contract]
    cfg = SymbolConfig(allocation_ratio=1/len(SYMBOLS), price_precision=precision['price'],
                       quantity_precision=precision['quantity'], quote_precision=precision['quote'],
                       market_fee=rates['MARKET']['USDT'],limit_fee=rates['LIMIT']['USDT'],
                       maintenance_tiers=tuple((r[1],r[2],r[4],r[5]) for r in margin._LEVERAGEMARGINTABLE[symbol]))
    print('PORTFOLIO_DATA',symbol,start,last,bars,hashlib.sha256(prices.tobytes()).hexdigest(),
          {k:sum(r[-1]==2 for r in v.values()) for k,v in tables.items()},flush=True)
    return prices,cfg,precision,tables


def load_portfolio(bars):
    first = datetime.strptime(os.environ.get('ATM_PORTFOLIO_START','2024-07-01'),'%Y-%m-%d')
    start = int(first.replace(tzinfo=timezone.utc).timestamp())
    times = start + np.arange(bars,dtype=np.int64)*60
    data = [_history(symbol,start,bars) for symbol in SYMBOLS]
    return SYMBOLS, times, np.stack([d[0] for d in data]), [d[1] for d in data]


@lru_cache(maxsize=6)
def _pathfinder(symbol,start,bars):
    prices,_,precision,raw = _history(symbol,start,bars)
    features = _generate_pathfinder(precision,raw,prices,{}, {}, {})
    counts = np.isfinite(features[:,3:]).sum(axis=0)
    print('PORTFOLIO_FEATURES',symbol,counts.tolist(),hashlib.sha256(features.tobytes()).hexdigest(),flush=True)
    if not counts.all():
        raise ValueError('No valid MST/STS for '+symbol)
    return features


def _generate_pathfinder(precision,raw,prices,results,scalars,previous_klines):
    """Carry indicator state across whole-hour reads for long offline replays."""
    from test_gpu_analysis import STS_PARAMS
    package = 'data.common.market-analysis.'
    mst = importlib.import_module(package+'market_sentiment.analysis')
    sts = importlib.import_module(package+'short_term_scalar.analysis')
    bars = len(prices)
    hourly = {name:{} for name in ('kline','aggTrade','metric')}
    closed = {name:{} for name in hourly}
    klines = previous_klines | raw['kline'] if previous_klines else raw['kline']
    features = np.full((bars,5), np.nan, dtype=np.float64)
    features[:,0] = 0
    features[:,1] = 1
    features[:,2] = prices[:,3]
    for i,ts in enumerate(raw['kline']):
        hour = ts-ts%3600
        for name in hourly:
            getattr(aggregators,'aggregator_'+name)(raw[name],hourly[name],closed[name],ts,hour,5,precision)
        sts.generate(intervalID=0,precisions=precision,timestamp=ts,klines=klines,depths=raw['depth'],
                     analysisResults=scalars,**STS_PARAMS)
        features[i,4] = scalars[ts]['S']
        if ts-hour == 3540:
            mst.generate(intervalID=5,timestamp=hour,klines=hourly['kline'],metrics=hourly['metric'],
                         aggTrades=hourly['aggTrade'],nSamples=5,analysisResults=results)
            features[i,0] = 1
            features[i,3] = results[hour]['MST']
    return features


def inputs(name,symbols,times,prices):
    shape = len(symbols),len(times)
    if name == 'target':
        # A deterministic exposure fixture tests incremental and full exits.
        pattern = np.array([0.,.15,.15,.6,.9,.4,.25,0.,0.,.7,.35,.1,0.])
        index = np.arange(shape[1])[None,:]//7 + np.arange(shape[0])[:,None]*3
        return np.stack((np.ones(shape),pattern[index%len(pattern)]),axis=-1),np.ones((shape[0],1))
    if name == 'momentum':
        quantities = {'BTCUSDT':.01,'ETHUSDT':.25,'XRPUSDT':1000.}
        return (np.broadcast_to((times-times[0])[None,:,None],(*shape,1)).astype(np.float64),
                np.array([[.0005,quantities[s]] for s in symbols],dtype=np.float64))
    if name != 'pathfinder':
        raise ValueError(name)
    model = importlib.import_module('data.common.trading_strategies.tef.functions.teff_PATHFINDER')
    parameters = [d['defaultValue'] for d in model.DESCRIPTOR]
    analysis = np.stack([_pathfinder(s,int(times[0]),len(times)) for s in symbols])
    if not np.array_equal(analysis[:,:,2],prices[:,:,3]):
        raise ValueError('Price and analysis windows differ')
    return analysis,np.array([parameters for _ in symbols],dtype=np.float64)
