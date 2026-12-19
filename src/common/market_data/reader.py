#ATM Modules
from common import auxiliaries, constants
from common import program_config

#Python Modules
from pathlib import Path


PGQUERY_READFROMDB = {
    'kline':    'SELECT t_open, t_close, p_open, p_high, p_low, p_close, ntrades, v, q, v_tb, q_tb, ktype FROM klines WHERE symbol = %s AND to_timestamp(%s) <= time AND time <= to_timestamp(%s) ORDER BY time ASC;',
    'depth':    'SELECT t_open, t_close, bids5, bids4, bids3, bids2, bids1, bids0, asks0, asks1, asks2, asks3, asks4, asks5, dtype FROM depths WHERE symbol = %s AND to_timestamp(%s) <= time AND time <= to_timestamp(%s) ORDER BY time ASC;',
    'aggTrade': 'SELECT t_open, t_close, quantity_buy, quantity_sell, ntrades_buy, ntrades_sell, notional_buy, notional_sell, attype FROM aggtrades WHERE symbol = %s AND to_timestamp(%s) <= time AND time <= to_timestamp(%s) ORDER BY time ASC;',
    'metric':   'SELECT t_open, t_close, open_interest, open_interest_value, long_short_ratio, mtype FROM metrics WHERE symbol = %s AND to_timestamp(%s) <= time AND time <= to_timestamp(%s) ORDER BY time ASC;'}

DESCRIPTOR_FIELDS = ('contractType', 'precisions', 'baseAsset', 'quoteAsset',
                     'kline_firstOpenTS', 'depth_firstOpenTS', 'aggTrade_firstOpenTS', 'metric_firstOpenTS',
                     'klines_availableRanges', 'depths_availableRanges', 'aggTrades_availableRanges', 'metrics_availableRanges',
                     'klines_dummyRanges', 'depths_dummyRanges', 'aggTrades_dummyRanges', 'metrics_dummyRanges')
PGQUERY_DESCRIPTORS = 'SELECT symbol, contracttype, precisions, baseasset, quoteasset, kline_firstopents, depth_firstopents, aggtrade_firstopents, metric_firstopents, klines_availableranges, depths_availableranges, aggtrades_availableranges, metrics_availableranges, klines_dummyranges, depths_dummyranges, aggtrades_dummyranges, metrics_dummyranges FROM descriptors'


def readDescriptors(pgCursor):
    #[1]: Explicit column order retains the descriptor response schema.
    pgCursor.execute(PGQUERY_DESCRIPTORS)
    return {row[0]: dict(zip(DESCRIPTOR_FIELDS, row[1:])) for row in pgCursor.fetchall()}


def formatMarketRows(rows, target, fetchRange):
    #[1]: Preserve the original tuple fields, closed flag, and dummy source.
    prefixLength, dummyBaseLen = {'kline': (11, 9), 'depth': (14, 12), 'aggTrade': (8, 6), 'metric': (5, 3)}[target]
    openIndex   = constants.COMMONDATAINDEXES['openTime'][target]
    fetchedData = {row[openIndex]: tuple(row[:prefixLength]) + (True, row[prefixLength]) for row in rows}
    timestamps  = auxiliaries.getTimestampList_byRange(intervalID        = constants.KLINTERVAL,
                                                       mrktReg           = None,
                                                       timestamp_beg     = fetchRange[0],
                                                       timestamp_end     = fetchRange[1],
                                                       lastTickInclusive = True)
    result = []
    for timestamp in timestamps:
        if timestamp in fetchedData:
            result.append(fetchedData[timestamp])
        else:
            closeTime = auxiliaries.getNextIntervalTickTimestamp(intervalID = constants.KLINTERVAL,
                                                                 timestamp  = timestamp,
                                                                 mrktReg    = None,
                                                                 nTicks     = 1) - 1
            result.append(tuple([timestamp, closeTime] + [None] * dummyBaseLen + [True, constants.FORMATTEDDATATYPE_DUMMY]))
    return result


def fetchMarketData(pgPool, marketData, symbol, target, fetchRange, rowFormatter = None):
    #[1]: Retain the established response codes and availability comparison.
    metadata = marketData.get(symbol)
    if metadata is None:
        return {'result': 'SNF', 'data': None}
    if target not in PGQUERY_READFROMDB:
        return {'result': 'UDT', 'data': None}
    available = False
    for rangeBeg, rangeEnd in metadata[f'{target}s_availableRanges'] or ():
        fetchBeg, fetchEnd = fetchRange
        classification  = 0b1000 * (0 <= rangeBeg - fetchBeg)
        classification += 0b0100 * (0 <= rangeBeg - fetchEnd)
        classification += 0b0010 * (0 < rangeEnd - fetchBeg)
        classification += 0b0001 * (0 < rangeEnd - fetchEnd)
        if classification in (0b0010, 0b1010, 0b1011, 0b0011):
            available = True
            break
    if not available:
        return {'result': 'DNA', 'data': None}

    #[2]: Each caller borrows and returns its own process-local connection.
    pgConn   = None
    pgCursor = None
    try:
        pgConn   = pgPool.getconn()
        pgCursor = pgConn.cursor()
        pgCursor.execute(PGQUERY_READFROMDB[target], (symbol, fetchRange[0], fetchRange[1]))
        data = (formatMarketRows if rowFormatter is None else rowFormatter)(pgCursor.fetchall(), target, fetchRange)
        return {'result': 'SDF', 'data': data, 'fetchRange': fetchRange}
    finally:
        if pgCursor is not None:
            pgCursor.close()
        if pgConn is not None:
            try:
                pgConn.rollback()
            finally:
                pgPool.putconn(pgConn)


def readDatabaseEndpoint(path_project):
    #[1]: A running database is sufficient; Research never needs a Live process.
    commonPath = Path(path_project) / 'sys' / 'configs' / 'common' / 'system.config'
    endpoint   = program_config._readConfig(commonPath).get('marketDB')
    if not isinstance(endpoint, dict):
        raise ValueError('marketDB endpoint is missing from common/system.config; configure the existing database host and port or initialize Live once')
    program_config._validateEndpoint(endpoint, 'marketDB')
    return endpoint.copy()
