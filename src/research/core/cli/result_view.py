"""Bounded, credential-free views of existing Research result records."""
import math
import json
from itertools import islice


TRADE_FIELDS = ('timestamp', 'positionSymbol', 'logicSource', 'side', 'quantity', 'price',
                'profit', 'tradingFee', 'totalQuantity', 'entryPrice', 'walletBalance')
TRAINING_FIELDS = ('startTime', 'endTime', 'target', 'lossAverage', 'trainingPrecision')


def scalarFields(value, fields):
    if not isinstance(value, dict):
        return {}
    return {key: item[:160] if isinstance(item, str) else item
            for key, item in value.items() if key in fields
            and (item is None or type(item) in (str, bool, int, float))
            and (type(item) is not float or math.isfinite(item))}


def numericTree(value, depth = 0):
    """Result asset/time keys and numeric metrics only; arbitrary text is excluded."""
    if depth > 3:
        return None
    if value is None or type(value) in (bool, int):
        return value
    if type(value) is float:
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key)[:80]: numericTree(item, depth + 1)
                for key, item in islice(value.items(), 50)
                if type(key) in (str, int, float)
                and not any(word in str(key).lower() for word in ('key', 'secret', 'token', 'password'))
                and (item is None or type(item) in (bool, int, float, dict))}
    return None


def resultPage(result, dataName, offset, limit):
    if dataName not in ('summary', 'trades', 'reports', 'analysis'):
        raise ValueError('Unknown result view')
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 20:
        raise ValueError('Invalid result page')
    if dataName == 'analysis':
        from research.core.cli.result_analysis import analyze, comparisonKey
        rows = analyze(result)
        return {'result': True, 'view': 'analysis', 'offset': offset, 'total': len(rows),
                'nextOffset': offset + limit if offset + limit < len(rows) else None,
                'comparisonKey': comparisonKey(result), 'items': rows[offset:offset + limit],
                'basis': 'Wallet return excludes unrealized PnL; drawdowns use trade-event wallet and periodic-close margin samples. '
                         'No full equity MDD is available. Fill statistics are not round-trip win rates.'}
    name = {'summary': 'simulationSummary', 'trades': 'tradeLogs', 'reports': 'periodicReports'}[dataName]
    data = result[name]
    if isinstance(data, dict):
        items = list(islice(data.items(), offset, offset + limit))
        rows = [{'key': str(key)[:80], 'values': numericTree(value)} for key, value in items]
    elif dataName == 'trades' and isinstance(data, list):
        rows = [scalarFields(item, TRADE_FIELDS) for item in data[offset:offset + limit]]
    else:
        raise ValueError('Unsupported result structure')
    bounded = []
    size = 0
    for row in rows:
        encoded = len(json.dumps(row, ensure_ascii = True))
        if encoded > 8192:
            row = {'omitted': 'Record exceeds the display size limit'}
            encoded = len(json.dumps(row))
        if size + encoded > 24000:
            break
        bounded.append(row)
        size += encoded
    rows = bounded
    return {'result': True, 'view': dataName, 'offset': offset, 'total': len(data),
            'nextOffset': offset + len(rows) if offset + len(rows) < len(data) else None, 'items': rows}
