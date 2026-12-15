"""Metrics derived from saved simulation records, with explicit sampling bases."""
import hashlib
import json
import math


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('Result contains a missing or nonfinite numeric metric')
    return value


def _canonical(value):
    if isinstance(value, dict):
        return sorted([(str(key), _canonical(item)) for key, item in value.items()])
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_canonical(item) for item in value)
    if type(value) is float and math.isinf(value):
        return 'unlimited' if value > 0 else 'negative infinity'
    return value


def comparisonKey(result):
    """Compare only the same market, funding, analysis and order/risk settings."""
    common = {key: result[key] for key in ('simulationRange', 'considerSlippage', 'assets', 'positions',
                                          'currencyAnalysisConfigurations')}
    common['tradeConfigurations'] = {
        code: {key: value for key, value in settings.items()
               if key not in ('strategyType', 'strategyParams', 'teff_functionType', 'teff_functionParams')}
        for code, settings in result['tradeConfigurations'].items()}
    return hashlib.sha256(json.dumps(_canonical(common), allow_nan = False,
                                     separators = (',', ':')).encode('utf-8')).hexdigest()


def _drawdown(values):
    peak, maximum = None, 0.0
    for value in values:
        value = _number(value)
        peak = value if peak is None else max(peak, value)
        if peak > 0:
            maximum = max(maximum, (peak - value) / peak * 100)
    # A nonpositive initial investment has no defined percentage return/risk.
    return maximum if peak is not None and peak > 0 else None


def analyze(result):
    """Never infer an intraperiod equity MDD from unordered report high/lows.

    Wallet returns exclude unrealized PnL. Trade-event wallet drawdown and
    periodic-close margin drawdown are distinct sampled statistics, not the
    missing full mark-to-market equity curve. Trades are fills, not round trips.
    """
    assets, positions = result['assets'], result['positions']
    logs = result['tradeLogs']
    if type(logs) is not list:
        raise ValueError('Result trade logs must be a list')
    previous = None
    grouped = {asset: [] for asset in assets}
    for log in logs:
        timestamp = _number(log['timestamp'])
        if previous is not None and timestamp < previous:
            raise ValueError('Result trade logs are not chronological')
        previous = timestamp
        asset = positions[log['positionSymbol']]['quoteAsset']
        grouped[asset].append(log)
    reports = sorted(result['periodicReports'].items(), key = lambda item: _number(item[0]))
    rows = []
    for asset, definition in assets.items():
        summary = result['simulationSummary'][asset]
        initial = _number(definition['initialWalletBalance'])
        final = _number(summary['walletBalance_final'])
        entries, buys, sells, positive, negative, fees = 0, 0, 0, [], [], []
        wallet = [initial]
        opened, quantities, durations = {}, {}, []
        for log in grouped[asset]:
            profit = _number(log['profit'])
            fees.append(_number(log['tradingFee']))
            if profit > 0:
                positive.append(profit)
            elif profit < 0:
                negative.append(-profit)
            entries += log['logicSource'] == 'ENTRY'
            buys += log['side'] == 'BUY'
            sells += log['side'] == 'SELL'
            wallet.append(_number(log['walletBalance']))
            symbol, timestamp = log['positionSymbol'], log['timestamp']
            quantity = _number(log['totalQuantity'])
            prior = quantities.get(symbol, 0)
            if prior and (quantity == 0 or prior * quantity < 0):
                durations.append(timestamp - opened.pop(symbol))
            if quantity and (not prior or prior * quantity < 0):
                opened[symbol] = timestamp
            quantities[symbol] = quantity
        wallet.append(final)
        grossGain, grossLoss, tradingFee = math.fsum(positive), math.fsum(negative), math.fsum(fees)
        margin = [initial] + [_number(report[asset]['marginBalance_close']) for _, report in reports]
        rows.append({'asset': asset, 'initialWalletBalance': initial, 'finalWalletBalance': final,
                     'walletReturnPercent': (final / initial - 1) * 100 if initial > 0 else None,
                     'tradeEventWalletMaxDrawdownPercent': _drawdown(wallet) if initial > 0 else None,
                     'periodicCloseMarginMaxDrawdownPercent': _drawdown(margin) if initial > 0 and reports else None,
                     'fillCount': len(grouped[asset]), 'entryFillCount': entries,
                     'buyFillCount': buys, 'sellFillCount': sells,
                     'positiveProfitFillCount': len(positive), 'negativeProfitFillCount': len(negative),
                     'positiveProfitFillPercent': len(positive) / (len(positive) + len(negative)) * 100
                     if positive or negative else None,
                     'grossRealizedGain': grossGain, 'grossRealizedLoss': grossLoss,
                     'tradingFee': tradingFee, 'netRealizedProfit': grossGain - grossLoss - tradingFee,
                     'realizedProfitFactor': grossGain / grossLoss if grossLoss > 0 else None,
                     'completedPositionCycles': len(durations),
                     'averageCompletedHoldingSeconds': math.fsum(durations) / len(durations) if durations else None,
                     'openPositionCount': sum(quantity != 0 for quantity in quantities.values())})
    for row in rows:
        for value in row.values():
            if type(value) in (int, float):
                _number(value)
    return rows


def rank(results):
    """Return per-asset ranks, rejecting different comparison environments."""
    if not 2 <= len(results) <= 20:
        raise ValueError('Compare 2-20 distinct completed simulation results')
    keys = {result.get('comparisonKey') for result in results.values()}
    if len(keys) != 1 or None in keys:
        raise ValueError('Results are not comparable: market range, assets, positions, analysis or order/risk settings differ')
    assets = None
    for result in results.values():
        current = {row['asset'] for row in result['items']}
        if result.get('nextOffset') is not None or len(current) != result.get('total'):
            raise ValueError('Comparison requires complete analysis pages (at most 20 assets)')
        if assets is not None and current != assets:
            raise ValueError('Results contain different assets')
        assets = current
    ranked = []
    for asset in sorted(assets):
        rows = [{'simulationCode': code, **next(row for row in result['items'] if row['asset'] == asset)}
                for code, result in results.items()]
        if any(row['walletReturnPercent'] is None or row['tradeEventWalletMaxDrawdownPercent'] is None for row in rows):
            raise ValueError('Ranking requires a positive initial wallet balance for each asset')
        rows.sort(key = lambda row: (-row['walletReturnPercent'], row['tradeEventWalletMaxDrawdownPercent'], row['simulationCode']))
        previous, position = None, 0
        for index, row in enumerate(rows, 1):
            score = row['walletReturnPercent'], row['tradeEventWalletMaxDrawdownPercent']
            if score != previous:
                position = index
            row['rank'] = position
            previous = score
        ranked.extend(rows)
    return ranked
