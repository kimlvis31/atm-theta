"""Detached, immutable strategy inputs shared by Live and Research.

Only the current linearized analysis and allowlisted account data belong here.
Account instances, control trackers and Research history are never copied.
"""
from collections.abc import Mapping
import math
from types import MappingProxyType

import numpy


class FrozenMapping(tuple, Mapping):
    """A sealed mapping holding only detached, recursively immutable values."""
    __slots__ = ()

    def __new__(cls, value = None):
        frozen = freezeValue({} if value is None else value)
        if not isinstance(frozen, FrozenMapping):
            raise TypeError('An immutable mapping requires mapping input')
        if cls is FrozenMapping:
            return frozen
        return tuple.__new__(cls, tuple.__iter__(frozen))

    def __getitem__(self, key):
        return tuple.__getitem__(self, 0)[key]

    def __contains__(self, key):
        try:
            self[key]
            return True
        except KeyError:
            return False

    def __iter__(self):
        return iter(tuple.__getitem__(self, 0))

    def __len__(self):
        return len(tuple.__getitem__(self, 0))

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name, value):
        raise TypeError('Strategy snapshots are immutable')

    def __delattr__(self, name):
        raise TypeError('Strategy snapshots are immutable')

    def __eq__(self, other):
        return Mapping.__eq__(self, other)

    def __ne__(self, other):
        return not self == other

    __hash__ = None

    def __repr__(self):
        return type(self).__name__ + '(' + repr(dict(self.items())) + ')'


class TradingContext(FrozenMapping):
    __slots__ = ()


def _sealDetachedMapping(detached):
    # Internal use only: accept a newly owned dictionary whose keys/values have
    # already been detached and validated. Never pass a source dictionary or
    # mutate/retain the dictionary after sealing it.
    return tuple.__new__(FrozenMapping, (MappingProxyType(detached),))


def _mapping(items):
    # This dictionary is created here and never returned or retained elsewhere.
    # The proxy cannot observe subsequent changes in any input dictionary.
    return _sealDetachedMapping(dict(items))


def _freezeKey(value):
    if value is None or type(value) in (str, bytes, bool, int, float, complex):
        return value
    if type(value) is tuple:
        return tuple(_freezeKey(item) for item in value)
    if isinstance(value, numpy.generic):
        item = value.item()
        if isinstance(item, numpy.generic):
            raise TypeError('Unsupported strategy snapshot numpy key precision')
        return _freezeKey(item)
    raise TypeError('Unsupported strategy snapshot mapping key')


def _freeze(value, active):
    if value is None or type(value) in (str, bytes, bool, int, float, complex):
        return value
    if type(value) in (FrozenMapping, TradingContext):
        return value
    if isinstance(value, numpy.generic):
        if value.dtype.kind not in 'biufcSU':
            raise TypeError('Unsupported strategy snapshot numpy scalar')
        item = value.item()
        if isinstance(item, numpy.generic):
            raise TypeError('Unsupported strategy snapshot numpy scalar precision')
        return _freeze(item, active)
    if id(value) in active:
        raise TypeError('Cyclic strategy snapshot input')
    active.add(id(value))
    try:
        if type(value) in (dict, MappingProxyType):
            return _mapping((_freezeKey(key), _freeze(item, active)) for key, item in value.items())
        if type(value) in (list, tuple):
            return tuple(_freeze(item, active) for item in value)
        if type(value) in (set, frozenset):
            return frozenset(_freezeKey(item) for item in value)
        if type(value) is numpy.ndarray:
            if value.dtype.kind not in 'biufcSU':
                raise TypeError('Unsupported strategy snapshot numpy array')
            # Read-only ndarrays can have writeability re-enabled or metadata
            # edited. Nested tuples preserve numeric values without that escape.
            return _freeze(value.tolist(), active)
        raise TypeError('Unsupported strategy snapshot value type')
    finally:
        active.remove(id(value))


def freezeValue(value):
    """Copy supported values into immutable types; reject unknown objects/keys.

    Numeric NumPy arrays become nested tuples, compatible with numpy.asarray.
    Errors intentionally contain no input values (which may be credentials).
    """
    return _freeze(value, set())


def _freezeAnalysis(analysis):
    # Linearized analyses normally contain only scalar cells. The dictionary
    # backing this mapping is still freshly owned by the snapshot.
    if type(analysis) is dict:
        detached = analysis.copy()
        for key, value in detached.items():
            if type(key) is not str or (value is not None and type(value) not in (str, bytes, bool, int, float, complex)):
                break
        else:
            return _sealDetachedMapping(detached)
        return freezeValue(detached)
    return freezeValue(analysis)


def prepareTradingInputs(symbol, timestamp, analysis, assets, positions, orders = None,
                         positionDefinitions = None, slExited = None, scope = 'ACCOUNT',
                         tef = False, params = None):
    """Detach all inputs before any strategy or lifecycle callback is invoked.

    The TEF contract needs no account snapshot. Other strategies retain the
    complete account contract unless they explicitly declare SYMBOL scope.
    No source dictionary or lazy reader survives this preparation boundary.
    """
    if not tef:
        return createTradingContext(symbol, timestamp, analysis, assets, positions, orders,
                                    positionDefinitions, slExited, scope = scope)
    if type(params) is tuple:
        for value in params:
            if value is not None and type(value) not in (str, bytes, bool, int, float, complex):
                params = freezeValue(params)
                break
    else:
        params = freezeValue(params)
    # The core handles quantity/tradeStatus itself and supplies only a checked
    # quantity number to TEF. This boundary never reads any account dictionary.
    return _freezeAnalysis(analysis), params


_ASSET_FIELDS = frozenset((
    'marginBalance', 'walletBalance', 'isolatedWalletBalance',
    'isolatedPositionInitialMargin', 'crossWalletBalance', 'openOrderInitialMargin',
    'crossPositionInitialMargin', 'crossMaintenanceMargin', 'unrealizedPNL',
    'isolatedUnrealizedPNL', 'crossUnrealizedPNL', 'availableBalance',
    'assumedRatio', 'allocatableBalance', 'allocationRatio', 'allocatedBalance',
    'weightedAssumedRatio', 'commitmentRate', 'riskLevel'))
_POSITION_FIELDS = frozenset((
    'contractType', 'quoteAsset', 'tradeStatus', 'reduceOnly', 'stopTradeOnFSL',
    'stopTradeOnUnknownTrade', 'tradable', 'currencyAnalysisCode',
    'currencyAnalysisConfigurationCode', 'tradeConfigurationCode', 'quantity',
    'entryPrice', 'leverage', 'isolated', 'isolatedWalletBalance',
    'positionInitialMargin', 'openOrderInitialMargin', 'maintenanceMargin',
    'currentPrice', 'unrealizedPNL', 'liquidationPrice', 'assumedRatio',
    'allocatedBalance', 'maxAllocatedBalance', 'weightedAssumedRatio',
    'commitmentRate', 'riskLevel'))
_ORDER_FIELDS = frozenset((
    'symbol', 'side', 'type', 'orderType', 'quantity', 'price', 'reduceOnly',
    'timeInForce', 'recompare'))
_PRECISION_FIELDS = frozenset(('price', 'quantity', 'quote'))
_MARKET_FIELDS = {
    'openPrice': 'KLINE_OPENPRICE', 'highPrice': 'KLINE_HIGHPRICE',
    'lowPrice': 'KLINE_LOWPRICE', 'closePrice': 'KLINE_CLOSEPRICE',
    'openTime': 'OPENTIME', 'closeTime': 'CLOSETIME'}


def _requireMapping(value):
    if type(value) not in (dict, MappingProxyType, FrozenMapping, TradingContext):
        raise TypeError('Strategy snapshot input requires a plain mapping')
    return value


def _scalar(value):
    if value is None or type(value) in (str, bytes, bool, int, float, complex):
        return value
    frozen = freezeValue(value)
    if frozen is not None and type(frozen) not in (str, bytes, bool, int, float, complex):
        raise TypeError('Strategy account fields require scalar values')
    return frozen


def _select(record, fields):
    """Select checked scalars into a new dictionary owned only by the caller."""
    record = _requireMapping(record)
    # Check keys before membership so unknown objects cannot supply surprising
    # hash/equality behavior or survive as dynamic keys in a snapshot.
    for key in record:
        if type(key) is not str:
            raise TypeError('Strategy account fields require string keys')
    result = {}
    for key in fields:
        if key in record:
            value = record[key]
            result[key] = value if value is None or type(value) in (str, bytes, bool, int, float, complex) else _scalar(value)
    return result


def _position(record, definition):
    if _requireMapping(definition):
        result = _select(definition, _POSITION_FIELDS)
        result.update(_select(record, _POSITION_FIELDS))
    else:
        result = _select(record, _POSITION_FIELDS)
    precisions = record.get('precisions', definition.get('precisions'))
    if precisions is not None:
        selected = _select(precisions, _PRECISION_FIELDS)
        result['precisions'] = _sealDetachedMapping(selected)
    return _sealDetachedMapping(result)


def createTradingContext(symbol, timestamp, analysis, assets, positions, orders = None,
                         positionDefinitions = None, slExited = None, scope = 'ACCOUNT'):
    """Build an immutable current-time snapshot from core dictionaries.

    ``timestamp`` is supplied by the caller: no wall clock or Research history
    is consulted. Research definitions provide static position fields only.
    Orders are indexed by symbol in both cores and include only the order
    referenced by that position's current order-creation request. SYMBOL scope
    is an explicit strategy opt-in; the default retains all assets/positions.
    """
    if type(symbol) is not str:
        raise TypeError('Strategy symbol requires a string')
    timestamp = _scalar(timestamp)
    if type(timestamp) not in (int, float) or (type(timestamp) is float and not math.isfinite(timestamp)):
        raise TypeError('Strategy timestamp requires a number')
    assets = _requireMapping(assets)
    positions = _requireMapping(positions)
    definitions = {} if positionDefinitions is None else _requireMapping(positionDefinitions)
    if orders is not None:
        orders = _requireMapping(orders)
    if type(scope) is not str or scope not in ('ACCOUNT', 'SYMBOL'):
        raise ValueError('Strategy context scope must be ACCOUNT or SYMBOL')
    if scope == 'SYMBOL':
        present = symbol in positions
        record = _requireMapping(positions[symbol]) if present else {}
        positions = {symbol: record} if present else {}
        definition = _requireMapping(definitions.get(symbol, {}))
        quoteAsset = record.get('quoteAsset', definition.get('quoteAsset'))
        if quoteAsset is not None and type(quoteAsset) is not str:
            raise TypeError('Strategy quote asset requires a string')
        assets = {quoteAsset: assets[quoteAsset]} if quoteAsset in assets else {}
    frozenAssets, frozenPositions, currentOrders = {}, {}, {}
    for assetName, record in assets.items():
        if type(assetName) is not str:
            raise TypeError('Strategy asset names require strings')
        selected = _select(record, _ASSET_FIELDS)
        frozenAssets[assetName] = _sealDetachedMapping(selected)
    for positionSymbol, record in positions.items():
        if type(positionSymbol) is not str:
            raise TypeError('Strategy position symbols require strings')
        record = _requireMapping(record)
        definition = _requireMapping(definitions.get(positionSymbol, {}))
        frozenPositions[positionSymbol] = _position(record, definition)
        request = record.get('_orderCreationRequest')
        if request is None:
            continue
        request = _requireMapping(request)
        if orders is None:
            status = request.get('status')
            if type(status) is not str or status not in ('DISPATCHED', 'RESTING', 'CANCELING'):
                continue
            order = request.get('orderParams')
        else:
            status = 'RESTING'
            code = request.get('orderCode')
            # Research order codes are (symbol, local monotonic ID). Validate
            # before lookup, and never expose local IDs or the complete store.
            order = None if code is None else orders.get(_freezeKey(code))
        if order is None:
            continue
        selected = _select(order, _ORDER_FIELDS)
        selected['symbol'] = positionSymbol
        selected['orderType'] = selected.pop('type', selected.get('orderType'))
        for field in ('strategyID', 'tradeConfigurationCode'):
            value = request.get(field)
            if value is not None and type(value) is not str:
                raise TypeError('Strategy order ownership requires strings or None')
            selected[field] = value
        executed = _scalar(request.get('executedQuantity', 0)) if orders is None else 0
        quantity = selected.get('quantity')
        if type(quantity) not in (int, float) or type(executed) not in (int, float):
            raise TypeError('Strategy order quantities require numbers')
        remaining = max(0, quantity - executed)
        if remaining == 0:
            continue
        selected.update(status = status, executedQuantity = executed, remainingQuantity = remaining)
        currentOrders[positionSymbol] = _sealDetachedMapping(selected)
    position = frozenPositions.get(symbol, freezeValue({}))
    quoteAsset = position.get('quoteAsset')
    account = dict(frozenAssets.get(quoteAsset, freezeValue({})))
    account['balance'] = account.get('walletBalance')
    account['assets'] = frozenAssets
    frozenAnalysis = _freezeAnalysis(_requireMapping(analysis))
    market = {name: frozenAnalysis.get(key) for name, key in _MARKET_FIELDS.items()}
    currentPrice = position.get('currentPrice')
    market['currentPrice'] = frozenAnalysis.get('KLINE_CLOSEPRICE') if currentPrice is None else currentPrice
    market['symbol'], market['timestamp'] = symbol, timestamp
    return TradingContext({
        'symbol': symbol, 'timestamp': timestamp, 'analysis': frozenAnalysis,
        'account': account, 'market': market, 'position': position,
        'positions': frozenPositions, 'orders': currentOrders,
        'slExited': freezeValue(slExited)})
