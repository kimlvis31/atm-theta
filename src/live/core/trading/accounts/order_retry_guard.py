"""Pure checks for continuing an existing request; never submits an order."""
import math


TERMINAL = frozenset(('FILLED', 'CANCELED', 'EXPIRED', 'EXPIRED_IN_MATCH', 'REJECTED'))
NOT_SUBMITTED = frozenset(('INVALIDREQUESTER', 'SERVERUNAVAILABLE', 'LOCALIDNOTFOUND',
    'ACCOUNTNOTACTIVATED', 'APIRATELIMITREACHED', 'POSITIONNOTFOUND', 'UNSUPPORTEDORDERTYPE'))


def creation_failure_kind(reason, account_type):
    if reason in NOT_SUBMITTED:
        return 'not_submitted'
    # The API owner returns APIERROR only for a definite API rejection or its
    # local cooldown guard. Ambiguous sends remain tracked until a separately
    # classified ORDERSTATEUNKNOWN response. Never infer this from error text.
    if reason in ('ORDERREJECTED', 'APIERROR') or (account_type == 'VIRTUAL' and reason == 'VIRTUALRANDOM'):
        return 'rejected'
    return 'uncertain'


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def fresh_snapshot(now, started, completed, after):
    return (all(finite(value) for value in (now, started, completed, after))
            and after < started <= completed <= now and now-completed <= 10
            and completed-started <= 10)


def clear_residual(ocr, result, remaining, precision):
    """A confirmed terminal automated MARKET CLEAR may continue to zero only.

    PARTIALLY_FILLED is a live order status, never evidence of termination.
    The caller separately checks authoritative snapshot freshness and identity.
    """
    params = ocr.get('orderParams', {})
    order = result.get('orderResult') or {}
    if (ocr.get('logicSource') != 'CLEAR' or params.get('type') != 'MARKET'
            or params.get('reduceOnly') is not True or ocr.get('tradeHandlerID') is None
            or ocr.get('forceClearRID') is not None or ocr.get('targetQuantity') != 0
            or result.get('result') is not True or order.get('status') not in TERMINAL
            or not finite(remaining) or remaining == 0):
        return None
    original = ocr.get('originalQuantity')
    executed = order.get('executedQuantity')
    requested = params.get('quantity')
    recorded = ocr.get('executedQuantity')
    if (not all(finite(value) for value in (original, executed, requested, recorded))
            or original == 0 or remaining*original <= 0 or abs(remaining) >= abs(original)
            or not 0 < executed <= requested or recorded != executed):
        return None
    expected = round(requested-executed, precision)
    return abs(remaining) if expected == abs(remaining) else None


def automated_clear(ocr):
    params = ocr.get('orderParams', {})
    return (ocr.get('logicSource') == 'CLEAR' and params.get('type') == 'MARKET'
            and params.get('reduceOnly') is True and ocr.get('tradeHandlerID') is not None
            and ocr.get('forceClearRID') is None and ocr.get('targetQuantity') == 0)


def clear_rejection_quantity(ocr, result, remaining, account_type):
    """No fill may be inferred from a rejected CREATE or an empty terminal order.

    Fresh authoritative quantities, result identity and manual controls are the
    caller's responsibility. A quantity change or a previous unattributed fill
    cannot be repaired by sending a new order here.
    """
    params = ocr.get('orderParams', {})
    requested, recorded = params.get('quantity'), ocr.get('executedQuantity')
    original = ocr.get('originalQuantity')
    if (not automated_clear(ocr) or not all(finite(value) for value in
            (remaining, requested, recorded, original)) or remaining == 0 or original*remaining <= 0
            or abs(remaining) > abs(original) or abs(remaining) != requested or recorded != 0):
        return None
    if result.get('result') is False and result.get('requestType') == 'CREATE':
        if creation_failure_kind(result.get('failType'), account_type) == 'rejected':
            return abs(remaining)
    order = result.get('orderResult') or {}
    if (result.get('result') is True and order.get('status') == 'REJECTED'
            and order.get('executedQuantity') == 0):
        return abs(remaining)
    return None
