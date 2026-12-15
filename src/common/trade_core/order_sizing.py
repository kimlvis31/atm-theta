"""Quantity limits for explicit strategy order sizes.

Target exposure orders retain the established execution-path calculations.
"""

import math
from decimal import Decimal, ROUND_DOWN


def getExplicitOrderQuantity(handler, position, allocatedBalance, availableBalance, leverage, quantityPrecision):
    """Return a bounded quantity for an explicit ENTRY or EXIT handler."""
    sizeType = handler['sizeType']
    sizeValue = handler['sizeValue']
    price = position['currentPrice']
    currentQuantity = abs(position['quantity'])
    if not (math.isfinite(price) and 0 < price and math.isfinite(leverage) and 0 < leverage):
        return 0.0
    if not (isinstance(sizeValue, (int, float)) and math.isfinite(sizeValue) and 0 <= sizeValue):
        return 0.0
    # Decimal arithmetic keeps an already valid lot such as 0.3 at a 0.1
    # precision intact, including when a resting request is checked again.
    price = Decimal(str(price))
    leverage = Decimal(str(leverage))
    currentQuantity = Decimal(str(currentQuantity))
    sizeValue = Decimal(str(sizeValue))
    allocatedBalance = Decimal(str(allocatedBalance))
    availableBalance = Decimal(str(availableBalance))
    entryPrice = position['entryPrice']
    if entryPrice is not None:
        entryPrice = Decimal(str(entryPrice))
    committedBalance = currentQuantity*entryPrice/leverage if entryPrice is not None else Decimal(0)
    if sizeType == 'TARGET_EXPOSURE' and sizeValue <= 1:
        balanceDifference = allocatedBalance*sizeValue-committedBalance
        if handler['type'] == 'ENTRY':
            quantity = max(Decimal(0), balanceDifference)*leverage/price
        elif handler['type'] == 'EXIT':
            if sizeValue == 0:
                quantity = currentQuantity
            elif entryPrice is not None and 0 < entryPrice:
                quantity = max(Decimal(0), -balanceDifference)*leverage/entryPrice
            else:
                return 0.0
        else:
            return 0.0
    elif sizeType == 'QUANTITY':
        quantity = sizeValue
    elif sizeType == 'AMOUNT':
        quantity = sizeValue*leverage/price
    elif sizeType == 'POSITION_RATIO' and handler['type'] == 'EXIT' and sizeValue <= 1:
        quantity = currentQuantity*sizeValue
    else:
        return 0.0

    if handler['type'] == 'ENTRY':
        if handler.get('reduceOnly', False):
            return 0.0
        remainingBalance = max(Decimal(0), min(allocatedBalance-committedBalance, availableBalance))
        # Explicit limit prices must fit the same allocation and available funds.
        executionPrice = max(price, Decimal(str(handler.get('price') or price)))
        quantity = min(quantity, remainingBalance*leverage/executionPrice)
    elif handler['type'] == 'EXIT':
        quantity = min(quantity, currentQuantity)
    else:
        return 0.0

    unit = Decimal(1).scaleb(-quantityPrecision)
    return float(quantity.quantize(unit, rounding = ROUND_DOWN))
