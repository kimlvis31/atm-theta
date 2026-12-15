"""Immutable instructions produced by a trading strategy."""
from dataclasses import dataclass


@dataclass(frozen = True, slots = True)
class TradeHandler:
    action: str
    side: str
    sizeType: str = 'TARGET_EXPOSURE'
    sizeValue: float = 0.0
    orderType: str | None = None
    price: float | None = None
    reduceOnly: bool = False
    priority: int = 0
    expiration: float | None = None
    strategyID: str | None = None
