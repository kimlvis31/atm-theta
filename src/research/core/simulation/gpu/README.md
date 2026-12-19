# CUDA persistent orders

A trusted local `gpu.py` registration may return
`CUDAStrategy(name, source, parameter_count, feature_count, state_size,
contract="orders", max_handlers=4)`. Both ordinary Simulation and optimization
resolve this registration; no CPU strategy supplies execution results.

The source implements this callback:

```cpp
__device__ void strategy_orders(
    const real* prices, const real* analysis, const real* parameters,
    real* state, int symbol, int t, int bars, int features,
    const AccountSnapshot* account, OrderIntent* handlers, int* count);
```

Emit at most `max_handlers` records and set `*count`. Capacity is 1..32.
The engine owns the output array and resets its records for each decision.
Model state belongs to the strategy; its trusted tracker decoder converts
state snapshots to the original saved tracker dictionary.

| Field | Values |
| --- | --- |
| action | 0 HOLD, 1 ENTRY, 2 CLEAR, 3 EXIT, 4 CANCEL |
| direction | +1 BUY, -1 SELL |
| quantity | Size value, interpreted using size_type |
| size_type | 0 QUANTITY, 1 AMOUNT, 2 POSITION_RATIO, 3 TARGET_EXPOSURE |
| order_type | 0 MARKET, 1 LIMIT, 2 ADAPTIVE |
| price | LIMIT price; <=0 uses configured orderOffset; MARKET uses decision close |
| expiration | Absolute int64 epoch seconds; 0 means none |
| reduce_only | Nonzero forbids ENTRY; EXIT/CLEAR remain bounded by position |

Pass the actual absolute timestamps as CUDA int64 `[bars]` to
`GPUSimulator.evaluate(timestamps=...)`. `account->timestamp` retains that int64
value in FP32 as well as FP64. Avoid putting large absolute epochs into FP32
analysis columns; derive expiration from the exact account timestamp.

`AccountSnapshot` includes the current symbol/account fields and
`pending_action`, `pending_direction`, `pending_quantity`, `pending_price`,
`pending_order_type`. Pending fields are zero when there is no order. One
persistent order exists per symbol. Cancellation matches its side and is
processed before new handlers. A forced stop cancels the pending request and
preempts generic handlers. Liquidation cancels the order and resets model state.

Handler expiration is checked when a new handler is accepted. The original CPU
OCR does not retain expiration after acceptance: resting orders persist until
fill, explicit cancellation, forced stop, or liquidation. A strategy wanting a
resting timeout emits CANCEL itself. New handlers blocked by an existing pending
request are discarded at the end of that execution bar, matching the CPU queue.

`order_batch_strategy()` in `strategies.py` is an executable example used by the
offline parity tests. Its eight columns are action, direction, size_value,
order_type, price, size_type, expiry_after_seconds, reduce_only. The expiry column
is a relative `expiry_after_seconds`
that the callback adds to `account->timestamp`. Zero action ends a batch.

Margin may mix CROSS and isolated symbols in one quote wallet. Optional
`depth` has CUDA shape `[symbols,bars,13]`: BIDS5..BIDS0, ASKS0..ASKS5 notional
bins followed by source. Execution on bar t+1 uses bar t depth. Sources 1/2 use
the original missing-depth compensation; other valid sources consume bins and
apply the original exhausted-liquidity penalty. Only MARKET fills slip.

The order ABI and its persistent storage are compiled only for `orders`.
Existing `intent` and `target` callbacks retain their original interfaces.
Sizing uses decimal round-trip operands and reduced fractions until final lot
truncation, avoiding premature binary division at ordinary decimal boundaries.
CPU uses Decimal(str(...)); exact parity for all extreme operand magnitudes and
28-digit Decimal context rounding has not been established. No numeric epsilon
is used to move a quantity across a lot boundary.
