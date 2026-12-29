# CUDA persistent orders

<a id="simulation-state"></a>
## Comparing CPU and GPU state

While a `Simulation` is queued, attach a callable with `setStateDiagnostics(consumer)`. Both devices report a `SimulationState` after fills and account updates and before the next decision. Each row contains a UTC timestamp, cumulative trade count, quantities keyed by symbol, and wallet balances keyed by asset. CUDA delivers rows in batches and omits the repeated boundary bar. The default path allocates no state trace.

Check `getStateDiagnosticsStatus()` for errors and the expected number of delivered rows on both runs. An observer failure stops delivery and leaves the simulation running. Use `first_state_mismatch(cpu_rows, gpu_rows)` from [state_diagnostics.py](../state_diagnostics.py) to locate the first difference. Matching inputs return `None`. The comparison is exact by default. Optional tolerances apply to quantities and balances only. See the [example](GPU_MODULES.md#simulation-state).

## Strategy registration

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


## Strategy precision and protected formats

Optimization supports FP16/FP32; ordinary GPU Simulation supports FP16/FP32/FP64.
The low-level evaluator keeps its existing `get_precision()` default (FP32).
Ordinary Simulation resolves its omitted precision to FP64 and passes that value
explicitly. The engine accepts `operation="optimization"` or `"simulation"` and
checks actual CUDA support before execution. Unsupported selections never fall
back to CPU or another precision.

FP16 uses native PTX half arithmetic and comparisons through the shared precision
helpers. Its carrier storage remains FP32 so raw prices, returns and monetary
values are never globally cast to half. The supported strategy regions are:

| Strategy | Native FP16 region | Protected FP32 region |
| --- | --- | --- |
| target / sma | Weighted exposure multiply | Direction, bounds, price, account/order calculations |
| example_momentum | Normalized return/threshold comparisons | Return division and subtraction, baseline price, requested quantity, model clock |
| Installed verified PATHFINDER | Bounded bias add, mode comparisons, weighted step arithmetic, swap exposure arithmetic | Raw prices, return/average-entry calculations, normalization denominators, counters and unbounded factors |

The local private PATHFINDER source is read and specialized in memory only. Its
LF-normalized SHA256 must match the verified layout. No private source is copied
into tracked source files, written elsewhere, or modified. Unknown layouts fail
explicitly. The original FP32 and FP64 callback sources remain unchanged.

Other strategies must explicitly supply `CUDAStrategy.fp16_source` (CUDA source
or a trusted in-memory source factory). `require_strategy_precision(strategy,
bits)` is the authoritative preflight API. Optional `fp16_parameter_indices`
identifies half operands; `fp16_positive_parameters` identifies thresholds that
must remain positive after conversion. These checks run in the existing CUDA
input-validation reduction and allocate no parameter-sized temporary tensors.
Protected quantity parameters are excluded from blanket half-range restrictions.

For FP16 and FP32 runs, account, order, price and base analysis calculations use
FP32; FP64 runs retain double calculations. FP16 model-state fields and input
arrays use FP32 storage, with half rounding confined to the explicit native
expressions above. Engine timestamps and expirations remain int64. Accumulated
statistics, event buffers, account-history buffers and report aggregation use
FP64 in every mode. An FP64 output buffer preserves the calculated FP32 value;
it does not recover digits already rounded by the selected arithmetic mode.

Base MST/STS generation remains FP32 in low-precision modes. NNA model dtypes,
weights and execution settings are not changed by strategy precision selection.
