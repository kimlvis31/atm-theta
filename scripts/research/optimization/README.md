# Research optimization examples

Run these commands in the Research CLI. Market examples read
the existing DataManager database and require the requested historical tables;
they do not place live orders or download missing data.

Use `enginePrecision`, `analysisPrecision`, `strategyParameterPrecision` and
`inferencePrecision` to select arithmetic for the four parts of a GPU job.
For example, `{"enginePrecision":32,"analysisPrecision":32,"strategyParameterPrecision":16,"inferencePrecision":32}`
evaluates the market and account in FP32, computes indicators in FP32, rounds
declared strategy coefficients to FP16 and runs neural inference in FP32.
The strategy evaluates the rounded coefficients, comparisons and state updates
at engine precision. Both `precision: 16` and `enginePrecision: 16` are rejected.
Select FP16 explicitly for the desired component.

Optimization uses an FP32 engine. GPU simulation supports FP32 and FP64 engines.
Indicator and coefficient requests can be FP16 or FP32. FP64 is available
for both in FP64 simulation. The engine reports reductions to its own precision.
Each indicator then applies its own `MIN_PRECISION` from `gpu.py`. All 16 current
non-neural indicators use at least FP32. An FP16 request lists the affected
indicators before calculation. This leaves strategy coefficients and neural
inference independent. Candidate management and balance trend statistics stay
in FP64. Order quantities and prices follow the engine precision.

Neural inference defaults to FP32. FP16 and FP8 require a compatible GPU and
model. CPU simulation accepts only the neural precision setting (FP32 or FP16).
The examples use the `precision: 32` shorthand.
Existing NNA model inference keeps its established arithmetic settings.

```
optimization start --file example.json
optimization start --file example_pathfinder_market.json
optimization queue
optimization status
optimization pause
optimization resume
optimization cancel
optimization list
optimization result market_pathfinder_joint_search
```

`example.json` and `example_market.json` search SMA periods and strategy scale
using market history. The former no longer references an unprovided NPY export.
`example_pathfinder_market.json` searches the real registered PATHFINDER strategy
and its hourly MST sample count and minute STS MMACD fast period together. It
requires the locally installed PATHFINDER strategy and MST/STS CUDA indicators,
plus kline, metric, aggTrade and depth histories over the selected range.

Ranges use UTC dates and exclude the ending timestamp. Change the range and
symbol to match available database history. Each saved job code is unique;
change `jobCode` before rerunning a completed example.

Indicator search fields use `interval.analysisCode.parameter`, for example
`5.MST_0.nSamples` and `0.STS.MMACDFast`. The named analysisCode must select an
active indicator feature in `data.market.analysisSettings`. Sample counts require
integer bounds and `decimals: 0`. String/list settings cannot be searched.
For STS, the largest fast period must be below the smallest slow period. Use
`scope: shared` (the default) or define each symbol's scope independently.

Analysis groups share prices and aggregated histories; each distinct parameter
group computes its required indicator values. Input preparation uses the GPU's
current free memory; evaluation checks it again after inputs and models are
resident. Concurrent work and chunk sizes adapt within the existing per-module
workspace and batch rules. No fixed job memory ceiling is applied. The winning full analysis settings are
saved in the existing result's `config.analysisParameters`. Pause/resume exists
only while the Research process is running; no disk checkpoint is written.

`considerSlippage: true` enables the engine's depth-based slippage for simulation
and optimization. Market jobs read depth history automatically. Array jobs must
provide `data.depth`: an NPY tensor `[symbol, bar, 13]` containing twelve depth
bins in BIDS5..BIDS0, ASKS0..ASKS5 order and the original source code. CROSS and
mixed margin modes use each symbol's `isolated` setting. Named strategies using
the `orders` contract may issue explicit requests; array jobs for those strategies
also require `data.timestamps`, an integer NPY vector of absolute UTC seconds.
Market and export jobs pass their real UTC timestamps automatically.
