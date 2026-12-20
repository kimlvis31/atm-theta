# Research optimization examples

Run these commands in the Research CLI. Market examples read
the existing DataManager database and require the requested historical tables;
they do not place live orders or download missing data.

One JSON field, `precision`, selects the mode: `16` or `"FP16"`, and likewise
`32`/`"FP32"`. Optimization defaults to FP32 and supports FP16/FP32; FP64 search
is disabled. GPU simulation supports FP16/FP32/FP64. The dedicated
`simulation gpu` command defaults to FP32 for compatibility; ordinary Simulation
with `device: "GPU"` defaults to FP64. CPU Simulation keeps its existing behavior.
FP4/FP8 are unsupported. No arithmetic precision is silently substituted when a
GPU or strategy does not support the selected mode.

FP16 uses native half operations for supported strategy indicators and weights,
with required protected operations in FP32. Market/analysis transfer buffers use
FP32, or FP64 when FP64 simulation is selected. Optimizer administration and
accumulated statistics remain FP64. Status/result views identify the selected
mode, and the existing result `config.precision` records it. The examples use
FP32; change only `precision` to request another supported mode.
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
