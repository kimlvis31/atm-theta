# Research GPU 모듈 개발 규격과 최적화 연결 현황

이 문서는 현재 소스의 실행 계약을 설명합니다. 일반 지표, 종합분석, 거래 전략은 서로 다른 등록·상태·호출 규약을 사용합니다. 예시는 공개 SMA와 `example_momentum`을 기준으로 하며, 비공개 모듈의 구현이나 실거래 기능을 포함하지 않습니다. 문서의 연결 현황과 회귀 항목은 테스트 실행 결과나 성능 개선의 실측 보고를 대신하지 않습니다.

## 1. 실행 경로와 담당 파일

| 영역 | 현재 진입점 | 역할 |
|---|---|---|
| 일반 지표 등록 | `plugins.py` | `sys/data/common/market-analysis/*/gpu.py`의 모듈 metadata 검색 |
| 전체 이력 분석 | `analysis.py`, `pipeline.py` | `AnalysisCache`, `PreparedMarket.build_features()` |
| 순차 chunk 분석 | `streaming.py` | `IndicatorContinuation`, `StreamingAnalysis` |
| 지표 내부 병렬화 | `parallel_analysis.py` | 모듈이 선언한 준비·점화식·최종화 CUDA stages 호출 |
| forming candle | `streaming_aggregate.py`, `streaming_preview.py` | 인과적인 prefix 집계와 미확정 봉의 독립 preview |
| 일반 NNA | `streaming_nna.py`, `nna.py` | 모델 metadata에 맞춘 관측 window와 CUDA 추론 |
| GPU 종합분석 | `streaming_combined.py` | 공통 종합분석 scheduler와 CUDA 데이터·callback 연결 |
| 전략 등록 | `strategy_registry.py`, `strategies.py` | `FeatureSpec`, `StrategySpec`, `CombinedSpec`, `CUDAStrategy` |
| CUDA 실행 | `runtime.py` | NVRTC 컴파일, 인자 ABI 확인, 현재 CUDA stream에서 실행 |
| GPU 평가 | `engine.py` | 가격·분석 tensor와 후보 전략 파라미터의 평가 |
| 최적화 분석 준비 | `../../cli/gpu_market.py` | 분석 설정 바인딩, 전체 이력 context와 analysis builder |
| 최적화 이력 재사용 | `../../optimization/market_analysis.py` | 불변 모듈 이력, 의존성별 종합분석 cache, 제한된 CUDA 준비 stream |
| 최적화 실행 범위 | `../../optimization/execution_scope.py` | 동일 실행 범위의 준비·평가 stream 재사용과 동시 사용 검증 |
| 후보 검색·그룹 평가 | `../../optimization/parameter_optimizer.py` | `ParameterOptimizer`, `SimulationObjective` |

파일명은 이 문서가 있는 `simulation/gpu` 디렉터리를 기준으로 합니다. 최적화의 market 경로는 `prepare_market()`으로 불변 시장 이력을 준비하고, 지원 모듈에는 새 streaming engine을 사용합니다. 종합분석은 그룹별 scheduler와 완료 이력 cache를 연결합니다. simulation의 chunk continuation을 optimization 후보 사이에 이어 쓰는 구조는 아닙니다.

## 2. 공통 입력·정밀도·CUDA 계약

### 데이터 배치

- 일반 분석 입력은 CUDA의 행 우선 tensor `[bars, columns]`입니다. 열 순서는 `common.constants`의 CPU 시장 데이터 열 순서와 같습니다.
- 계산용 열 수는 `kline=11`, `depth=14`, `aggTrade=8`, `metric=5`입니다. transport의 closed/source metadata 열을 계산용 ABI에 임의로 추가하지 않습니다.
- 없는 수치의 표현은 NaN입니다. warmup과 결측 전파를 CPU 구현 및 기준 serial CUDA와 맞춰야 합니다.
- 지표 출력은 `[field, bars]`이며 Python에서는 `FIELDS` 이름별 1차원 vector로 반환합니다. 최종 전략 입력은 `[symbol, bars, features]`, 가격은 `[symbol, bars, OHLC=4]`입니다.
- streaming raw 입력은 완료된 canonical 봉이며, chunk 사이가 연속적이고 중복되지 않아야 합니다. 심볼 순서·raw 간격을 도중에 바꾸면 안 됩니다.
- 시간대 ID는 `common.constants`를 사용합니다. 예를 들어 `KLINE_INTERVAL_ID_3m=1`, `KLINE_INTERVAL_ID_5m=2`입니다. ID 숫자를 분 단위로 해석하면 안 됩니다.

### 정밀도

| 계산 영역 | 현재 계약 |
|---|---|
| 시스템 엔진 | `enginePrecision`: simulation은 64/32, optimization은 32/16; 모든 선택에서 가격·수량·주문·잔고·증거금·수수료·통계는 FP64. 탐색 16은 변동 후보 파라미터 변환 전용 |
| 일반 지표·전략 | `analysisPrecision=64/32/16`(탐색은 32/16); 일반 지표 16은 아래 혼합정밀 범위, 전략은 모듈별 native FP16 계약 적용 |
| 일반 continuation 상태 저장 | 분석 dtype과 별도로 `double`/`torch.float64` |
| NNA | `inferencePrecision=32` 기본, 명시적 16/8; 실제 장치·모델 구현 검증 후 실행하며 64는 거부 |
| FP16 전략 | 명시적인 native `fp16_source`가 필요; 시장·계정·주문 계산을 전부 FP16으로 바꾸는 기능이 아님 |
| 누적 평가 통계 | `engine.py`의 별도 FP64 통계 경로 |

`enginePrecision`·`analysisPrecision`·`inferencePrecision`은 독립 선택이며 하위 그룹이 설정상 엔진 등급보다 크면 낮추고 안내합니다. 잘못된 엔진 선택(simulation 16, optimization 64)과 NN 64는 거부합니다. 기존 `precision=16`은 엔진 FP32+지표·전략 FP16 shorthand를 유지하며 새 후보 변환을 켜지 않습니다. 기존 `precision=32/64`도 허용된 실행 종류에서 기본 엔진·분석 등급을 함께 지정하고, 명시한 새 필드는 해당 기본값을 덮어씁니다. NN 기본값은 32입니다.

명시적인 탐색 `enginePrecision=16`은 별도 모드로, 원본 FP64 탐색 행렬을 보존하고 변동 실수 파라미터의 평가용 복사본만 FP16으로 변환합니다. 대상은 `ParameterSpec`에서 고정값이 없고 검색 구간이 있으며 `decimals>0`인 열입니다. 정수·고정 열, 0 이외의 half 정상 범위 밖 값(`abs(value)<2^-14` 또는 `>65504`), 변환 후 검색 경계를 벗어나는 값은 이 변환에서 제외합니다. 이 보호는 후보 변환 단계의 계약이며, 이후 지표·전략 자체가 선언한 FP16 연산 계약을 없애지 않습니다. 가격·수량·주문·잔고·증거금·배정비율·누적 통계는 FP64이며 이 모드가 FP64 탐색 설정을 허용하는 것은 아닙니다. 추가 FP16 배정비율 계산이나 FP16 계좌 계산은 수행하지 않습니다.

관리용 `OptimizationResult.best_parameters`는 원래 검색 격자의 값을 유지합니다. `best_evaluated_parameters`와 개선 기록의 `tradeParams`·`modelParams`는 실제 평가용 값을 사용하며, 저장 경로는 이를 `.tc`·`analysisParameters`로 내보냅니다. 예를 들어 원본 `0.3`은 안전 조건을 만족하면 `0.300048828125`로 평가되므로 재실행에도 후자를 전달해야 합니다. 관리용 값을 대신 사용하거나 다시 소수점 자릿수로 반올림하면 같은 평가를 재현하지 못할 수 있습니다.

계좌 엔진은 항상 FP64이며, 전략 FP32/16에서는 typed callback bridge가 판단용 입력·비금융 파라미터와 FP32 상태 연산을 사용합니다. FP16은 해당 모듈의 native half 연산을 FP32 carrier 안에서 수행하므로 모든 중간값을 half로 일괄 변환하지 않습니다. `AccountSnapshot`의 금융 필드와 `OrderIntent.quantity/price`는 callback 정밀도와 무관하게 double입니다. 판단용 가격 배열은 전략 carrier로 제공하지만 실제 체결 가격·금융 snapshot·주문 계산은 FP64를 유지합니다. 전략이 명시적으로 금융값을 자신의 저정밀 local 변수에 대입하는 수식을 자동으로 재작성하지는 않습니다. 전략 상태 저장 시 FP32 값을 정확히 넓혀 보존하며, 혼합 전략도 구성 callback에 이 경계를 적용합니다. 전략별로 서로 다른 정밀도를 고르는 입력은 없습니다.

입력 금융값은 `CUDAStrategy.protected_parameter_indices`와 `protected_feature_indices`로 선언합니다. 선언 슬롯만 compact FP64 buffer에 보관하고 `AccountSnapshot.financial_parameters`·`financial_analysis`로 전달하며, 공유 파라미터의 같은 선택을 중복 복제하지 않습니다. callback은 선언한 슬롯 순서로 이 pointer를 읽고, pointer가 없으면 원래 FP64 callback 입력을 사용합니다. 공개 momentum의 quantity 파라미터와 `order_batch`의 수량·가격·만료 입력은 이 경계를 사용합니다. 해당 파라미터는 엔진 16의 변동 후보 half 변환에서도 제외합니다. 새 금융 metadata는 account 인자를 받는 intent/orders 계약에 선언하며, 임의 사용자 callback의 내부 수식을 추정해 변경하지 않습니다. 원래부터 FP32로 저장된 외부 배열을 읽는 경우 이미 잃은 자릿수를 복구할 수는 없습니다.

재개 signature는 세 그룹을 모두 포함하므로 등급을 바꿔 같은 checkpoint를 이어 쓸 수 없습니다. 메모리 계획은 callback 가격 복사와 엔진·분석 carrier를 각각 반영합니다. 따라서 탐색 엔진 16이 계좌 메모리를 반으로 줄이거나 FP32 엔진보다 빠르다는 보장은 없습니다. GPU의 FP64 실행 지원과 예산도 필요합니다. 임의 `GPUSimulator.evaluate()` 호출은 후보 metadata 없이 이 모드를 켤 수 없으며, 검증된 `SimulationObjective`의 후보 준비 경로를 사용합니다. CPU 일반 엔진·지표는 기존 정밀도를 유지하고 새 두 필드의 선택은 거부하며 신경망 정밀도만 선택합니다.

선택 모듈에 별도의 입력·상태 정밀도 계약이 있으면 해당 공개 metadata와 지원 검증을 따릅니다. 전략 정밀도만 보고 모든 내부 계산 dtype을 같은 형식으로 바꾸지 않습니다.

일반 지표의 `analysisPrecision=16`은 전체 분석을 half로 계산하거나 출력 tensor를 half로 저장한다는 뜻이 아닙니다. 현재 적용 범위는 다음과 같으며, FP32/FP64 선택의 기존 수식·합산 순서·반올림은 유지합니다.

| 지표 영역 | 선택 16의 실제 계산·저장 |
|---|---|
| 일반 지표 15개(IVP·NNA 제외) | 모듈의 `FP16_SOURCE`가 누산·차이·가중곱·비교 등 실제 계산을 scaled native half 연산으로 연결. 입력·출력 tensor ABI는 FP32, continuation 상태 저장은 기존 FP64이며 시간·카운터·정수 제어는 별도 보호 |
| IVP | 분배 비율·감쇠 계수는 native half 변환. Gaussian 비율은 half 변환하고 그 제곱과 `-0.5` 곱은 native half 연산; 지수 함수 자체는 FP32이고 결과 계수는 half 변환. 거래량 profile 누적·가중 곱·평활 합산은 FP32, 가격 격자·metadata·경계 가격 계산은 FP64 |
| NNA | 신경망 연산은 독립 `inferencePrecision` 선택을 따르며 일반 지표의 16 선택만으로 half 신경망을 만들지 않음; score 출력 carrier는 FP32 |

분석 그룹 16의 일반 15지표는 계수 변환이나 최종 출력 cast만 수행하는 경로가 아닙니다. FP16 전용 `AnalysisHalf`의 산술·복합대입·비교 연산자가 `ah_*` helper를 호출하며, add/sub/mul과 비교는 PTX f16 명령을 사용합니다. 원본 모듈 수식과 32/64 소스는 유지하고, 완성 source에 16 선택의 모듈 hook만 적용합니다. 같은 정책을 전체 이력·serial continuation·병렬 stages·forming preview와 NNA 입력용 일반 분석에도 적용합니다. 탐색 엔진 16의 변동 실수 파라미터 변환과 신경망의 독립 추론 정밀도는 별도 정책입니다.

큰 거래량·가격과 작은 값이 half 포맷 범위 때문에 즉시 Inf나 0이 되지 않도록 유한한 산술 입력을 정확한 2의 거듭제곱으로 정규화합니다. add/sub/비교는 두 값의 공통 exponent, mul/div는 각 값의 exponent를 사용하며 half 주연산 후 FP32 범위로 scale을 복원합니다. 따라서 순수 IEEE-half 저장과는 다르고, half 유효숫자 수준의 연산 오차가 누적되거나 분기·부호·peak 선택을 바꿀 수 있습니다. half 전용 하드웨어 명령이 없는 div/sqrt/exp/log/tanh/pow는 half 유효값의 FP32 primitive와 연산별 half 반올림을 사용하며, 제곱은 native half 곱입니다. FP32 carrier 범위까지 넘는 결과 Inf는 명시적 오류로 알리고 임의 clamp나 유한값의 FP32 산술 대체를 하지 않습니다. warmup·결측 NaN은 기존 전파 규칙을 따릅니다.

`AnalysisHalf`의 저장 크기·정렬은 float와 같고 scalar load/store 자체는 재양자화하지 않습니다. 원본 시장·금융 FP64는 분석 계산과 분리하며, SWING의 시간 변수와 정수 loop/index/period/counter는 모듈이 선언한 기존 표현을 유지합니다. 시간 표시를 half로 줄이지 않습니다. 지표 tensor·lookback·preview workspace는 여전히 원소당 4바이트로 계획하므로 FP16 선택이 VRAM을 절반 사용하거나 항상 빨라진다는 뜻은 아닙니다. 32/64·IVP 계산과 신경망 연산은 이 wrapper로 바꾸지 않습니다.

분석 입력과 체결 입력은 별도로 보존합니다. GPU simulation과 optimization은 기본·명시 선택 모두에서 원본 OHLC·slippage depth를 FP64로 준비하고, 일반 분석의 선택 32/16에는 별도 FP32 시장 tensor를 사용합니다. 먼저 FP32로 줄인 가격을 다시 FP64로 넓혀 체결에 사용하지 않습니다. 같은 경계를 전체 이력, 최적화 이력 cache, streaming 및 장기 chunk 입력에 적용하며 예산에는 각 carrier와 금융 입력 buffer의 실제 바이트 크기를 반영합니다. 엔진 32의 `engineArithmetic`은 `FP32_PARAMETERS_FP64_ACCOUNTS`이며, 분석·전략 파라미터 선택을 계좌 연산 dtype으로 해석하지 않습니다.

`PreparedMarket.memory_plan`은 실제 시간봉별 행수와 carrier, 공유 원본/IVP buffer, 순차 symbol 준비의 임시 피크, 최종 feature stack, forming/NNA prefix와 cache·두 준비 workspace를 구분합니다. 모든 시간봉에 raw 행수를 반복해서 곱하거나 NNA가 있다는 이유로 입력 전체를 두 배로 계산하지 않습니다. generic/NNA indicator cache는 이 상주·작업 영역을 제외한 잔여 예산을 나눠 사용하며, 단일 필수 이력조차 맞지 않으면 CUDA 입력 할당 전에 거절합니다. 모델 가중치는 loader가 분석 한도에서 이미 차감하므로 별도 항목으로 표시하고 중복 차감하지 않습니다. NNA fixed/행당 workspace metadata와 bounded batch도 반영하며, metadata가 불완전한 사용자 모델은 `models_without_complete_memory_metadata`에 표시합니다. 이 경우 임의 사용자 forward의 추가 메모리를 정확히 예측했다는 뜻은 아닙니다.

사용자 `memoryLimitMiB` 설정과 기본 1GiB 전체 작업 한도는 사용하지 않습니다. 준비·평가 단계에서 해당 CUDA device의 실제 가용 메모리를 확인해 작업 예산과 동시 실행량을 정하며, 공개 시장 준비/streaming API의 전체 예산 기본값도 현재 가용량입니다. 내부적으로 전달되는 `max_bytes`는 이 예산에서 나눈 작업 영역이고, cache/workspace 분율·batch 크기·host 전송 상한은 별도로 유지합니다. 더 작은 사용자 고정 전체 한도를 임의로 강요하지 않으며, 필요한 상주·임시 공간이 실제 가용량에 맞지 않으면 명시적으로 거절합니다.

Research는 CPU 모델을 CPU에, GPU 모델을 CUDA에 직접 생성하며 프로세스 공통 모델 cache를 사용하지 않습니다. 엔진 FP64도 신경망은 기본 FP32이고, FP16/8은 별도 명시 선택입니다. 지원하지 않는 장치·모델은 조용히 다른 정밀도로 실행하지 않고 오류를 반환합니다. v1은 원래 6열 interval 입력, v2는 기존 interval/combined 입력 규약을 사용하며 v1에 임의 입력 metadata나 combined scope를 추가하지 않습니다. Live의 추론 경로는 변경하지 않습니다.

CPU는 NN FP16/FP32만 선택하며 FP8은 입력 경계에서도 거부합니다. GPU FP8은 CUDA capability 8.9 이상과 실제 `torch._scaled_mm`를 요구하고, MLP·CNN·RNN 각각의 모델 probe가 성공해야 합니다. 저장된 FP32 가중치는 변경하지 않고 E4M3 가중치와 행별 활성값 scaling으로 native FP8 곱·FP32 누적을 수행합니다. CNN은 padding/unfold+GEMM, RNN은 최대 32시점의 입력 투영과 순차 recurrent GEMM을 사용하며 bias·활성화·pooling은 FP32입니다. FP8 가중치 padding과 생성 중 FP32 변환 공간, 배치 scratch도 예산에 포함합니다. 현재 RTX 3080 Ti(capability 8.6)에서는 명시적 거부가 올바른 결과이며, 이 장치로 FP8 실행 정합성·속도를 검증했다고 해석하면 안 됩니다.

GPU 대화형 입력은 엔진·지표/전략·NN 세 선택만 묻고, 기존 JSON `precision` shorthand는 유지합니다. CLI 확인에는 요청값·최종 선택·하향 사유를 매번 표시하며 하향 안내는 warning 필터와 별도로 출력합니다. `test_gpu_analysis`는 원래 CPU FP32와 현재 CPU FP32, 원래 GPU 방식과 현재 GPU 방식을 각각 정확 비교하고 CPU/GPU 사이의 실제 NN prediction·score 차이도 그대로 기록합니다. 대형 시험의 `ATM_RESEARCH_NNA_STAGES=confirm`은 입력·정규화·추론·점수의 동기화된 진단 시간을 추가하며 일반 성능 실행 시간과 구분합니다. 실제 점수 불일치에 대한 기존 정확 단언을 느슨하게 바꾸지 않습니다.

다음은 job/시뮬레이션 입력의 정밀도 필드 예시입니다. 나머지 필수 시장·전략 설정은 기존 입력 규격을 따릅니다. Python 평가 API에서는 각각 `engine_precision`·`analysis_precision`·`inference_precision`을 사용합니다.

| 실행·입력 예시 | 적용되는 엔진 / 지표·전략 / NN | 실제 엔진 수치 경계 |
|---|---|---|
| GPU simulation `{ "enginePrecision": 64, "analysisPrecision": 32, "inferencePrecision": 16 }` | 64 / 32 / 16 | FP64 체결·계좌 + FP32 callback + 지원되는 FP16 NN |
| GPU simulation `{ "enginePrecision": 32, "analysisPrecision": 64, "inferencePrecision": 32 }` | 32 / 32 / 32, 분석 하향 안내 | FP32 판단·파라미터, FP64 체결·계좌·통계 |
| optimization `{ "enginePrecision": 16, "analysisPrecision": 32, "inferencePrecision": 32 }` | 16 / 16 / 16, 두 하향 안내 | 후보만 선택적 FP16 변환, 체결·계좌 FP64 |
| optimization `{ "precision": 16 }` | 32 / 16 / 32 | 기존 shorthand; 체결·계좌 FP64, 새 후보 변환 없음 |
| GPU simulation `{ "enginePrecision": 64, "analysisPrecision": 16, "inferencePrecision": 8 }` | 64 / 16 / 8 | 실제 FP8 장치·모델 지원 확인이 추가로 필요 |

현재 신규 경계 회귀 3건은 실행 담당자의 통과 보고를 확인했습니다. `test_gpu_simulation`의 설정 상한·legacy 호환 검사와 FP32 callback 상태/FP64 체결 가격·수량/재개 등급 변경 거부 검사, `test_parameter_optimizer`의 후보 원본 보존·실제 평가값 기록·GPU64+전략16 재평가 점수 일치 검사입니다. 이 사례에는 실제 NN forward가 없으므로 NN 16/8 추론 성공을 뜻하지 않습니다. 전체 기존 두 모듈 회귀, 모든 등록·혼합 전략과 세 정밀도 조합의 실데이터 검증, 실제 FP8 장치의 추론 및 성능·peak 메모리 수치는 이 3건으로 확인하지 않았습니다. 위 표는 해석 규칙이며 성능 실측표가 아닙니다.

### CUDA 실행

`compile_kernel(source, name, device=...)`는 현재 프로세스·CUDA device의 컴파일 결과를 재사용합니다. 공개 kernel 진입점은 `extern "C" __global__`로 선언합니다. 전략 함수는 평가 kernel에 삽입되는 `__device__` 함수이므로 별도 규약을 따릅니다.

동일 원문 소스의 여러 entry는 컴파일된 모듈을 공유합니다. 병렬 구현이 있는 지표의 첫 완료 batch가 128봉 이상이고 기존 메모리·인덱스 한도에 맞으면, 실제로 필요한 serial·parallel 소스 두 개를 `compile_pair()`로 준비합니다. NVRTC 12.3 이상이고 서로 다른 두 소스가 모두 미컴파일 상태일 때만 최대 두 worker를 사용하며, 모두 종료한 뒤 기존 ABI 검증·모듈 등록을 진행합니다. 구버전·버전 미상·캐시 적중은 순차 경로를 유지합니다. 작은 batch와 forming preview에는 이 사전 준비를 적용하지 않으며, 별도 디스크 캐시나 수치 옵션 변경도 추가하지 않습니다.

호출 인자는 contiguous CUDA tensor 또는 C++ 형식과 크기가 일치하는 `ctypes` scalar의 tuple이어야 합니다. 모든 tensor의 device가 kernel device와 같아야 합니다. 런타임은 인자 수·바이트 크기·contiguity를 확인하지만, 잘못 지정한 tensor dtype의 의미까지 자동 변환하지는 않습니다.

컴파일 옵션은 C++14, `--fmad=false`, `--prec-div=true`, `--prec-sqrt=true`, `--ftz=false`입니다. fast-math, 합산 순서 변경, atomic reduction 등으로 기존 반올림·점화식의 결과를 바꾸면 안 됩니다. 독립 항을 병렬 계산하더라도 상태 의존 연산의 순서는 유지합니다.

실행은 PyTorch의 현재 CUDA stream을 사용하며 비동기입니다. 다른 stream이 만든 입력은 의존 event를 기다리고 allocator의 수명 추적을 유지해야 합니다. `record_stream()`은 대기 event를 대신하지 않습니다. 컴파일한 kernel handle을 fork된 다른 프로세스에서 재사용하면 안 됩니다.

## 3. 일반 분석 모듈

### 파일과 metadata

위치는 `sys/data/common/market-analysis/<package>/`입니다. 기존 CPU 분석을 기준 구현으로 유지하고, GPU 측에는 보통 `gpu.py`, `analysis.cu`, 선택적인 `simulation_parallel.cu`를 둡니다. 기존 CPU 모듈 등록은 별도이며 `gpu.py`가 대신하지 않습니다.

| 선언 | 의미 |
|---|---|
| `CODE` | 지표 코드; 검색된 모듈 사이에서 중복되면 오류 |
| `FIELDS` | 출력 field 이름과 CUDA field 축의 순서 |
| `REQUIRED` | 필요한 계산용 시장 table 이름 tuple |
| `STATE` | legacy source adapter가 복원·저장할 CUDA 지역 변수명/식 |
| `STATE_SIZE` | continuation의 double 상태 슬롯 수 |
| `MOVING_AVERAGE` | 기존 공통 MA adapter 사용 여부 |
| `lookback(parameters)` | chunk 사이에 보존할 raw/output 행 수 |
| `PARALLEL` | 병렬 stages metadata; 미사용 시 `None`으로 선언 |
| `SOURCE_REPLACEMENTS` | legacy continuation adapter의 명시적인 source 치환 tuple |
| `PREVIEW_FIELDS` | 기존 preview adapter의 field별 반복 수 |
| `FP16_SOURCE(source, *, kind)` | 선택 16의 실제 산술 source hook; kind는 scalar/continuation/parallel/preview이며 시간·카운터 보호를 모듈이 선언 |

loader는 `PACKAGE`와 `PATH`를 등록된 실제 디렉터리로 설정합니다. 이를 사용하는 source builder는 함수가 호출될 때 `PATH`를 읽도록 작성합니다. import 시점에 CUDA를 초기화하거나 kernel을 미리 실행하지 않습니다. 검색 대상은 고정된 로컬 디렉터리이며 symlink/path escape는 거부됩니다. JSON에서 Python 함수나 임의 소스 경로를 받는 방식은 지원 계약이 아닙니다.

FP16 hook은 기존 source 조립과 정확 anchor 치환이 끝난 뒤 호출합니다. 공통 `analysis_fp16_sources.fp16_source()`는 4바이트 `real` wrapper와 모듈의 보호 변수 선언을 적용하고, `analysis_fp16.apply_fp16_source()`가 그 뒤 공통 산술 helper 정의를 앞에 붙입니다. helper 본문을 다시 변환하거나 원본 수식을 공개 공통 코드에 복사하지 않습니다. hook이 없는 모듈은 16 실행을 명시적으로 거절합니다.

공개 SMA의 metadata 발췌는 다음과 같습니다. 별도 디렉터리에 같은 `CODE='SMA'`를 중복 등록하는 예제가 아닙니다.

```python
CODE = 'SMA'
FIELDS = ('SMA',)
REQUIRED = ('kline',)
STATE = ()
MOVING_AVERAGE = True
STATE_SIZE = 6
SOURCE_REPLACEMENTS = ()
PREVIEW_FIELDS = 1

def lookback(parameters):
    return parameters.get('nSamples', 2) + 1

PARALLEL = {
    'source': 'simulation_parallel.cu', 'scratch': 3,
    'stages': ('parallel_prepare', 'parallel_recurrence', 'parallel_finalize'),
    'launches': ('bars', 'serial', 'bars'),
}

def build_parallel_source():
    from research.core.simulation.gpu.parallel_sources import build_moving_average_source
    return build_moving_average_source(CODE, PATH / PARALLEL['source'])
```

### 파라미터와 전체 이력 kernel

새 모듈은 `pack_parameters(values, precisions)`를 정의할 수 있습니다. 반환값은 `(hashable_cache_key, packed_numeric_values)`입니다. `AnalysisCache`가 `analysisCode`·`lineIndex`를 제거하고 복사한 파라미터와 precision dict를 전달합니다. 모듈은 허용 key, 숫자 형식, 범위, 파라미터 간 제약을 검증하고 deterministic key·packing 순서를 보장해야 합니다. 기존 모듈은 callback이 없으면 기존 validator를 사용합니다.

`AnalysisCache`의 canonical 진입점은 다음 ABI이며 현재 호출 크기는 `grid=1, block=32`입니다.

```cpp
extern "C" __global__ void generate_analysis(
    const real *k, const real *d, const real *a, const real *m,
    real *out, int N, int KS, int DS, int AS, int MS, const real *p);
```

`KS/DS/AS/MS`는 각 입력의 실제 행 stride입니다. 필요 없는 입력은 빈 tensor와 stride 0이 전달됩니다. 이를 역참조하면 안 됩니다. `out[field*N+i]`와 `FIELDS[field]`가 일치해야 합니다. `analysis.cu`에는 cache가 덧붙이는 `_HEADER`와 중복되는 typedef/helper를 넣지 않도록 주의합니다.

cache 입력은 수명 중 불변입니다. 입력 tensor를 수정하면 version 검증에서 거부됩니다. cache key에는 interval·지표·정규화된 파라미터가 포함되며, 후보의 scoring 기간을 넣어 동일 이력을 불필요하게 다시 계산하면 안 됩니다.

`FeatureSpec.linearized`의 기본값은 `False`로, 생성된 지표 필드를 그대로 읽습니다. `True`는 CPU `linearize()`의 결측 표시가 필요한 소비자용이며, 모듈의 선택적 `LINEARIZED_VALIDITY`가 선언한 의존 field 중 NaN이 있으면 해당 출력만 NaN으로 가립니다. 생성 결과·점화식 state는 수정하지 않고, 일반 NNA의 raw 분석 입력도 그대로 유지합니다. TEF 열 자동 바인딩은 이 값을 켜며, 직접 등록하는 feature는 소비 규약에 맞춰 선택합니다. 완성 출력 cache와 higher-interval 유지 값의 key에도 이 구분을 포함합니다.

### standalone continuation과 상태

새 점화식이 기존 source adapter의 형태와 다르면 `build_continuation_source()`를 제공합니다. 이 함수는 완전한 CUDA body를 반환하며 다음 serial continuation ABI를 구현합니다.

```cpp
extern "C" __global__ void generate_analysis(
    const real *k, const real *d, const real *a, const real *m,
    real *out, int N, int KS, int DS, int AS, int MS, const real *p,
    double *state, int start, int offset);
```

런타임이 앞에 붙이는 것은 선택한 `real` typedef입니다. `INPUTS` macro나 공통 helper가 필요하면 builder가 직접 정의하거나 적절한 공통 header를 포함한 문자열을 반환해야 합니다. `build_continuation_source()`는 전체 이력 `AnalysisCache`의 `analysis.cu`를 자동으로 대체하지 않습니다.

- `[0, start)`에는 보존한 과거 raw/output이 있고, 새 계산은 `[start, N)`입니다.
- 지역 index `i`의 전역 위치는 `i+offset`입니다. warmup 판단과 이전 행 참조를 구분합니다.
- 최초 호출의 state는 미초기화 tensor입니다. 초기 상태를 직접 설정하고, 최초 호출에서 기존 state를 읽지 않아야 합니다.
- `commit=False`는 복사한 state로 계산하며 기존 state·tail·processed를 변경하면 안 됩니다.
- `lookback()`은 raw 참조뿐 아니라 이전 출력 참조도 충족해야 합니다. 과소 보존은 chunk 경계 오류이고, 과대 보존은 메모리 비용입니다.
- parameter/precision/device가 달라지면 별도 engine을 사용합니다. 서로 다른 후보에 동일 mutable state를 공유하면 안 됩니다.

### 병렬 stages와 forming preview

`PARALLEL`을 선언하면 현재 새 행 수가 128 미만인 작은 호출은 serial kernel을 사용합니다. 병렬 소스가 준비되지 않은 경우에도 serial CUDA 경로가 기준이며 CPU 계산으로 대체하지 않습니다.

- `scratch`: `real[scratch_rows, N]`의 행 수. 정수, packed parameter index를 뜻하는 문자열, 또는 `scratch(parameters)` callback을 사용할 수 있습니다.
- `stages`: 실행할 kernel 이름 tuple. 각 kernel은 continuation ABI 뒤에 `real *scratch`를 추가합니다.
- `launches`: stage별 launch 이름 tuple 또는 `launches(total, count)` callback입니다. callback은 `(grid, block)` 쌍들을 반환하며 stage 수와 같아야 합니다.
- 고정 launch 이름은 `bars`, `allbars`, `fields`, `serial`, `four`, `ten`입니다. `bars`는 새 행 수, `allbars`는 보존 행을 포함한 수를 사용합니다. `fields`는 현재 4개 field에 맞춘 고정식이므로 새 field 수에 임의로 재사용하지 않습니다.
- 새 모듈은 `build_parallel_source()`로 완전한 CUDA body를 제공하면 중앙 source 치환 분기 없이 등록할 수 있습니다. 파일 없이 builder만 사용할 때는 `source` key를 생략하거나 `None`으로 둡니다. `source`를 명시하면 그 파일의 존재 여부가 병렬 경로 사용 판단에 적용됩니다.

forming prefix 집계는 앞선 raw 행을 원래 순서로 처리합니다. 전체 출력이 예산에 맞지 않으면 가능한 경우 그룹별 bounded tile을 사용합니다. tile도 해당 candle의 이전 prefix부터 같은 순서로 계산하고 요청 범위만 출력합니다. preview들을 병렬 처리하더라도 candle의 실제 완료 시점에 상태를 한 번만 commit합니다.

선택적인 `build_preview_source()`는 다음 `preview_batch` ABI의 완전한 body를 반환합니다.

```cpp
extern "C" __global__ void preview_batch(
    const real *k, const real *d, const real *a, const real *m,
    real *out, int N, int KS, int DS, int AS, int MS, const real *p,
    double *state, int start, int offset, int count);
```

이때 입력 배치는 `[preview, N, input_columns]`, 출력은 `[preview, field, N]`, state는 `[preview, STATE_SIZE]`입니다. 각 preview는 같은 committed history와 자기 현재 봉 하나만 사용해야 합니다. custom continuation에 preview builder가 없으면 `advance(commit=False)`를 이용하는 독립 serial preview가 사용됩니다. 임의 source 치환으로 새 모듈의 CUDA 본문을 추측하지 않습니다.

## 4. 종합분석 모듈과 NNA

### GPU callback 등록과 예제

종합분석의 GPU 등록은 분석 디렉터리의 `gpu.py`에 `GPU_COMBINED = (CombinedSpec(...),)`를 선언하는 방식입니다. 일반 지표의 `CODE` metadata와 함께 둘 수도 있고 GPU 종합분석 등록만 둘 수도 있습니다. CPU 종합분석 모듈의 기존 등록과 설정 검증을 자동으로 생성하지는 않습니다.

다음은 기존 SMA 결과를 그대로 전달하는 GPU 측 연결 예시이며 새 제품 지표 구현이 아닙니다. 사용하는 CPU 종합분석 유형도 기존 시스템에 등록되어 있어야 합니다.

```python
from common import constants
from research.core.simulation.gpu.strategy_registry import CombinedSpec

def generate_gpu(timestamp, dataRaw, dataAggregated, dataCombined):
    history = dataAggregated[constants.KLINE_INTERVAL_ID_3m]['SMA_0']
    latest = next(reversed(history.values()))
    return {'SMA': latest['SMA'].clone()}

GPU_COMBINED = (CombinedSpec('SMAView', ('SMA',), generate_gpu),)
```

해당 설정의 형태는 다음과 같습니다. `VIEW_0`는 설정 인스턴스 코드, `SMAView`는 등록된 유형, `SMA_0`는 해당 interval의 활성 일반 분석 코드입니다.

```python
{
    'VIEW_0': {
        'analysisType': 'SMAView',
        'minInterval': 90,
        'dependencies': [
            {'source': 'analysis', 'target': 'SMA_0',
             'intervalID': constants.KLINE_INTERVAL_ID_3m, 'referenceLength': 1}
        ],
        'params': {}
    }
}
# 전략 입력 선언:
# FeatureSpec('context_sma', 0, 'combined', 'SMA', 'VIEW_0')
```

callback은 `timestamp`, `dataRaw`, `dataAggregated`, `dataCombined`와 설정의 `params`를 keyword 인자로 받습니다. raw/aggregated 시장 행은 CPU와 같은 정수 열 index로, analysis 행은 field 문자열로 읽는 `GPURow`입니다. combined 결과 행은 field별 dict입니다. 입력 history·행·tensor를 수정하지 않습니다.

반환값은 `CombinedSpec.fields`와 정확히 같은 key 집합의 dict입니다. 값은 선택한 분석 dtype의 CUDA scalar tensor 또는 `None`이어야 합니다. NaN scalar는 현재 wrapper에서 `None`으로 바뀝니다. Python 숫자를 반환하여 CPU 계산 결과를 끼워 넣는 계약은 지원하지 않습니다.

### 스케줄·상태·제한

`CombinedStreamingAnalysis`는 공통 `CombinedAnalysis` scheduler를 사용합니다. 준비된 dependency history, 변경 감지, dirty/ready 상태, 실행 순서, 초 단위 `minInterval`, 다음 시장 갱신 이전의 pending deadline을 유지합니다. 매 raw 봉마다 무조건 실행하거나 `timestamp % minInterval`로 대체하면 의미가 달라집니다.

계산 데이터·지표·callback·모델 추론은 CUDA를 사용하지만 스케줄 결정은 host에 남습니다. dependency가 있는 callback을 임의로 묶어 재정렬하지 않습니다. callback 결과의 결측 여부와 dependency 유효성 판단에 필요한 동기화가 완전히 없어지는 구조는 아닙니다.

인접 관측의 equality flags는 가능한 경우 chunk 단위로 모읍니다. 캐시는 측정한 정확한 관측 쌍에만 적용하며 tensor identity/version이 바뀌면 기존 비교로 돌아갑니다. 비연속 비교와 inference tensor에는 같은 가정을 강제하지 않습니다. 값이 같다는 이유로 서로 다른 candle opening의 관측 tensor를 공유하지 않습니다.

순환 dependency와 미등록 GPU callback은 명시적 오류입니다. 일반 종합분석 및 combined NNA가 다른 combined NNA를 다시 dependency로 참조하는 것은 현재 지원하지 않습니다. callback 내부의 상태를 module 전역 변수에 두면 심볼·실행 간 격리가 깨지므로 피해야 합니다.

### NNA

저장 모델은 version 2 입력 metadata와 CUDA 추론을 제공해야 합니다. `getInputs()`의 source/target/field/interval/normalization 순서를 유지하며 모델 weight, normalization, score 곡선을 성능 실험 때문에 바꾸면 안 됩니다.

일반 `StreamingNNA`는 raw·aggregated·analysis 입력을 지원합니다. higher interval에서는 완료된 이전 관측들과 현재 forming 관측을 구분하며 미래 candle 값을 읽지 않습니다. raw clock은 canonical timestamps를 사용하고 higher clock은 실제 candle group별로 계산합니다. 전체 이력의 일반 지표 입력 window도 지원되는 경우 독립 forming preview와 bounded tile로 준비합니다. 지원하지 않는 형태나 준비 예산에 맞지 않는 경우에는 기존 인과적인 prefix 계산을 유지합니다.

종합 NNA는 `analysisScope='combined'`, `getNKlines()`, `getMinInterval()` 및 지원되는 입력 metadata가 필요합니다. 일반 NNA의 `_dependencies()`가 combined 결과를 직접 읽는 경로는 지원하지 않으며, combined 설정·scheduler를 통해 연결합니다. 종합 NNA의 raw/aggregated 필드는 현재 계산용 table 열 범위 내에 있어야 합니다.

최적화의 일반 NNA는 모델이 실제로 읽는 일반 분석 설정과 모델 identity/version을 예측 cache key에 포함합니다. 무관한 지표 설정은 같은 NNA 이력을 무효화하지 않습니다. alpha/beta만 바뀌면 가능한 경우 예측·유효성 mask를 재사용하고 기존 score kernel만 다시 실행합니다. 모델 입력 순서·normalization·추론 batch와 score 식은 바꾸지 않습니다. 종합 NNA의 재사용은 아래 순수성 계약을 추가로 따릅니다.

### 최적화에서 종합분석 재사용을 허용하는 조건

`MarketAnalysisBuilder`는 원본 시장 이력이 불변인 같은 준비 context 안에서 완료된 종합분석 이력을 재사용합니다. key에는 심볼, 요청 field, 해당 설정과 전이 의존성, 실제로 참조하는 일반 지표 설정, callback 또는 모델의 identity/version이 포함됩니다. 의존 대상이 아닌 일반 지표나 다른 종합분석만 바뀌어도 모든 callback·NNA를 다시 계산하는 방식은 아닙니다.

사용자 callback은 함수에 다음 속성을 명시한 경우에만 이 재사용에 참여합니다. 위 공개 SMA 전달 예제도 같은 계약을 만족하는 경우에만 해당 속성을 추가합니다.

```python
generate_gpu.optimization_cache_safe = True
```

이 선언은 고정된 선언 입력과 설정에 대해 결과가 같고 부수효과가 없다는 보장입니다. 전역 counter, 시간, 난수, 외부 파일·서비스, 입력 tensor 변경 또는 선언하지 않은 mutable 상태에 결과가 의존하는 callback에 지정하면 안 됩니다. cache hit에서는 callback 자체가 호출되지 않을 수 있습니다. 선언하지 않은 상태를 변경해야 하는 경우 소유자가 hashable `optimization_cache_version`도 변경해야 하며, 단순한 성능 옵션으로 marker를 붙이면 안 됩니다.

기존 평가 전용 저장 모델은 weight version을 추적할 수 있고 임의 forward 교체·hook 등이 없는 경우에 사용합니다. 사용자 모델은 같은 `optimization_cache_safe=True` 계약에 명시적으로 동의해야 합니다. 추적할 수 없는 inference tensor의 `_version`을 임의로 읽지 않으며, 안전성을 확인할 수 없는 모델과 활성 callback은 기존 fresh scheduler 경로를 유지합니다. 일반 NNA의 기존 모델별 예측 재사용 계약과 이 추가 종합분석 허용 조건은 구분합니다.

동일 조건의 완성 feature 이력은 scheduler 재실행 없이 사용할 수 있습니다. 일부 설정이 바뀌면 새 scheduler를 만들고, 조건이 같은 callback의 완료 출력과 종합 NNA의 예측을 재사용할 수 있습니다. NNA alpha/beta가 바뀌면 기존 score를 다시 계산합니다. 서로 다른 설정 code가 같은 producer 유형을 쓰더라도 namespace는 분리합니다. dirty/ready·deadline·mutable history는 그룹 간 공유하지 않습니다. cache 용량에 들어가지 않는 항목이나 미기록 timestamp는 기존 계산을 실행하며, 누락된 결과를 추정하여 채우지 않습니다.

## 5. 거래 전략 모듈

경로는 `sys/data/common/trading_strategies/<strategy>/gpu.py`이며 `GPU_STRATEGY`가 `StrategySpec`을 가리켜야 합니다. factory는 `CUDAStrategy`를 반환합니다. parameter/feature 수, parameter 이름의 순서, feature 이름의 유일성, contract가 모두 일치해야 합니다.

공개 예제의 등록 형태는 다음과 같습니다.

```python
from research.core.simulation.gpu.strategy_registry import FeatureSpec, StrategySpec
from research.core.simulation.gpu.strategies import momentum_strategy

def build(project_path):
    return momentum_strategy()

GPU_STRATEGY = StrategySpec(
    'example_momentum', build, ('threshold', 'quantity'),
    (FeatureSpec('timestamp', 0, 'timestamp', 0, closed=False),),
)
```

`FeatureSpec`은 name, interval, source, field, analysis, parameters, closed를 선언합니다. 지표는 `source='indicator'`, 종합 결과는 `source='combined'`를 사용합니다. indicator 설정이 여러 개이면 `analysisCode`로 대상을 명시해야 하며 임의의 첫 설정을 선택하면 안 됩니다. `closed=False`는 현재 forming 봉을 포함합니다.

| contract | CUDA 함수 | 출력 의미 |
|---|---|---|
| `target` | `strategy_step(...)` | direction과 target exposure |
| `intent` | `strategy_intent(..., const AccountSnapshot*, OrderIntent*)` | 현재 봉의 단일 주문 의도 |
| `orders` | `strategy_orders(..., const AccountSnapshot*, OrderIntent*, int*)` | persistent handler 배치; `max_handlers`는 1~32 |

정확한 함수 원형은 공개 `strategies.py`를 기준으로 작성합니다. 가격 index는 `((symbol*bars+t)*4+ohlc)`, 분석 index는 `((symbol*bars+t)*features+feature)`입니다. 파라미터 순서는 `StrategySpec.parameter_names`와 같아야 합니다. state는 후보·심볼별로 격리되며 이전 bar의 상태에 의존하는 실행은 시간 순서를 지켜야 합니다.

`AccountSnapshot`은 읽기 전용이고 계정 wallet은 심볼 간 공유될 수 있습니다. `orders`의 expiration은 절대 epoch seconds인 int64 timestamp 계약을 따릅니다. 금액·수량 sizing, 주문 수명, 반대 방향 처리, 같은 봉 체결 규칙을 바꾸어 처리량을 높이면 안 됩니다.

`intent`의 주문 형식을 명시하지 않으면 선택한 심볼 설정을 상속합니다. LIMIT/ADAPTIVE 설정 또는 부분체결 옵션을 사용하는 intent는 persistent orders 경로로 연결됩니다. 기본 MARKET 경로는 유지하며, 공개 `example_momentum`에서도 LIMIT/ADAPTIVE 설정을 MARKET으로 조용히 바꾸지 않습니다.

`independent_targets=True`는 단순한 성능 옵션이 아닙니다. 해당 전략이 자기 심볼 입력·자기 상태·이전 direction/target에만 의존하고 계정·전역 부수효과가 없다는 명시적 보장입니다. 계정 상태를 읽는 일반 전략에 임의로 켜면 안 됩니다. FP16을 제공하려면 검증한 명시적 `fp16_source`와 필요한 parameter 제약도 선언해야 합니다.

### 부분체결과 ENTRY 배분 예약

simulation·최적화 job의 `partialLimitFills`는 기본 OFF이며 boolean만 허용합니다. ON에서는 현재 실행 봉의 반대 taker 수량으로 LIMIT 체결량을 제한합니다. BUY 용량은 전체 base volume에서 taker-buy volume을 뺀 값, SELL 용량은 taker-buy volume입니다. 같은 심볼·봉·방향에서 이미 사용한 수량을 다시 소비하지 않습니다. MARKET과 기존 강제 종료의 체결 규칙은 유지합니다.

시장 입력은 원본 kline의 volume·taker-buy volume·source를 FP64 `[symbols,bars,3]`으로 전달합니다. 로컬 배열 job은 명시적인 `data.liquidity`가 필요합니다. timestamp/심볼 정렬이나 원천 metadata를 생략해 유동성을 추정하지 않습니다. 기존 exports만으로는 source 정보가 부족하므로 이 옵션을 명시적으로 거절합니다. 유효하지 않은 거래량·원천 행은 기존 simulator의 실행 가능 유동성 규칙을 따릅니다.

`target`은 기존 한 봉 주문 수명을 유지하고, persistent `orders`는 미체결 잔량과 해당 주문의 취소·교체·만료 규칙을 유지합니다. 부분체결이 켜졌다고 다른 contract의 주문 수명을 바꾸지 않습니다. 기존 target ENTRY의 배분 예약은 주문 생성 시점에 반영되므로 LIMIT가 닿지 않거나 이번 봉의 부분체결 용량이 없어도 뒤의 심볼이 그 배분을 다시 사용하면 안 됩니다. 예약과 해제 시점은 기존 CPU 계정 갱신 규칙에 맞추며 체결 성공 시점으로 미루지 않습니다.

### 공개 전략의 입력과 확장

새 공개 전략은 위 디렉터리에 `gpu.py`와 필요한 개별 CUDA 파일을 두고 `GPU_STRATEGY`로 등록합니다. CPU 기준 의미를 먼저 확정하고 feature·parameter 순서, 계약, 상태 슬롯, 지원 정밀도를 명시합니다. 중앙 평가 kernel에 전략 이름 분기를 추가하는 방식으로 수식이나 주문 규칙을 바꾸지 않습니다.

공개 `target`의 외부 direction/exposure는 기록된 입력을 명시적으로 공급해야 합니다. standalone simulation은 심볼별 trade configuration의 `gpuInputs={symbol, analysis, timestamps}`에 프로젝트 상대 `.npy` 경로를 사용합니다. 절대 UTC 분봉 격자·심볼·열 순서와 유한값을 검증하며, 입력이 없을 때 임의 신호를 만들지 않습니다. 공개 `sma`는 명시적인 정수 `nSamples`로 실제 SMA를 계산하며 단순한 외부 target 입력으로 대체하지 않습니다.

`StrategySpec.tef_function_type`은 기존 positional 설정과 호환되는 전략의 저장 metadata입니다. 선언한 전략은 `parameter_names` 순서대로 값을 저장하고 기존 `.tc`의 함수 유형·파라미터 형식으로 변환합니다. 일반 공개 전략은 `strategyType`/`strategyParams`를 유지합니다. 분석 export를 쓰는 해당 등록 전략의 열 이름은 `FeatureSpec.name` 선언을 따르므로 CPU export key와 CUDA field 이름이 다르면 명확히 구분합니다.

### 한 시뮬레이터의 종목별 전략·분석 설정

standalone `Simulation`은 같은 계좌 안에서 종목별로 다른 등록 전략과 분석 파라미터를 사용할 수 있습니다. 기존 전체 simulation 설정에서 각 `positions[symbol]`의 `tradeConfigurationCode`와 `currencyAnalysisConfigurationCode`를 해당 설정 이름에 연결합니다. 예를 들면 다음과 같습니다.

| 종목 | `tradeConfigurationCode` | 해당 거래 설정 | `currencyAnalysisConfigurationCode` |
|---|---|---|---|
| BTCUSDT | `MOM_BTC` | `strategyType='example_momentum'`, 해당 `strategyParams` | `ANALYSIS_BTC` |
| ETHUSDT | `TEF_ETH` | `strategyType='tef'`, `teff_functionType='MMACDDEFAULT'`, 원래 descriptor 순서의 `teff_functionParams` | `ANALYSIS_ETH` |

`tradeConfigurations`에 두 거래 설정을, `currencyAnalysisConfigurations`에 두 분석 설정을 각각 정의합니다. 같은 전략을 여러 종목에 적용하면서 `nSamples` 등 분석 파라미터만 다르게 설정해도 됩니다. 각 전략이 요청한 interval·analysisCode가 해당 종목의 분석 설정에서 명확하게 활성화되어 있어야 합니다. CPU 원본 Simulation은 빈 분석 설정을 허용하지 않으므로 CPU 대조에도 유효한 분석 설정을 제공합니다.

계좌는 공통 quote asset 하나를 사용하며 `positions`의 `assumedRatio` 합은 1이어야 합니다. 시장 timestamp와 종목 순서를 유지하고, 구간 재개 중에 전략·파라미터·분석 설정과 세 정밀도 그룹을 바꾸면 안 됩니다. 지표·전략 FP16에서는 모든 선택 전략에 명시적 구현이 필요합니다. 종목별 상태와 입력 순서를 유지한 채 실제 등록 callback을 호출하고, TARGET의 기존 처리 순서와 persistent 주문의 수명을 각각 보존합니다. 분석 폭이나 엔진·전략 carrier가 다른 혼합은 원래 callback 폭·계산 타입을 위한 별도 GPU 입력 공간이 필요하므로 메모리 예산 검증도 적용됩니다.

`target`은 종목별 외부 입력을 반드시 제공하고 `sma`는 각 종목의 명시적 `nSamples`를 사용합니다. 두 전략은 종합분석 설정을 소비하지 않습니다. interval NNA 모델은 `analysisScope='interval'`이고 분석 입력의 intervalID가 NNA 설정 interval과 같아야 하며, `combined` scope 모델은 종합분석에 설정합니다. CPU 대조는 실제 CPU 구현이 설치된 전략에 한합니다.

최적화 job은 기존 `strategy: "등록명"`과 함께 `strategy: {"BTCUSDT": "sma", "ETHUSDT": "example_momentum"}`을 지원합니다. mapping은 `symbols`의 모든 종목을 정확히 지정하고, 실행 순서는 `symbols` 순서입니다. 실제 등록 callback을 한 계좌에서 실행하며 각 종목의 `parameter_names` 순서로 탐색값을 전달합니다. `scope: "shared"`인 전략 파라미터는 해당 이름을 선언한 전략에만 적용하고, 종목 scope를 쓰면 그 이름을 사용하는 모든 종목을 지정해야 합니다. 분석 파라미터는 필요한 종목만 scope로 지정할 수 있습니다.

`data.market.analysisSettingsBySymbol`과 `combinedSettingsBySymbol`은 지정 종목의 기본 `analysisSettings`/`combinedSettings`를 전체 대체합니다. 지표 검색 이름은 기존 `interval.analysisCode.parameter` 형식을 유지합니다. SMA는 해당 종목의 정수 `nSamples` 분석 탐색값을 사용합니다. TARGET은 `market.externalInputs[symbol]`에 기존 `gpuInputs`와 같은 `{symbol, analysis, timestamps}`의 프로젝트 상대 `.npy` 경로를 명시해야 하며, 전체 분봉 timestamp가 시장 범위와 정확히 일치해야 합니다. 고정 export는 각 종목의 실제 등록 feature 열 순서를 사용하며 지표 재탐색에는 원본 market 입력이 필요합니다. 혼합 local 배열은 `[symbol, bar, max_feature_count]`이고 각 종목의 원래 feature를 앞쪽에 둡니다. SMA가 포함되면 `data.kline` 원본 배열도 필요합니다.

결과는 각 종목의 실제 전략명 또는 TEF 함수 유형, 실제 파라미터 순서와 최종 분석 설정을 기존 형식으로 저장합니다. `strategySelection`은 원래 종목별 선택을 보존하며, 저장된 `analysisParameters`/`combinedParameters`를 새 입력의 종목별 설정에 그대로 사용할 수 있습니다. 탐색은 기존 FP16/32만 사용합니다. 실행 예시는 `scripts/research/optimization/example_mixed_market.json`이며 콘솔의 `optimization start --file example_mixed_market.json`으로 선택합니다. 이는 실행 결과를 보증하는 성능 측정 기록이 아닙니다.

실제 DB 대조는 `test_gpu_portfolio_parity.ActualStrategyMarketParityTests`를 사용합니다. `ATM_STRATEGY_MARKET_PARITY=confirm`, `ATM_PORTFOLIO_TEST=confirm`으로 선택하고 `ATM_STRATEGY_MARKET_BARS`는 기본 1,441봉, 최대 43,201봉(30일+1분)입니다. NNA 소비 시험은 warmup을 포함해 최소 32봉이 필요합니다. 결과의 `ACTUAL_STRATEGY_MARKET`에 전략별 거래·중간 판단, CPU/GPU 최종 잔고, 원본 분석 설정, 관측을 포함한 시간·메모리와 정확 비교 오류를 기록합니다.

## 6. 테스트 등록과 실행

테스트 실행은 프로젝트 지침에 따라 세부 변경·실행 모듈을 먼저 보고하고 승인을 받은 뒤, 리포지터리의 `tests/run_tests.py`를 사용합니다. 임시 benchmark 파일이나 대체 수식을 만들어 원본을 변형하지 않습니다. 실거래·주문 전송·외부 거래소 가격 수집은 테스트 범위에 포함하지 않습니다.

일반 지표별 테스트는 `tests/research/gpu_indicators/<module>.py`의 `unittest.TestCase`에 작성하고 `test_gpu_analysis.py`에서 해당 클래스를 import해야 현재 runner가 수집합니다. 공개 예시는 다음과 같습니다.

```python
from .base import IndicatorEquivalenceCase

class SMAParallelTests(IndicatorEquivalenceCase):
    def test_feedback_seed_recovery_matches_serial(self):
        self.compare(tuple(('SMA', {'nSamples': n}) for n in (5, 63)))
```

새 독립 test module을 만들면 `tests/run_tests.py`의 모듈 목록에도 등록해야 합니다. 하위 폴더에 파일만 생성하면 자동 실행되는 구조가 아닙니다. 기존 모듈 테스트에서 새 유형의 등록·source builder·parameter packing도 검증합니다.

필요한 검증은 다음과 같습니다.

1. CPU 기준 의미와 CUDA serial 결과: warmup, 결측, 초기 partial candle, 반올림, 임계값·동률 처리.
2. serial 대비 parallel의 FP32/64 exact 출력·최종 상태: `rtol=0, atol=0, equal_nan=True`.
3. 전체 호출 대비 다양한 chunk split·단일 봉 호출: state/tail/processed, 불완전 higher candle, preview 격리.
4. 미래 raw 값을 바꿔도 과거 출력이 바뀌지 않는 인과성, 여러 심볼·stream에서 같은 결과.
5. 잘못된 파라미터·dtype·장치·정밀도·source·메모리 예산의 명시적 실패.
6. 종합분석의 callback 순서·referenceLength·minimum period·중간 deadline·cycle·결측과 모델 입력 window.
7. 전략의 CPU 계약 정합성, 주문/handler 수명, shared wallet·CROSS·취소·chunk continuation.

CPU FP64와 FP32 CUDA를 동일한 비트열로 비교하는 대신 각 기존 CPU 정합성 테스트의 명시적인 허용오차를 따릅니다. serial/parallel 및 같은 정밀도의 chunk 비교에서 허용오차를 임의로 늘리면 안 됩니다.

### 기본 회귀 실행

```powershell
python tests/run_tests.py test_gpu_runtime test_gpu_analysis test_simulation_paths test_combined_analysis
python tests/run_tests.py test_gpu_simulation test_gpu_reports test_example_strategy test_gpu_jobs
python tests/run_tests.py test_parameter_optimizer test_gpu_jobs_market
```

CUDA 관련 테스트는 CUDA가 없으면 skip될 수 있습니다. 공개 배포본에 없는 선택 모듈의 테스트·전체 프로파일에는 해당 로컬 소스가 필요할 수 있으므로 skip 사유와 실행 범위를 결과에 남깁니다.

### 성능 측정

수치는 실제 실행 결과로만 보고합니다. 입력·weight·기간·심볼 수·precision·batch·후보 순서를 동일하게 두고, 첫 컴파일/warmup과 정상 반복을 구분합니다. 시간 구간 앞뒤의 CUDA 동기화, 반복 median, CUDA peak와 host memory, exact 결과 비교를 함께 기록합니다. 시간만 짧고 상태·거래·모델 출력이 달라지는 결과는 개선으로 인정하지 않습니다.

| 목적 | 기존 module과 설정 |
|---|---|
| 공개 SMA 단일 chunk 비용 | `test_gpu_indicator_profile`; `ATM_PROFILE_INDICATORS=confirm`, `ATM_PROFILE_MODULE=SMA`, `ATM_PROFILE_BARS=43200` |
| 공개 MA adapter 전후 | 같은 module; `ATM_PROFILE_INDICATORS=confirm`, `ATM_PROFILE_MA=confirm`; 코드에 고정된 `689a44d` adapter와 비교 |
| 60일+1봉·1/3종목 chunk | 같은 module; `ATM_PROFILE_INDICATORS=confirm`, `ATM_PROFILE_LONG=confirm`; 전체 선택 모듈 소스 필요 |
| 종합분석 scheduler 전후 | `test_simulation_paths`; `ATM_GPU_COMBINED_BENCHMARK=confirm`; bars 기본 2048, rounds 기본 3 |
| serial/parallel 추가 지표 비교 | `test_gpu_analysis`; `ATM_GPU_INDICATOR_BENCHMARK=1` |
| 후보·포트폴리오 평가 | `test_gpu_portfolio_speed`; `ATM_PORTFOLIO_TEST=confirm`; 공개 전략은 `ATM_PORTFOLIO_STRATEGIES=target,momentum` |
| 실데이터 17개 지표 재검증 | `test_gpu_market_indicators`; `ATM_MARKET_INDICATORS=confirm`, CPU 비교는 `ATM_MARKET_INDICATORS_CPU=confirm`; 기본 86,401봉 |
| 체결·계정·정밀도 행렬 | `test_gpu_execution_matrix`; 실데이터에는 `ATM_PORTFOLIO_TEST=confirm`, `ATM_EXECUTION_MATRIX_BARS=1440` |
| Research IPC·저장·종목 수 확대 | `test_research_launch`; 아래 규모 재현 설정 사용 |

예를 들어 공개 SMA만 측정할 때는 다른 profile 선택 환경변수를 제거한 별도 실행 환경에서 다음과 같이 실행합니다.

```powershell
$env:ATM_PROFILE_INDICATORS='confirm'
$env:ATM_PROFILE_MODULE='SMA'
$env:ATM_PROFILE_BARS='43200'
python tests/run_tests.py test_gpu_indicator_profile
```

종합분석 paired benchmark는 `ATM_GPU_COMBINED_BARS`, `ATM_GPU_COMBINED_ROUNDS`로 크기를 지정하며 `GPU_COMBINED_PAIRED`를 출력합니다. 기준 `689a44d`의 종합분석 wrapper를 메모리에서 로드하고 synthetic callback·모델 입력을 동일하게 유지합니다. 이는 종합분석 wrapper 비교이며, 공유 dependency 파일까지 모두 이전 revision으로 돌린 전체 시스템 A/B는 아닙니다. 해당 Git revision이 필요합니다.

`ATM_PROFILE_PAIRED`의 기존 비교 대상은 별도로 소스에 고정되어 있습니다. 이를 현재 변경 직전 revision으로 추측하면 안 됩니다. 여러 profile 선택 변수를 동시에 켜면 먼저 검사한 분기가 실행되므로 측정 목적별로 실행 환경을 분리합니다.

### 실데이터 지표·체결 재검증

`test_gpu_market_indicators`는 로컬 17개 모듈과 필요한 CUDA 소스가 모두 있어야 합니다. 공개 배포본에 선택 모듈이 없으면 전체 검증을 skip하므로 skip을 17개 통과로 해석하지 않습니다. DB 연결은 기존 `gpu_portfolio_data.connect` 및 `ATM_COLLECTION_PORT` 설정을 따르며 읽기 전용 연결이 필요합니다.

```powershell
$env:ATM_MARKET_INDICATORS='confirm'
$env:ATM_MARKET_INDICATORS_CPU='confirm'
$env:ATM_MARKET_INDICATORS_SYMBOL='BTCUSDT'
$env:ATM_MARKET_INDICATORS_START='2024-07-01T00:00:00Z'
$env:ATM_MARKET_INDICATORS_BARS='86401'
$env:ATM_MARKET_INDICATORS_SPLITS='whole,monthly,boundaries'
python tests/run_tests.py test_gpu_market_indicators
```

동일 60일+1분 입력을 전체·30일·경계 분할로 FP64 비교하고, CPU 옵션은 기존 CPU `generate()` 결과를 추가 대조합니다. NULL·누락·dummy·가격·파라미터를 임의로 수리하지 않습니다. NNA는 기존 deterministic `ProfileModel`을 사용하므로 저장된 실사용 매매 모델 검증과 구분합니다. `MARKET_INDICATOR_PROFILE`과 `MARKET_CPU_COMPARISON`의 NaN 위치, 오차, 완료 행 수, 시간·메모리 지표를 함께 확인합니다. 기본 메모리 예산은 `ATM_MARKET_INDICATORS_MEMORY_MIB=256`입니다.

체결 행렬은 synthetic 사례와 읽기 전용 실데이터 사례를 함께 실행합니다.

```powershell
$env:ATM_PORTFOLIO_TEST='confirm'
$env:ATM_PORTFOLIO_START='2024-07-01'
$env:ATM_EXECUTION_MATRIX_BARS='1440'
python tests/run_tests.py test_gpu_execution_matrix
```

실데이터 봉 수의 허용 범위는 360~1440이며 기본값은 720입니다. FP64 CPU·GPU 계정 경로와 체결을 비교하고 FP32/지원되는 FP16의 차이를 별도로 출력합니다. MARKET/LIMIT, 취소·교체·만료, isolated/CROSS, 청산 및 부분청산을 포함합니다. `partial_exit`는 기존 포지션의 일부를 별도 EXIT한 것이며 유동성 기반 LIMIT 부분체결과 구분합니다. 부분체결은 별도 옵션과 원천 거래량을 사용하는 사례로 검증하며, 기본 OFF 결과도 유지해야 합니다. `orders`의 native FP16 및 미설치 선택 전략은 `MATRIX_UNAVAILABLE`로 구분합니다.

### Research IPC·종목 수 규모 재현

`test_research_launch`는 실제 process IPC·분석·체결·저장 경로를 사용합니다. 아래는 2024-07-01부터 **50종목·60일+1분(86,401봉)**을 재현하는 공통 설정입니다. 읽기 전용 DB에 해당 기간의 kline·depth·aggTrade·metric이 있어야 합니다.

`ATM_RESEARCH_FULL_MARKET=confirm`은 `tests/research/gpu_full_market_config.py`를 통해 기존 분봉·시간봉 분석 구성을 사용합니다. 선택 전략과 분석의 기존 CPU/GPU 소스가 로컬에 필요합니다. NNA는 기존 `ATM_PAPER_FIXTURE_MLP_INTERVAL_CPU`의 metadata·weight 파일이 필요하며, `testOnly=True`, 미학습 FP32 **8×6 raw-kline MLP(hidden 32)**입니다. helper는 모델·선택 모듈 소스를 생성하거나 복사하지 않습니다. `ATM_RESEARCH_MIXED_SLIPPAGE=confirm`은 CROSS/격리 혼합과 depth slippage를 활성화합니다.

```powershell
$env:ATM_RESEARCH_BENCHMARK='confirm'
$env:ATM_RESEARCH_INTEGRATED='confirm'
$env:ATM_RESEARCH_FILES='confirm'
$env:ATM_PORTFOLIO_TEST='confirm'
$env:ATM_RESEARCH_PROCESS_IPC='confirm'
$env:ATM_RESEARCH_VERIFY_SHARED='confirm'
$env:ATM_RESEARCH_DAYS='60'
$env:ATM_RESEARCH_TAIL_MINUTES='1'
$env:ATM_RESEARCH_SCALE='50'
$env:ATM_RESEARCH_FULL_MARKET='confirm'
$env:ATM_RESEARCH_MIXED_SLIPPAGE='confirm'
$env:ATM_RESEARCH_MEMORY='confirm'
$env:ATM_RESEARCH_DIGEST='confirm'
```

CPU 또는 GPU64 단독 실행은 다음과 같습니다. `ATM_RESEARCH_SCALE_DEVICE`를 `CPU`로 바꾸면 CPU만 실행합니다.

```powershell
Remove-Item Env:ATM_RESEARCH_FULL_OBSERVER -ErrorAction SilentlyContinue
$env:ATM_RESEARCH_SCALE_DEVICE='GPU64'
python tests/run_tests.py test_research_launch
```

두 경로의 전체 분석 출력을 **한 번의 호출에서 비교**하려면 위 공통 설정에 아래를 사용합니다. harness는 GPU64→CPU 순서로 실행하며, 프로세스를 동시에 돌리는 방식은 아닙니다. observer의 결과는 계측된 정합성 진단이며 단독 성능 측정과 구분합니다.

```powershell
Remove-Item Env:ATM_RESEARCH_SCALE_DEVICE -ErrorAction SilentlyContinue
$env:ATM_RESEARCH_FULL_OBSERVER='confirm'
python tests/run_tests.py test_research_launch
```

`FULL_OBSERVER_RESULT`의 완료 행 수·NaN 위치·허용오차 초과와 `SCALE_MATCH`를 확인합니다. `SCALE_MARKETS`, `SCALE_CONFIG`, `INTEGRATED`, `RESULT_DIGEST`, `MARKET_SLOTS`, `REPLAY_MEMORY`·`CUDA_MEMORY`도 실행 범위·시간·메모리·shared transport 해제를 보여줍니다. observer는 50종목의 1일 또는 60일+1분만 허용합니다. 일반 규모 선택은 10·30·50종목이며, 1일 기본 모드는 GPU64 두 번의 fingerprint 비교, 1일을 넘는 단독 규모 재생은 `CPU`/`GPU64` 선택이 필요합니다.

이 통합 경로는 `tests/research` 아래 관리되는 임시 결과 디렉터리를 만들고 결과 저장·읽기·정리까지 수행하므로 해당 파일 작업을 포함한 사전 승인이 필요합니다. 외부 거래소·계정 연결이나 실거래를 수행하는 테스트가 아닙니다. `ATM_RESEARCH_SCALE_INVENTORY=confirm`은 기간별 시장 coverage 확인용입니다. `ATM_RESEARCH_DAYS` 허용값은 1·7·30·31·60·61·730이며, tail 1분은 30·60일에만 허용됩니다. 730일은 별도 long opt-in과 실행 mode 조건을 확인하여 독립 실행합니다.

## 7. 최적화 연결과 단계별 변경

### 현재 공유되는 부분과 분리된 부분

`gpu_market.load_market` 경로는 analysis parameter를 `AnalysisParameterBinding`으로 바인딩하고 `prepare_market()`으로 가격·시장 이력을 한 번 준비합니다. `SimulationObjective`는 analysis parameter가 동일한 후보를 묶고, analysis builder의 `[S,T,F]` 결과를 그 그룹에 공유합니다. 순수 전략 파라미터만 다른 후보마다 지표 이력을 다시 계산하는 구조가 아닙니다.

분석 파라미터 검색 market builder는 `optimization/market_analysis.py`의 `MarketAnalysisBuilder`를 사용합니다. 지원되는 일반 지표는 새 `StreamingAnalysis`로 전체 이력을 준비하므로 독립 지표 stages와 forming prefix tile/preview를 재사용합니다. continuation을 지원하지 않는 custom plugin은 기존 전체 이력 ABI를 유지합니다. NNA는 기존 `precompute_market_nna()`의 window·추론 batch·score 경로를 유지합니다.

일반 지표 설정은 고정하고 전략 파라미터만 검색하는 market 최적화도 같은 builder를 사용합니다. 따라서 지표 파라미터를 검색하지 않아도 병렬 준비 단계와 완성 이력 재사용, 전체 분석 설정 저장이 적용됩니다. 공개 `sma` 전략의 market·원본 배열·기존 export 입력은 `build_sma_analysis()`에서 새 `IndicatorContinuation`으로 period별 SMA를 준비하고 기존 심볼별 cache 한도에서 완성 출력을 재사용합니다. `가격 >= SMA` 방향과 유한값 노출 변환 규칙은 유지합니다. 독립 심볼 준비는 최대 두 stream을 사용하며 활성 workspace를 평가 계획에 예약합니다.

완성된 모듈 출력은 `(심볼, interval, source, 지표, 파라미터, closed/forming)`별 LRU로 재사용합니다. 다른 지표 파라미터만 바뀐 그룹도 기존 출력을 사용할 수 있으며, 같은 지표의 여러 field는 한 번에 생성합니다. raw table의 여러 열도 한 번에 생성합니다. 준비된 CUDA 시장 tensor를 읽기 전용으로 공급하여 모듈·그룹마다 host-to-device 시장 재전송을 반복하지 않습니다. NNA는 실제 입력 의존 설정을 key에 포함하고 심볼의 전체 분석 설정을 불필요하게 포함하지 않습니다. cache 소유 한도는 analysis budget의 1/8, 작업 하나의 준비 workspace 한도는 1/4이며 동시 작업 수에 맞는 예약량을 `SimulationObjective` 계획에 포함합니다. 실제 CLI resident/free-VRAM 검사도 준비 과정에 적용합니다. 이 비율은 CUDA allocator나 모델 내부 작업공간의 정확한 peak를 보장하는 측정값이 아닙니다.

`data.market.combinedSettings`는 기존 combined 설정(`analysisType`, `dependencies`, `minInterval`, `params`; NNA는 `nnCode`, `alpha`, `beta`)을 받습니다. 종합분석 feature는 `FeatureSpec(..., source='combined', analysis='<설정 코드>')`를 사용합니다. 검색 이름은 일반 지표의 기존 `interval.analysisCode.parameter`, callback의 `combined.<code>.params.<parameter>`, 일반 callback scheduler의 `combined.<code>.minInterval`, 종합 NNA의 `combined.<code>.alpha/beta`입니다. 모델 선택·weight·NNA minimum interval은 고정합니다. dependency 일반 지표도 기존 이름으로 검색할 수 있습니다.

종합분석은 앞 절의 순수성 계약에 맞는 완료 출력만 재사용합니다. 새 실행이 필요한 경우 `CombinedStreamingAnalysis` scheduler를 새로 만들고 dirty/ready·deadline·history를 격리합니다. 등록되지 않은 callback, 순환 dependency, 다른 combined NNA를 참조하는 dependency 등 기존 지원 제한은 유지됩니다. 취소/일시정지 callback은 모듈·그룹 경계와 종합분석 row마다 확인합니다. 저장 결과는 해석된 일반·종합 분석 설정과 우승 metrics를 보존합니다.

### 적용된 단계와 실행 경계

| 단계·대상 | 적용 내용 | 유지하는 조건 |
|---|---|---|
| 실행 동등성·전략 설정 | 등록 metadata, 부분체결 입력·예약금과 주문 형식 연결 | 기존 가격·주문·배분 규칙, 기본 OFF와 기본 MARKET 결과 유지 |
| 독립 입력 준비·지표 병렬 stages | 지원 모듈에 새 continuation 연결 | 전체 이력과 동일한 초기 상태·반올림·결측 |
| forming prefix 집계/preview | 독립 preview와 bounded tile | 동일 초기 partial·closed 의미, 미래 관측 차단 |
| NNA higher clock·window 준비 | 지원 지표 window 준비 연결 | 기존 window·normalization·batch·score, 지원하지 않는 입력의 기존 경로 유지 |
| 종합분석 재계산 방지 | 의존성별 완료 이력·callback 결과·NNA 예측 cache | 명시적 순수성, 모델 identity/version, 새 scheduler 격리 |
| 심볼·지표 준비와 그룹 평가 | 안전 경로에서 각각 최대 두 독립 작업 | event 대기·수명 추적·예산 선검사·canonical 결과 순서 |
| 장기 raw replay chunk continuation | 선언된 안전 전략의 비기록 다후보 최적화 | 분석 그룹별 새 상태와 후보별 독립 계좌·주문·전체 통계, 한 봉 거래 overlap 유지 |

`ParallelIndicatorKernel`은 serial continuation ABI에 state/start/offset을 포함한 wrapper입니다. `AnalysisCache.get()`의 전체 이력 kernel을 치환하지 않고, optimizer의 독립 준비에서 새 streaming engine을 사용합니다.

일반 지표의 점화식 state는 `(심볼, interval, closed/forming, 지표, 파라미터, 정밀도)`에 맞춰 격리해야 합니다. 후보의 period가 바뀌었는데 이전 후보의 누적 state를 이어 쓰면 다른 분석이 됩니다. 서로 다른 후보가 같은 파라미터로 묶일 때는 완성된 불변 출력 이력을 공유하고, mutable state의 공유와 구분합니다.

종합분석도 후보별 dependency 값·minimum period·마지막 실행 시각·history가 달라질 수 있으므로 mutable scheduler를 공유하지 않습니다. cache로 완료 이력을 공급하지 못하는 실행은 새 scheduler를 사용합니다. 같은 분석 파라미터 그룹 안의 전략 후보는 완성된 최종 feature tensor를 공유합니다.

장기 최적화는 최대 30일의 연속된 raw 구간과 잔여 구간을 순서대로 처리합니다. host 기반 `market_stream`은 전체 GPU 시장 context를 만들기 전에 메모리를 제한하며, 각 분석 파라미터 그룹에 새 streaming 분석·종합분석 세션을 만듭니다. 분석 입력은 겹치지 않고 거래 실행에만 직전 마지막 봉을 붙입니다. 후보마다 전략 상태·포지션·미체결 주문·예약금·마진·손절·누적 통계를 독립 보존하며 최종 점수와 원래 후보 순서로 순위를 계산합니다. 메모리 계획에는 두 체크포인트와 입력 복사·혼합 전략 입력 공간을 포함하고, 예산에 따라 구간을 줄입니다. 기존 전체 이력 builder를 사용하는 경우에는 그 전체 분석 메모리를 계속 계산합니다. 단기 입력은 기존 실행 경로를 유지합니다.

`CUDAStrategy.continuation_safe=True`는 개발자용 명시 계약입니다. callback은 현재 행과 자기 저장 상태만으로 판단을 이어갈 수 있어야 하며, 지역 `t`의 초기값이나 구간 밖 과거 배열에 의존해서는 안 됩니다. 확인된 기본 전략·등록 변환 전략은 이 계약을 선언하고 혼합은 모든 구성 전략이 선언해야 합니다. 임의 외부 callback의 기본값은 `False`이며 기존 전체 이력 경로와 메모리 제한을 유지합니다. 이때 한도를 넘기면 분할 지원 선언이 없어 전체 이력을 유지했다는 원인을 오류에 표시합니다. 이 metadata는 사용자 job 설정이 아니며 원본 callback을 재작성하지 않습니다.

### 제한된 동시성과 예산

builder 호출과 설정 바인딩은 host에서 순서대로 진행합니다. 안전성이 확인된 독립 심볼·모듈 준비와 순수 종합분석 심볼은 최대 두 CUDA stream에 배정하며, 심볼 내부의 시간 진행과 dependency 순서는 유지합니다. cache 항목에는 준비 event를 연결하고 소비 stream이 기다립니다. 입력·출력의 `record_stream()`으로 allocator 수명을 추적하고 오류·취소 시 제출한 작업을 정리합니다.

`ExecutionScope`는 동일 scope의 순차 호출에서 `preparation`·`evaluation` 역할별 두 stream을 재사용합니다. 최초 사용 시 프로세스·호출 thread·device·실제 CUDA context에 결합되며, 다른 실행 환경이나 같은 역할의 동시 재진입은 거부합니다. 준비와 평가는 중첩할 수 있지만 동시에 활성화되는 별도 작업은 scope도 분리해야 합니다. builder와 objective는 명시적으로 같은 scope를 전달하거나 상속하며, scope는 후보·분석 tensor를 보관하지 않습니다. 역할 완료 event를 다음 소비 stream이 기다리고 오류 시 제출 작업을 정리합니다.

`SimulationObjective`는 안전 builder와 기본 GPU 평가기에서 최대 두 분석 그룹을 활성화할 수 있습니다. 이전 그룹 평가와 다음 그룹 준비 또는 독립 평가를 가능한 범위에서 겹칩니다. 결과·승자 지표는 기존 최초 등장 그룹 순서대로 회수하며 원래 후보 index와 canonical rank로 동률을 처리합니다. 완료가 먼저 된 그룹을 우승자로 고르는 방식이 아닙니다. 사용자 정의 평가기나 안전성이 확인되지 않은 builder는 기존 순차 경로를 사용합니다.

`SimulationObjective._plan()`은 동시 분석 tensor·평가 상태·구성·가격 복사와 builder의 `workspace_bytes`를 포함하고 `concurrent_groups`를 보고합니다. 준비 전 예산 검사를 통과하지 못하면 작업 제출 전에 순차 계획으로 줄여 다시 검사합니다. 순차 계획도 맞지 않으면 기존 메모리 오류를 전달합니다. 실행 도중 발생한 오류를 감춰 다른 계산 결과로 재시도하지 않습니다. 서로 다른 분석 조건의 필요한 계산량까지 제거하거나 모든 후보를 한 번에 메모리에 적재하지 않습니다.

하위 streaming의 symbol/work/higher pool은 각각 자체 stream을 가질 수 있으므로 전체 stream 수가 두 개라는 뜻은 아닙니다. 종합분석의 host 스케줄 판정, 모델 입력 검증, 주문 결과 확인과 일부 평가 경로의 동기화도 남아 있습니다. 실제 overlap이나 성능 향상은 입력·모듈·예산에 따라 검증해야 하며 stream 수만으로 보장하지 않습니다.

### 변경 단계별 합격 기준

1. 기존 공개 SMA와 고정 시장 입력에서 전체 이력 `AnalysisCache` 대비 stage adapter를 검증합니다. 후보 그룹 순서와 builder 호출 횟수를 먼저 고정합니다.
2. closed 경로를 유지한 채 forming feature 준비만 교체하고, 초기 partial·다양한 기간·chunk 경계·missing 값을 exact 대조합니다.
3. NNA 입력 준비를 별도로 대조합니다. 추론 batch 크기 변화는 모델 output의 수치적 영향까지 검증하기 전에는 도입하지 않습니다.
4. 연결된 종합분석의 최적화 설정 계약·파라미터 바인딩·후보별 scheduler 격리를 검증합니다. 일반 지표의 하위 의존성 변경과 종합 NNA의 설정 변경도 별도로 대조합니다.
5. 최적화 취소·pause·memory guard·동률 후보의 canonical 순서·winning metrics가 기존과 같음을 확인한 뒤 실제 시간·메모리를 비교합니다.

실행 추천 회귀는 `test_parameter_optimizer`, `test_gpu_jobs_market`, `test_gpu_jobs`, `test_gpu_analysis`, `test_simulation_paths`입니다. 특히 analysis grouping, family/tie 순서, cancellation, builder memory budget, NNA window·score 정합성을 함께 확인합니다. 후보 수가 큰 기존 테스트의 실행 시간은 별도로 확보합니다. 이식 후 성능은 해당 변경을 적용한 동일 입력·정밀도 실험 결과로 판단합니다.

짧은 관리 회귀에는 `test_gpu_jobs`의 실제 CLI→읽기 전용 market IPC→GPU 최적화→저장 payload 경로(전략만 검색·공통 분석 검색·심볼별 분석 설정)와 `test_parameter_optimizer`의 공개 SMA 변환 exact 대조·period 재사용 검증이 있습니다. 혼합 회귀는 SMA·momentum·외부 TARGET의 FP16/32 탐색 후 저장된 우승 후보를 원래 등록 전략으로 다시 실행하여 잔고·거래 수를 정확 비교합니다. 파일 입출력 경계만 메모리로 공급하며 가짜 연산 엔진을 사용하지 않습니다. 이 문서의 회귀 항목 나열은 실행 성공이나 성능 개선의 실측 보고가 아닙니다.

## 8. 공개 배포와 범위

등록된 GPU callback이나 필요한 CUDA 소스가 없으면 해당 기능의 미지원 상태를 명시적으로 처리해야 합니다. 비공개 모듈의 내부 상태·수식·소스를 공개 규격이나 예제에 복사하지 않습니다. 새 지표·전략을 추가할 때에는 필요한 개별 파일만 배포 허용 목록에 포함합니다.

현재 저장소는 기본 ignore 규칙이 `*`입니다. 이 문서의 추적은 다음 개별 허용 규칙으로 관리하며 다른 파일을 자동으로 배포 대상에 포함하지 않습니다.

```gitignore
!src/research/core/simulation/gpu/GPU_MODULES.md
```
