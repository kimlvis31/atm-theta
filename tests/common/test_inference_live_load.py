"""Opt-in offline replay of the actual ten-Analyzer, CPU5/GPU45 NNA placement.

실행: tests/run_tests.py test_inference_live_load
ATM_NNA_LIVE_LOAD=1, ATM_NNA_LIVE_MONITOR=<paper_monitor_22.jsonl> 필수.
선택: ATM_NNA_LIVE_MODES=local,service / ATM_NNA_LIVE_ROUNDS=5 (5..10),
ATM_NNA_LIVE_WORKLOADS=same_bar,replay / ATM_NNA_LIVE_PERIODS=100 (예:10,extensive,100 또는0,dynamic 또는immediate,dynamic),
이전 adaptive/queue 선택값 및 JSON의 adaptive/queue 필드는 호환 별칭으로 유지합니다.
ATM_NNA_LIVE_GPU_MIN_FREE_GB=1.25 / ATM_NNA_LIVE_TIMEOUT=180.
ATM_NNA_LIVE_SINGLE_GPU=MLP|CNN|RNN: 실제 배치 검증 후 시험 복사본만 단일 interval CUDA 모델로 변경합니다.
별도 실행의 replay 고정에는 ATM_NNA_LIVE_REPLAY_END_BAR를 사용합니다.
실제 CAC/모델 metadata/monitor는 읽기만 하며 주문, DB, Live 연결은 없습니다.
"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
import multiprocessing
import os
from pathlib import Path
import statistics
import subprocess
from tempfile import TemporaryDirectory
import time
import traceback
import unittest


ROOT = Path(__file__).resolve().parents[2]
GIB = 1024 ** 3
MIB = 1024 ** 2
HIDDEN = {'MLP': 833, 'CNN': 27716,
          'RNN': min(range(4700, 5001), key=lambda h: abs(4 * (h*h + 303*h + 1) - 100000000))}


class ResourceBlocked(RuntimeError):
    """안전한 headroom이 없어 해당 mode만 중단합니다."""


def _torch():
    import torch
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(1729)
    return torch


def _describe(values):
    if not values:
        return {'count': 0, 'mean': None, 'p50': None, 'p95': None, 'max': None}
    ordered = sorted(values)

    def percentile(fraction):
        position = (len(ordered) - 1) * fraction
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)

    return {'count': len(values), 'mean': statistics.mean(values), 'p50': percentile(.5),
            'p95': percentile(.95), 'max': max(values), 'min': min(values)}


def _hostMemory(pid):
    import psutil
    try:
        process = psutil.Process(pid)
        info = process.memory_info()
        private = getattr(info, 'private', None)
        metric = 'private'
        if private is None:
            private = getattr(process.memory_full_info(), 'uss', None)
            metric = 'uss'
        return {'pid': pid, 'rss_bytes': info.rss, 'private_bytes': private, 'private_metric': metric}
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return {'pid': pid, 'rss_bytes': 0, 'private_bytes': None, 'private_metric': 'unavailable'}


def _cudaMetrics(torch, enable):
    # Dedicated Analyzer processes never invoke CUDA allocation/memory APIs.
    if not enable:
        return {'cuda_allocated_bytes': 0, 'cuda_reserved_bytes': 0,
                'cuda_peak_allocated_bytes': 0, 'cuda_peak_reserved_bytes': 0,
                'cuda_initialized': torch.cuda.is_initialized()}
    return {'cuda_allocated_bytes': torch.cuda.memory_allocated(),
            'cuda_reserved_bytes': torch.cuda.memory_reserved(),
            'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
            'cuda_peak_reserved_bytes': torch.cuda.max_memory_reserved(),
            'cuda_initialized': torch.cuda.is_initialized()}


def _probeWorker(connection):
    """nvidia-smi 미설치 시에만 별도 단명 프로세스에서 CUDA를 확인합니다."""
    try:
        torch = _torch()
        if not torch.cuda.is_available():
            raise ResourceBlocked('CUDA is unavailable; CPU fallback is not permitted')
        free, total = torch.cuda.mem_get_info()
        connection.send({'free_bytes': free, 'total_bytes': total,
                         'name': torch.cuda.get_device_name(), 'source': 'isolated_torch_probe'})
    except BaseException:
        connection.send({'error': traceback.format_exc()})
    finally:
        connection.close()


def _gpuMemory():
    try:
        completed = subprocess.run(
            ['nvidia-smi', '--query-gpu=memory.free,memory.total,name', '--format=csv,noheader,nounits', '-i', '0'],
            capture_output=True, text=True, timeout=10, check=True)
        free, total, name = completed.stdout.strip().splitlines()[0].split(',', 2)
        return {'free_bytes': int(float(free.strip())) * MIB,
                'total_bytes': int(float(total.strip())) * MIB,
                'name': name.strip(), 'source': 'nvidia-smi'}
    except (OSError, ValueError, subprocess.SubprocessError):
        context = multiprocessing.get_context('spawn')
        parent, child = context.Pipe(duplex=False)
        process = context.Process(target=_probeWorker, args=(child,), name='NNA-Headroom-Probe')
        process.start()
        child.close()
        try:
            if not parent.poll(45):
                raise ResourceBlocked('The isolated GPU memory probe did not respond within 45 seconds')
            result = parent.recv()
            process.join(15)
            if process.is_alive():
                raise ResourceBlocked('GPU probe did not exit gracefully; no benchmark process will be added')
            if 'error' in result:
                raise ResourceBlocked(result['error'])
            return result
        finally:
            parent.close()
            if not process.is_alive():
                process.close()


def _input(torch, index, roundIndex):
    """같은 CA/round는 mode와 workload에 관계없이 완전히 같은 입력입니다."""
    positions = torch.arange(30000, dtype=torch.float32).reshape(100, 300)
    result = .2 * torch.sin(positions * .017 + index * .13) + index * .001
    columns = torch.arange(3, 300, 4)
    result[-1, columns] += 5 * torch.sin(columns * .13 + roundIndex * 1.37 + index * .11)
    return result


def _specification(assignment):
    """실제 CAC/model 파일을 읽고 code, scope, type, device를 교차 확인합니다."""
    from common.neural_networks.model_store import inferenceModelPath
    from safetensors import safe_open
    path = ROOT / 'sys/data/live/core/tm/cac' / (assignment['configurationCode'] + '.cac')
    configuration = json.loads(path.read_text(encoding='utf-8'))
    references = []
    for interval, settings in configuration.items():
        if interval == 'combined':
            for settingsNode in settings.values():
                if settingsNode.get('analysisType') == 'NNA':
                    references.append((settingsNode['nnCode'], 'combined'))
        elif isinstance(settings, dict) and settings.get('NNA_Master'):
            for key, value in settings.items():
                if key.startswith('NNA_') and key.endswith('_LineActive') and value:
                    prefix = key[:-len('_LineActive')]
                    references.append((settings[prefix + '_NeuralNetworkCode'], 'interval'))
    if references != [(assignment['modelCode'], 'combined')] and references != [(assignment['modelCode'], 'interval')]:
        raise ValueError('Actual CAC does not identify exactly one matching NNA: ' + str(path))
    modelPath = inferenceModelPath(ROOT, assignment['modelCode'])
    with safe_open(str(modelPath), framework='pt', device='cpu') as stored:
        actual = json.loads(stored.metadata()['metadata'])
    if actual['neuralNetworkCode'] != assignment['modelCode'] or actual['analysisScope'] != references[0][1]:
        raise ValueError('Actual CAC and model metadata disagree: ' + assignment['modelCode'])
    kind, device, scope = actual['neuralNetworkType'], actual['device'], actual['analysisScope']
    if kind not in HIDDEN or device not in ('cpu', 'cuda', 'cuda:0'):
        raise ValueError('Explicit CPU/CUDA and a supported model type are required')
    inputs = [{'source': 'analysis', 'target': 'TREND_0', 'field': 'value' + str(index),
               'intervalID': 0 if scope == 'interval' else index // 20, 'normalization': 'none'}
              for index in range(300)]
    metadata = {'formatVersion': 2, 'neuralNetworkCode': assignment['modelCode'],
                'neuralNetworkType': kind, 'analysisScope': scope, 'device': device,
                'nKlines': 100, 'hiddenSize': HIDDEN[kind], 'inputs': inputs,
                'testOnly': True, 'fixtureSeed': 1729}
    if scope == 'combined':
        metadata['minInterval'] = 0
    return {'metadata': metadata, 'actual_metadata': actual,
            'type': kind, 'device': 'cuda' if device.startswith('cuda') else 'cpu', 'scope': scope}


def _prepareFixtures(project, assignments, specifications, rounds):
    from common.neural_networks.inference import createModel
    from safetensors.torch import save_file
    torch = _torch()
    directory = Path(project) / 'sys/data/common/neural-networks'
    directory.mkdir(parents=True)
    references, models = {}, {}
    for kind in ('MLP', 'CNN', 'RNN'):
        codes = [code for code, spec in specifications.items() if spec['type'] == kind]
        if not codes:
            continue
        # Same seed/architecture/parameter count as test_neural_benchmark.
        torch.manual_seed(1729)
        source = createModel(specifications[codes[0]]['metadata']).eval()
        parameterBytes = sum(parameter.numel() * parameter.element_size() for parameter in source.parameters())
        for code in codes:
            save_file(source.state_dict(), str(directory / (code + '.safetensors')),
                      metadata={'metadata': json.dumps(specifications[code]['metadata'], sort_keys=True)})
            models[code] = {'parameter_bytes': parameterBytes,
                           'parameter_count': sum(parameter.numel() for parameter in source.parameters()),
                           'file_bytes': (directory / (code + '.safetensors')).stat().st_size,
                           'type': kind, 'device': specifications[code]['device'],
                           'scope': specifications[code]['scope']}
        with torch.inference_mode():
            for item in assignments:
                if item['modelCode'] not in codes:
                    continue
                values = [source(_input(torch, item['input_index'], roundIndex).unsqueeze(0)).item()
                          for roundIndex in range(rounds + 1)]
                if not all(math.isfinite(value) for value in values):
                    raise AssertionError('Source reference returned a nonfinite value')
                if min(abs(right - left) for left, right in zip(values, values[1:])) <= 1e-7:
                    raise AssertionError('Source reference must change for every CA round: ' + item['symbol'])
                references[item['symbol']] = values
        del source
        gc.collect()
    return models, references


def _analyzerWorker(connection, stop, project, items, specifications, models, references, rounds, endpoint):
    """LOCAL=Analyzer 내 순차 실행, DEDICATED=CA마다 전용 async thread."""
    client, executor = None, None
    wrappers = {}
    try:
        torch = _torch()
        local = endpoint is None
        from common.neural_networks.model_registry import getInferenceModel
        from common.neural_networks.model_store import loadInferenceData
        if not local:
            from common.neural_networks.inference_service import InferenceClient
            client = InferenceClient(endpoint)
            executor = ThreadPoolExecutor(max_workers=len(items), thread_name_prefix='Offline-CA')
        residentCodes, registryIdentities = set(), {}
        prepared = {item['symbol']: [_input(torch, item['input_index'], index) for index in range(rounds + 1)]
                    for item in items}
        for item in items:
            if stop.is_set():
                raise ResourceBlocked('Setup cancelled by supervisor')
            code, owner = item['modelCode'], item['symbol'] + ':' + item['configurationCode']
            device = specifications[code]['device']
            connection.send({'stage': 'preflight', 'symbol': item['symbol'], 'code': code, 'device': device,
                             'new_local_model': code not in residentCodes})
            decision = connection.recv()
            if decision['command'] != 'proceed':
                raise ResourceBlocked(decision['reason'])
            start = time.perf_counter_ns()
            if local:
                data = loadInferenceData(project, code)
                wrapper = getInferenceModel(project, code, data)
                del data
                if code in registryIdentities and registryIdentities[code] != id(wrapper):
                    raise AssertionError('The real LOCAL registry did not share an identical model within this Analyzer')
                registryIdentities[code] = id(wrapper)
            else:
                wrapper, version = client.load(code, owner)
                if version != 2:
                    raise AssertionError('Expected a v2 model')
            wrappers[item['symbol']] = wrapper
            residentCodes.add(code)
            # Prime at the largest shape that this mode can use. In service mode
            # only the first global owner primes a model's full possible batch;
            # all other owners retain independent state and start with a full tensor.
            if local or decision.get('prime', False):
                tensor = prepared[item['symbol']][0]
                if not local:
                    tensor = tensor.unsqueeze(0).repeat(decision['prime_batch_size'], 1, 1)
                output = wrapper.forward(tensor).detach().cpu()
                expected = torch.full_like(output, references[item['symbol']][0])
                torch.testing.assert_close(output, expected, rtol=2e-4, atol=2e-5)
            gc.collect()
            cudaEnabled = local and any(specifications[value]['device'] == 'cuda' for value in residentCodes)
            metrics = _cudaMetrics(torch, cudaEnabled)
            if not local and metrics['cuda_initialized']:
                raise AssertionError('Dedicated Analyzer unexpectedly initialized CUDA')
            connection.send({'stage': 'model_ready', 'symbol': item['symbol'], 'code': code,
                             'load_and_prime_ms': (time.perf_counter_ns() - start) / 1e6,
                             'unique_local_models': len(residentCodes) if local else 0,
                             'memory': _hostMemory(os.getpid()), **metrics})
        connection.send({'stage': 'ready', 'pid': os.getpid(),
                         'unique_local_models': len(registryIdentities),
                         'registry_shared_owners': len(items) - len(registryIdentities) if local else 0,
                         'memory': _hostMemory(os.getpid()), **_cudaMetrics(torch, cudaEnabled)})

        def execute(item, roundIndex, origin, offsets):
            symbol = item['symbol']
            arrival = origin + int(offsets[symbol] * 1e6)
            remaining = (arrival - time.perf_counter_ns()) / 1e9
            if remaining > 0 and stop.wait(remaining):
                raise ResourceBlocked('Round cancelled before frame arrival')
            if stop.is_set():
                raise ResourceBlocked('Round cancelled by supervisor')
            start = time.perf_counter_ns()
            output = wrappers[symbol].forward(prepared[symbol][roundIndex]).detach().cpu()
            finished = time.perf_counter_ns()
            value = output.item()
            return {'symbol': symbol, 'configurationCode': item['configurationCode'], 'code': item['modelCode'],
                    'device': specifications[item['modelCode']]['device'],
                    'type': specifications[item['modelCode']]['type'], 'output': value,
                    'arrival_ns': arrival, 'start_ns': start, 'finished_ns': finished,
                    'latency_ms': (finished - arrival) / 1e6,
                    'analyzer_queue_ms': (start - arrival) / 1e6,
                    'forward_and_return_ms': (finished - start) / 1e6}

        while not stop.is_set():
            command = connection.recv()
            if command['command'] == 'close':
                break
            if command['command'] != 'round':
                raise AssertionError('Unknown Analyzer command')
            if cudaEnabled:
                torch.cuda.reset_peak_memory_stats()
            if local:
                results = [execute(item, command['round'], command['origin_ns'], command['offsets'])
                           for item in sorted(items, key=lambda value: command['offsets'][value['symbol']])]
            else:
                futures = [executor.submit(execute, item, command['round'], command['origin_ns'], command['offsets'])
                           for item in items]
                results = [future.result() for future in futures]
            # Output validation is outside each frame's arrival-to-return timer.
            for result in results:
                torch.testing.assert_close(torch.tensor([result['output']]),
                    torch.tensor([references[result['symbol']][command['round']]]), rtol=2e-4, atol=2e-5)
            connection.send({'stage': 'round', 'round': command['round'], 'records': results,
                             'memory': _hostMemory(os.getpid()), **_cudaMetrics(torch, cudaEnabled)})
    except ResourceBlocked as error:
        connection.send({'stage': 'blocked', 'reason': str(error), 'memory': _hostMemory(os.getpid())})
    except BaseException:
        try:
            connection.send({'stage': 'error', 'traceback': traceback.format_exc(), 'memory': _hostMemory(os.getpid())})
        except (EOFError, BrokenPipeError, OSError):
            pass
    finally:
        if client is not None:
            client.close()
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        wrappers.clear()
        gc.collect()
        connection.close()


def _batchSummary(records):
    result = {}
    for device in ('cpu', 'cuda'):
        selected = [item for item in records if item['device'] == device]
        sizes = [item['size'] for item in selected]
        result[device] = {'sizes': sizes, 'distribution': dict(sorted(Counter(sizes).items())),
                          'batch_size': _describe(sizes), 'processed_samples': sum(sizes),
                          'inference_ms': _describe([item['inference_ms'] for item in selected
                                                    if item.get('inference_ms') is not None])}
    return result


def _newBatches(before, after):
    count = after['batches'] - before['batches']
    sizes = after.get('batch_sizes', [])
    devices = after.get('batch_devices', [])
    timings = after.get('inference_samples_ms', [])
    if count < 0 or count > len(sizes) or not (len(sizes) == len(devices) == len(timings)):
        raise AssertionError('Service batch history is incomplete or unaligned')
    if not count:
        return []
    return [{'device': device, 'size': size, 'inference_ms': elapsed}
            for device, size, elapsed in zip(devices[-count:], sizes[-count:], timings[-count:])]


def _queueHistory(before, after, batches, maximumRequests):
    """DYNAMIC 측정 후 정책을 검증하며 기존 QUEUE JSON 이력도 읽습니다."""
    fields = ('batch_queue_q', 'batch_queue_b', 'batch_target_ms',
              'batch_queue_deadline_ms', 'batch_queue_wait_ms', 'batch_queue_initial_zero')
    for snapshot in (before, after):
        if snapshot.get('batch_mode') not in ('DYNAMIC', 'QUEUE'):
            raise AssertionError('Explicit DYNAMIC mode was not selected by the service')
        length = len(snapshot['batch_sizes'])
        if any(len(snapshot[name]) != length for name in
               ('batch_devices', 'inference_samples_ms', *fields)):
            raise AssertionError('All nine DYNAMIC batch histories must have identical ring lengths')
    count = after['batches'] - before['batches']
    if count != len(batches) or count < 1 or count > len(after['batch_sizes']):
        raise AssertionError('DYNAMIC history must match the completed batch count')
    settings = after['batch_settings']
    maxWait, weight = float(settings['maxWait_ms']), float(settings['batchWeight'])
    if (not math.isfinite(maxWait) or not 0 < maxWait <= 100
            or not math.isfinite(weight) or weight <= 0
            or settings['queueWindow'] < 1 or settings['batchWindow'] < 1):
        raise AssertionError('Invalid DYNAMIC settings or first-request plan cap above 100ms')
    records = []
    for batch, values in zip(batches, zip(*(after[name][-count:] for name in fields))):
        q, b, target, deadline, observed, initialZero = values
        if (not all(math.isfinite(value) for value in (q, b, target, deadline, observed))
                or not 1 <= q <= maximumRequests or not 1 <= b <= maximumRequests
                or not 0 <= target <= maxWait or observed < 0):
            raise AssertionError('DYNAMIC Q/B/target/wait history is outside the workload bounds')
        expected = maxWait * (q - 1) / (q - 1 + weight * b)
        if not math.isclose(target, expected, rel_tol=1e-9, abs_tol=1e-6):
            raise AssertionError('DYNAMIC target does not match the selected Q/B formula')
        # Only floating-point timestamp roundoff is tolerated here. Observed
        # OS/backlog delays are retained separately and never hidden by a bound.
        if deadline < -1e-6 or deadline > maxWait + 1e-6:
            raise AssertionError('DYNAMIC planned first-request deadline exceeded its 100ms cap')
        if not isinstance(initialZero, bool):
            raise AssertionError('DYNAMIC initial-zero history must contain booleans')
        if initialZero and abs(deadline) > 1e-6:
            raise AssertionError('A DYNAMIC batch initially targeting zero must keep a zero collection deadline')
        records.append({**batch, 'Q': q, 'B': b, 'target_ms': target,
                        'planned_first_request_deadline_ms': deadline,
                        'observed_queue_wait_ms': observed, 'initial_zero': initialZero})
    return {'records': records, 'ring_length': len(after['batch_sizes']),
            'batch_settings': settings, 'aligned_history_fields': 9,
            'target_formula_validated': True, 'planned_first_request_cap_validated': True,
            'planned_cap_ms': maxWait, 'deadline_roundoff_tolerance_ms': 1e-6,
            'observed_wait_over_cap_count': sum(record['observed_queue_wait_ms'] > maxWait for record in records),
            'observed_wait_cap_asserted': False,
            'observed_wait_note': 'Actual wait includes OS scheduling and preceding work; the policy deadline alone is capped'}


class InferenceLiveLoadTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('ATM_NNA_LIVE_LOAD') == '1', 'ATM_NNA_LIVE_LOAD=1 required')
    def test_actual_ten_analyzer_load(self):
        from inference_live_schedule import loadSchedule
        rounds = int(os.environ.get('ATM_NNA_LIVE_ROUNDS', '5'))
        self.assertIn(rounds, range(5, 11))
        modes = os.environ.get('ATM_NNA_LIVE_MODES', 'local,service').split(',')
        self.assertTrue(modes and len(modes) == len(set(modes)) and set(modes) <= {'local', 'service'})
        # LOCAL always precedes dedicated when both are requested.
        modes = [mode for mode in ('local', 'service') if mode in modes]
        workloads = os.environ.get('ATM_NNA_LIVE_WORKLOADS', 'same_bar,replay').split(',')
        self.assertTrue(workloads and len(workloads) == len(set(workloads)) and set(workloads) <= {'same_bar', 'replay'})
        aliases = {'adaptive': 'extensive', 'queue': 'dynamic'}
        periodNames = ('extensive', 'dynamic', 'immediate', *aliases)
        periods = [aliases.get(value.strip(), value.strip()) if value.strip() in periodNames else float(value)
                   for value in os.environ.get('ATM_NNA_LIVE_PERIODS', '100').split(',')]
        self.assertTrue(periods and all(value in ('extensive', 'dynamic', 'immediate') or math.isfinite(value) and 0 <= value <= 1000
                                        for value in periods))
        reserve = max(1.0, float(os.environ.get('ATM_NNA_LIVE_GPU_MIN_FREE_GB', '1.25'))) * GIB
        endBar = os.environ.get('ATM_NNA_LIVE_REPLAY_END_BAR')
        schedule = loadSchedule(os.environ['ATM_NNA_LIVE_MONITOR'], rounds,
                                endBar=int(endBar) if endBar else None)
        assignments = schedule['assignments']
        self.assertEqual(len(assignments), 50)
        self.assertEqual({item['analyzer'] for item in assignments}, set(range(10)))
        self.assertEqual(Counter(item['analyzer'] for item in assignments), {index: 5 for index in range(10)})
        self.assertEqual(len({item['symbol'] for item in assignments}), 50)
        self.assertEqual(len(schedule['frames']), rounds)
        for index, item in enumerate(sorted(assignments, key=lambda value: value['symbol'])):
            item['input_index'] = index
        specifications = {item['modelCode']: _specification(item) for item in assignments}
        for item in assignments:
            # Check every CAC, including repeated codes across independent CAs.
            self.assertEqual(_specification(item), specifications[item['modelCode']])
        self.assertEqual(Counter(specifications[item['modelCode']]['device'] for item in assignments),
                         {'cpu': 5, 'cuda': 45})
        actualAssignments = [dict(item) for item in assignments]
        singleGpu = os.environ.get('ATM_NNA_LIVE_SINGLE_GPU', '').upper()
        if singleGpu:
            self.assertIn(singleGpu, ('MLP', 'CNN', 'RNN'))
            candidates = [code for code, spec in specifications.items()
                          if spec['type'] == singleGpu and spec['scope'] == 'interval' and spec['device'] == 'cuda']
            self.assertEqual(len(candidates), 1, 'Exactly one existing interval CUDA model of the requested type is required')
            singleCode = candidates[0]
            assignments = [dict(item, modelCode=singleCode) for item in actualAssignments]
            specifications = {singleCode: specifications[singleCode]}
        expectedDevices = {device: sum(specifications[item['modelCode']]['device'] == device for item in assignments)
                           for device in ('cpu', 'cuda')}
        groups = Counter(item['modelCode'] for item in assignments)
        initialGpu = _gpuMemory()
        self.assertGreaterEqual(initialGpu['free_bytes'], reserve, 'Initial GPU headroom is below the requested reserve')
        results, failed = [], []
        with TemporaryDirectory(prefix='neural_inference_', dir=Path(__file__).parent) as project:
            models, references = _prepareFixtures(project, assignments, specifications, rounds)
            for mode in modes:
                for period in ([None] if mode == 'local' else periods):
                    result = self._runMode(project, assignments, specifications, models, references,
                                           schedule, mode, period, workloads, rounds, reserve, groups)
                    result.update(schedule=schedule, model_fixtures=models, assignments=assignments,
                                  seed=1729, analyzer_count=10, ca_count=50,
                                  cpu_ca_count=expectedDevices['cpu'], cuda_ca_count=expectedDevices['cuda'],
                                  input_shape=[100, 300], target_parameter_bytes_per_model=100000000,
                                  distinct_model_codes=len(groups), ca_count_by_model=dict(groups),
                                  initial_gpu=initialGpu, cuda_minimum_free_bytes=reserve,
                                  input_rule='Same CA/round has identical float32 inputs across modes and workloads; 75 last-row cells change',
                                  local_rule='Synchronous CA execution within each Analyzer; actual model_registry shares identical codes',
                                  service_rule='One 100ms/configured service; one persistent async thread per CA; no client CUDA context',
                                  latency_boundary='Scheduled frame arrival through CPU output, including Analyzer queue, IPC and batch wait',
                                  reference='Direct CPU source model output for every CA and round, rtol=2e-4 atol=2e-5',
                                  scope='Offline inference only; indicators, market access, orders, DB and Live changes excluded')
                    if singleGpu:
                        result.update(single_gpu_model_type=singleGpu, single_gpu_model_code=singleCode,
                                      actual_assignments_before_override=actualAssignments,
                                      assignment_override_scope='Temporary test copy only; actual Analyzer/symbol/configuration placement preserved')
                    results.append(result)
                    print('NNA_LIVE_LOAD_JSON=' + json.dumps(result, sort_keys=True), flush=True)
                    if result['status'] != 'ok':
                        failed.append(mode + ':' + str(period) + ': ' + result.get('reason', result['status']))
        self.assertFalse(failed, 'Some requested modes were blocked or failed; diagnostics were emitted: ' + '; '.join(failed))

    def _runMode(self, project, assignments, specifications, models, references,
                 schedule, mode, period, workloads, rounds, reserve, groups):
        context = multiprocessing.get_context('spawn')
        stop = context.Event()
        service = None
        processes, connections = {}, {}
        latest, setup, workloadsResult, preflights = {}, [], {}, []
        primed = set()
        priming, waitingPreflights = set(), {}
        singleGpu = bool(os.environ.get('ATM_NNA_LIVE_SINGLE_GPU'))
        parallelSetup = singleGpu and mode == 'service'
        expectedDevices = {device: sum(specifications[item['modelCode']]['device'] == device for item in assignments)
                           for device in ('cpu', 'cuda')}
        timeout = float(os.environ.get('ATM_NNA_LIVE_TIMEOUT', '180'))
        adaptive = period in ('extensive', 'adaptive')
        queueMode, immediate = period in ('dynamic', 'queue'), period == 'immediate'
        effectivePeriod = 0 if immediate else (100 if adaptive or queueMode else period)
        queueValidated = []
        result = {'mode': mode, 'period_ms': effectivePeriod, 'adaptive': adaptive,
                  'queue': queueMode, 'extensive': adaptive, 'dynamic': queueMode, 'status': 'running'}
        if queueMode or immediate or adaptive:
            result['batch_mode'] = 'DYNAMIC' if queueMode else ('EXTENSIVE' if adaptive else 'IMMEDIATE')
        if queueMode or adaptive:
            result['batch_mode_legacy'] = 'QUEUE' if queueMode else 'ADAPTIVE'
        if queueMode:
            result['batch_policy'] = {'name': 'DYNAMIC', 'legacy_name': 'QUEUE', 'first_request_max_wait_ms': 100,
                                      'target_formula': 'maxWait_ms*(Q-1)/(Q-1+batchWeight*B)',
                                      'initial_zero': 'Keep zero planned collection wait; drain already queued compatible requests only'}
        if singleGpu:
            result['parallel_analyzer_setup'] = parallelSetup
        if adaptive:
            result['batch_policy'] = {'name': 'EXTENSIVE', 'legacy_name': 'adaptive', 'first_request_max_wait_ms': 100,
                                      'same_model_last_arrival_wait_ms': 10}
        began = time.perf_counter_ns()
        lastProbe = 0
        gpu = _gpuMemory()
        minimumFree = gpu['free_bytes']
        peak = {'rss_bytes': 0, 'private_bytes': 0, 'cuda_reserved_bytes': 0, 'cuda_allocated_bytes': 0}

        def snapshot(forceGpu=False):
            nonlocal gpu, minimumFree, lastProbe
            stats = service.stats() if service else {}
            pids = [process.pid for process in processes.values()]
            if service and stats.get('pid'):
                pids.append(stats['pid'])
            members = [_hostMemory(pid) for pid in pids]
            current = {'rss_bytes': sum(item['rss_bytes'] for item in members),
                       'private_bytes': sum(item['private_bytes'] or 0 for item in members),
                       'processes': members,
                       'cuda_allocated_bytes': sum(value.get('cuda_allocated_bytes', 0) for index, value in latest.items()
                                                   if processes[index].is_alive())
                           + stats.get('vram_allocated_bytes', 0),
                       'cuda_reserved_bytes': sum(value.get('cuda_reserved_bytes', 0) for index, value in latest.items()
                                                  if processes[index].is_alive())
                           + stats.get('vram_reserved_bytes', 0)}
            for key in peak:
                peak[key] = max(peak[key], current[key])
            now = time.monotonic()
            if forceGpu or now - lastProbe >= .25:
                gpu = _gpuMemory()
                minimumFree = min(minimumFree, gpu['free_bytes'])
                lastProbe = now
            current['gpu_global'] = gpu
            return current, stats

        def checkHeadroom(extra, label):
            gpuState = _gpuMemory()
            nonlocal minimumFree, gpu, lastProbe
            gpu = gpuState
            minimumFree = min(minimumFree, gpuState['free_bytes'])
            lastProbe = time.monotonic()
            if gpuState['free_bytes'] < reserve + extra:
                raise ResourceBlocked('%s: free VRAM %.1f MiB < reserve %.1f MiB + next-step margin %.1f MiB'
                    % (label, gpuState['free_bytes'] / MIB, reserve / MIB, extra / MIB))
            return gpuState

        def collect(expected, selected):
            found = {}
            deadline = time.monotonic() + timeout
            while len(found) < len(selected):
                if service:
                    service.poll()
                current, stats = snapshot()
                if gpu['free_bytes'] < reserve:
                    raise ResourceBlocked('Observed GPU free memory fell below the reserve; no further frames will be issued')
                for index in selected:
                    if index in found:
                        continue
                    connection = connections[index]
                    waiting = waitingPreflights.get(index)
                    if waiting is not None and waiting['code'] not in primed:
                        continue
                    if waiting is not None or connection.poll():
                        message = waitingPreflights.pop(index) if waiting is not None else connection.recv()
                        stage = message['stage']
                        latest[index] = {**latest.get(index, {}), **message}
                        if stage == 'error':
                            raise RuntimeError(message['traceback'])
                        if stage == 'blocked':
                            raise ResourceBlocked(message['reason'])
                        if stage == 'preflight':
                            code = message['code']
                            if parallelSetup and code in priming and code not in primed:
                                # Hold other owners until the first maximal-shape
                                # prime completes: concurrent 50-sample primes
                                # could otherwise inflate one service batch.
                                waitingPreflights[index] = message
                                continue
                            newModel = message['new_local_model'] if mode == 'local' else code not in primed
                            extra = (models[code]['parameter_bytes'] if newModel else 0) + (512 * MIB if newModel else 32 * MIB)
                            if parallelSetup and newModel:
                                hidden = HIDDEN[specifications[code]['type']]
                                # Include full possible CNN/RNN sequence storage
                                # in addition to the existing allocator margin.
                                activation = (2 * groups[code] * 100 * hidden * 4
                                              if specifications[code]['type'] in ('CNN', 'RNN') else 0)
                                extra += activation
                            evidence = {'analyzer': index, **message, 'required_extra_bytes': extra if message['device'] == 'cuda' else 0}
                            try:
                                if message['device'] == 'cuda':
                                    evidence['gpu_before'] = checkHeadroom(extra, 'Before ' + message['symbol'] + '/' + code)
                                evidence['decision'] = 'proceed'
                                preflights.append(evidence)
                                if parallelSetup and code not in primed:
                                    priming.add(code)
                                connection.send({'command': 'proceed', 'prime': mode == 'service' and code not in primed,
                                                 'prime_batch_size': groups[code]})
                            except ResourceBlocked as error:
                                evidence.update(decision='blocked', reason=str(error))
                                preflights.append(evidence)
                                connection.send({'command': 'block', 'reason': str(error)})
                                raise
                        elif stage == 'model_ready':
                            primed.add(message['code'])
                            priming.discard(message['code'])
                            setup.append({'analyzer': index, **message})
                            checkHeadroom(0, 'After ' + message['symbol'] + ' load/prime')
                        else:
                            if stage != expected:
                                raise AssertionError('Expected %s, got %s from Analyzer %s' % (expected, stage, index))
                            found[index] = message
                    elif not processes[index].is_alive():
                        raise RuntimeError('Analyzer %d exited without %s (exit=%s)' % (index, expected, processes[index].exitcode))
                if time.monotonic() >= deadline:
                    raise TimeoutError('Timed out waiting for Analyzer stage ' + expected)
                time.sleep(.01)
            return found, snapshot(forceGpu=True)

        try:
            checkHeadroom(512 * MIB, 'Before adding the first process/context')
            if mode == 'service':
                from common.neural_networks.inference_service import InferenceService
                if queueMode:
                    service = InferenceService(project, period_ms=100, batch_mode='DYNAMIC')
                elif immediate:
                    service = InferenceService(project, period_ms=0, batch_mode='IMMEDIATE')
                elif adaptive:
                    service = InferenceService(project, period_ms=100, batch_mode='EXTENSIVE')
                else:
                    service = InferenceService(project, period_ms=period)
                service.start()
            # Default startup remains serial. Single-model dedicated clients
            # import Torch concurrently; model/prime grants remain supervised.
            for index in range(10):
                items = [item for item in assignments if item['analyzer'] == index]
                if mode == 'local' and any(specifications[item['modelCode']]['device'] == 'cuda' for item in items):
                    checkHeadroom(512 * MIB, 'Before Analyzer %d' % index)
                parent, child = context.Pipe()
                process = context.Process(target=_analyzerWorker,
                    args=(child, stop, project, items, specifications, models, references, rounds,
                          service.endpoint(index) if service else None), name='Offline-NNA-Analyzer-' + str(index))
                process.start()
                child.close()
                connections[index], processes[index] = parent, process
                if not parallelSetup:
                    collect('ready', [index])
            if parallelSetup:
                collect('ready', list(range(10)))
            loadedMemory, loadedStats = snapshot(forceGpu=True)
            if singleGpu and service and loadedStats['models'] != 1:
                raise AssertionError('The single-GPU test must preload exactly one service model')
            if service and (queueMode or immediate or adaptive) and loadedStats.get('batch_mode') != result['batch_mode']:
                raise AssertionError('The service did not load the explicitly selected batch mode')

            def runRound(roundIndex, offsets):
                checkHeadroom(32 * MIB, 'Before frame dispatch')
                beforeMemory, beforeStats = snapshot(forceGpu=True)
                origin = time.perf_counter_ns() + 500000000
                for connection in connections.values():
                    connection.send({'command': 'round', 'round': roundIndex, 'origin_ns': origin, 'offsets': offsets})
                messages, (afterMemory, afterStats) = collect('round', list(range(10)))
                records = [dict(item, analyzer=index) for index, message in messages.items() for item in message['records']]
                if len(records) != 50 or {device: sum(item['device'] == device for item in records)
                                         for device in ('cpu', 'cuda')} != expectedDevices:
                    raise AssertionError('A round must complete the exact configured CPU/GPU CA counts: ' + str(expectedDevices))
                if service:
                    batches = _newBatches(beforeStats, afterStats)
                else:
                    batches = [{'device': item['device'], 'size': 1, 'inference_ms': item['forward_and_return_ms'],
                                'model': item['code']} for item in records]
                if {device: sum(item['size'] for item in batches if item['device'] == device)
                        for device in ('cpu', 'cuda')} != expectedDevices:
                    raise AssertionError('Batch history must account for the exact configured CPU/GPU samples: ' + str(expectedDevices))
                elapsed = (max(item['finished_ns'] for item in records) - min(item['arrival_ns'] for item in records)) / 1e6
                roundResult = {'round': roundIndex, 'records': records, 'latency_ms': _describe([item['latency_ms'] for item in records]),
                        'latency_ms_by_device': {device: _describe([item['latency_ms'] for item in records if item['device'] == device])
                                                 for device in ('cpu', 'cuda')},
                        'whole_50_end_to_end_ms': elapsed, 'throughput_ca_per_second': 50000 / elapsed,
                        'planned_arrival_spread_ms': max(offsets.values()) - min(offsets.values()),
                        'actual_forward_start_spread_ms': (max(item['start_ns'] for item in records) - min(item['start_ns'] for item in records)) / 1e6,
                        'completion_spread_ms': (max(item['finished_ns'] for item in records) - min(item['finished_ns'] for item in records)) / 1e6,
                        'batches': batches, 'batch_summary': _batchSummary(batches),
                        'memory_before': beforeMemory, 'memory_after': afterMemory,
                        'stats_before': beforeStats, 'stats_after': afterStats}
                if queueMode:
                    queueHistory = _queueHistory(beforeStats, afterStats, batches, len(assignments))
                    roundResult['queue_history'] = queueHistory
                    queueValidated.extend(queueHistory['records'])
                return roundResult

            warm = runRound(0, {item['symbol']: 0 for item in assignments})
            result['warmup'] = warm
            for workload in workloads:
                measured = []
                workloadsResult[workload] = {'rounds': measured}
                for roundIndex in range(1, rounds + 1):
                    offsets = ({item['symbol']: 0 for item in assignments} if workload == 'same_bar'
                               else schedule['frames'][roundIndex - 1]['offset_ms'])
                    measured.append(runRound(roundIndex, offsets))
                records = [item for itemRound in measured for item in itemRound['records']]
                batches = [batch for itemRound in measured for batch in itemRound['batches']]
                totalMs = sum(itemRound['whole_50_end_to_end_ms'] for itemRound in measured)
                workloadsResult[workload].update(
                    latency_ms=_describe([item['latency_ms'] for item in records]),
                    latency_ms_by_device={device: _describe([item['latency_ms'] for item in records if item['device'] == device])
                                          for device in ('cpu', 'cuda')},
                    whole_50_end_to_end_ms=_describe([itemRound['whole_50_end_to_end_ms'] for itemRound in measured]),
                    throughput_ca_per_second=50 * rounds * 1000 / totalMs,
                    batch_summary=_batchSummary(batches),
                    planned_arrival_spread_ms=_describe([itemRound['planned_arrival_spread_ms'] for itemRound in measured]))
            result.update(status='ok', loaded_memory=loadedMemory, loaded_service_stats=loadedStats)
        except ResourceBlocked as error:
            result.update(status='blocked', reason=str(error))
        except BaseException:
            result.update(status='error', reason=traceback.format_exc())
        finally:
            result.update(workloads=workloadsResult, setup=setup, preflights=preflights,
                          minimum_observed_global_gpu_free_bytes=minimumFree,
                          sampled_aggregate_peak=peak, memory_sample_interval_ms=10,
                          gpu_global_sample_interval_ms=250, cuda_metrics_note='Torch allocator totals exclude CUDA context/driver allocations; global free memory includes them',
                          coordinator_memory_excluded=_hostMemory(os.getpid()))
            if queueMode:
                result['queue_validation'] = {
                    'validated_batch_count_including_warmup': len(queueValidated),
                    'Q': _describe([record['Q'] for record in queueValidated]),
                    'B': _describe([record['B'] for record in queueValidated]),
                    'target_ms': _describe([record['target_ms'] for record in queueValidated]),
                    'planned_first_request_deadline_ms': _describe([record['planned_first_request_deadline_ms'] for record in queueValidated]),
                    'observed_queue_wait_ms': _describe([record['observed_queue_wait_ms'] for record in queueValidated]),
                    'observed_wait_over_100ms_count': sum(record['observed_queue_wait_ms'] > 100 for record in queueValidated),
                    'observed_wait_cap_asserted': False,
                    'observed_wait_note': 'Actual OS/backlog overrun is reported; only the planned first-request deadline is bounded at 100ms'}
            try:
                result['memory_before_cleanup'], result['service_stats_final'] = snapshot(forceGpu=True)
            except BaseException:
                result['cleanup_snapshot_error'] = traceback.format_exc()
            stop.set()
            for connection in connections.values():
                try:
                    connection.send({'command': 'close'})
                except (BrokenPipeError, EOFError, OSError):
                    pass
            cleanupErrors = []
            for index, process in processes.items():
                process.join(timeout)
                if process.is_alive():
                    cleanupErrors.append('Analyzer %d did not exit gracefully; it was not forcibly terminated' % index)
                elif process.exitcode:
                    cleanupErrors.append('Analyzer %d exit code %s' % (index, process.exitcode))
                else:
                    process.close()
                connections[index].close()
            if service:
                # Use the normal service loop's cooperative shutdown before
                # close(), avoiding its emergency terminate fallback entirely.
                service._active.value = False
                if service._process is not None:
                    service._process.join(timeout)
                    if service._process.is_alive():
                        cleanupErrors.append('Service did not exit gracefully; it was not forcibly terminated')
                    else:
                        service.close()
            if cleanupErrors:
                result['status'] = 'error'
                result['cleanup_errors'] = cleanupErrors
            result['gpu_after_cleanup'] = _gpuMemory()
            result['total_mode_ms'] = (time.perf_counter_ns() - began) / 1e6
        return result
