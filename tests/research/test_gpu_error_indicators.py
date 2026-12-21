"""Opt-in stage-8 diagnostics; frozen public rows, CUDA only, no trading.

Run only through tests/run_tests.py after approval, with
ATM_STAGE8_INDICATORS=confirm. Results are permanent exclusive-create JSONs.
The rounded-input FP64 control isolates input representation, not an alternative
production formula. Remaining differences also include parameter representation
and operation rounding, so they must not be labelled accumulation alone.
"""
import copy
from decimal import Decimal
from datetime import datetime, timezone
import hashlib
import json
import os
import re
import time
import unittest

import numpy as np
import torch

from gpu_regression_market import DEFAULT_ARCHIVE
from research.core.simulation.gpu.analysis import _TABLE_COLUMNS
from research.core.simulation.gpu.plugins import get_plugin
from research.core.simulation.gpu.strategy_registry import FeatureSpec
from research.core.simulation.gpu.streaming import StreamingAnalysis


def _number(value):
    return float(value) if np.isfinite(value) else None


def _comparison(reference, actual, symbols, specs, start):
    """All reductions use paired finite FP64 values; preserve nonfinite masks."""
    result = {}
    for column, spec in enumerate(specs):
        left, right = reference[:, :, column], actual[:, :, column]
        paired = np.isfinite(left) & np.isfinite(right)
        a, b = left[paired], right[paired]
        delta = b-a
        denominator = float(np.linalg.norm(a))
        mismatch = ~((left == right) | (np.isnan(left) & np.isnan(right)))
        signs = paired & (np.sign(left) != np.sign(right))
        nan = np.isnan(left) != np.isnan(right)
        zero = paired & (left == 0) & (right != 0)

        def first(mask):
            positions = np.argwhere(mask)
            if not len(positions):
                return None
            # Chronological first, with archive symbol order as tie break.
            symbol, bar = min(positions.tolist(), key=lambda item: (item[1], item[0]))
            stamp = start+bar*60
            return dict(symbol=symbols[symbol], bar=bar, timestamp=stamp,
                utc=datetime.fromtimestamp(stamp, timezone.utc).isoformat(),
                reference=_number(left[symbol, bar]), actual=_number(right[symbol, bar]),
                reference_nan=bool(np.isnan(left[symbol, bar])),
                actual_nan=bool(np.isnan(right[symbol, bar])))

        result[spec.name] = dict(analysis=spec.analysis, field=spec.field,
            paired=int(paired.sum()), relative_l2_percent=(100*float(np.linalg.norm(delta))/denominator
                if denominator else None), reference_l2=denominator,
            max_abs_delta=float(np.max(np.abs(delta))) if len(delta) else None,
            zero_to_nonzero=int(zero.sum()),
            reference_zeros=int((paired & (left == 0)).sum()),
            actual_zeros=int((paired & (right == 0)).sum()),
            nan_mismatch=int(nan.sum()),
            reference_nan=int(np.isnan(left).sum()), actual_nan=int(np.isnan(right).sum()),
            reference_only_finite=int((np.isfinite(left) & ~np.isfinite(right)).sum()),
            actual_only_finite=int((~np.isfinite(left) & np.isfinite(right)).sum()),
            sign_mismatch=int(signs.sum()),
            sign_agreement_percent=100*(1-float(signs.sum())/int(paired.sum())) if paired.any() else None,
            unequal=int(mismatch.sum()), first_difference=first(mismatch),
            first_sign_difference=first(signs), first_nan_difference=first(nan))
    return result


def _rounded_inputs(raw):
    """Round only numeric payloads. Timestamps, completion and source remain exact."""
    return {s: {target: {stamp: [float(np.float32(v)) if v is not None and 2 <= i < _TABLE_COLUMNS[target]
                else v for i, v in enumerate(row)] for stamp, row in table.items()}
            for target, table in tables.items()} for s, tables in raw.items()}


def _swing_boundary(raw, symbol, bar, bits, swing_range):
    """Independent source-order boundary trace; diagnostic, not a CPU oracle.

    Uses the canonical strict comparisons in swing/analysis.cu. Report whether
    this source-order replay reproduces the GPU event before drawing conclusions.
    """
    scalar = np.float64 if bits == 64 else np.float32
    maximum = minimum = None
    last_high, event = True, None
    last_time = last_price = last_type = None
    width = scalar(swing_range)
    for index, (stamp, row) in enumerate(sorted(raw[symbol]['kline'].items())):
        if index > bar:
            break
        high = scalar(np.nan if row[3] is None else row[3])
        low = scalar(np.nan if row[4] is None else row[4])
        trace = dict(bar=index, high=_number(high), low=_number(low), last_high=last_high,
            minimum=_number(minimum) if minimum is not None else None,
            maximum=_number(maximum) if maximum is not None else None)
        if maximum is None:
            if np.isfinite(high) and np.isfinite(low):
                maximum, minimum = high, low
                max_time = min_time = scalar(stamp)
        elif np.isfinite(high) and np.isfinite(low):
            if last_high:
                threshold = scalar(minimum*scalar(scalar(1)+width))
                trace.update(threshold=float(threshold), margin=float(scalar(high-threshold)))
                if low < minimum:
                    minimum, min_time = low, scalar(stamp)
                elif threshold < high:
                    last_time, last_price, last_type = min_time, minimum, -1
                    last_high, maximum, max_time = False, high, scalar(stamp)
            else:
                threshold = scalar(maximum*scalar(scalar(1)-width))
                trace.update(threshold=float(threshold), margin=float(scalar(threshold-low)))
                if maximum < high:
                    maximum, max_time = high, scalar(stamp)
                elif low < threshold:
                    last_time, last_price, last_type = max_time, maximum, 1
                    last_high, minimum, min_time = True, low, scalar(stamp)
        trace['replayed_output'] = [None if v is None else float(v)
                                   for v in (last_time, last_price, last_type)]
        event = trace
    return event


def _branch_arrays(rows, dtype):
    """Same strict source comparisons; each arithmetic operation retains dtype."""
    prices = np.asarray([[row[i] for i in (3, 4, 5)] for row in rows], dtype=dtype)
    tp = ((prices[:, 0]+prices[:, 1])+prices[:, 2])/dtype(3)
    volume = np.asarray([row[7] for row in rows], dtype=dtype)
    tp[~np.isfinite(volume)] = np.nan
    delta = tp[1:]-tp[:-1]
    mfi = np.where(np.isfinite(delta), np.sign(delta), 9).astype(np.int8)
    up, down = prices[1:, 0]-prices[:-1, 0], prices[:-1, 1]-prices[1:, 1]
    directional = np.where((down < up) & (up > 0), 1,
                          np.where((up < down) & (down > 0), -1, 0)).astype(np.int8)
    directional[~(np.isfinite(prices[:-1]).all(axis=1) & np.isfinite(prices[1:, :2]).all(axis=1))] = 9
    return dict(tp=tp, mfi=mfi, dmi=directional, up=up, down=down)


def _price_tick_branches(rows, digits):
    """Independent exact decimal tick control; never modifies GPU inputs."""
    scale = Decimal(10)**digits
    prices = [[int((Decimal(str(row[i]))*scale).to_integral_value()) if row[i] is not None else None for i in (3, 4, 5)]
              for row in rows]
    typical_sums = [sum(price) if all(v is not None for v in price) and row[7] is not None else None
                    for price, row in zip(prices, rows)]
    mfi, dmi, ties = [], [], []
    for i in range(1, len(rows)):
        if typical_sums[i] is None or typical_sums[i-1] is None:
            mfi.append(9)
        else:
            delta = typical_sums[i]-typical_sums[i-1]
            mfi.append((delta > 0)-(delta < 0))
        if any(v is None for v in prices[i-1]+prices[i][:2]):
            dmi.append(9)
            ties.append(False)
            continue
        up, down = prices[i][0]-prices[i-1][0], prices[i-1][1]-prices[i][1]
        dmi.append(1 if down < up and up > 0 else -1 if up < down and down > 0 else 0)
        ties.append(up == down)
    return dict(mfi=np.asarray(mfi), dmi=np.asarray(dmi), dmi_ties=np.asarray(ties))


def _psar_replay(rows, bits, params, digits):
    """Source-order diagnostic with Python decimal rounding, not a new oracle."""
    f = np.float64 if bits == 64 else np.float32
    start, acceleration, maximum = (f(params[k]) for k in ('start', 'acceleration', 'maximum'))
    kline = np.asarray(rows, dtype=f)
    mode, dcc, direction, af, ep, psar = 0, 0, f(np.nan), f(np.nan), f(np.nan), f(np.nan)
    output, traces = [], []
    for i, row in enumerate(kline):
        high, low = row[3], row[4]
        reversal = False
        trace = dict(bar=i, mode=mode, previous_direction=_number(direction),
                     previous_psar=_number(psar), previous_af=_number(af), previous_ep=_number(ep),
                     high=_number(high), low=_number(low))
        if mode == 0:
            if i < 1 or not np.isfinite(kline[i-1:i+1, 3:5]).all():
                direction = af = ep = f(np.nan)
                dcc = 0 if i == 0 else dcc+1
            else:
                ph, pl = kline[i-1, 3:5]
                up, down = high-ph if ph <= high else f(0), pl-low if low <= pl else f(0)
                direction, af, ep, dcc, mode = f(down <= up), f(np.nan), f(np.nan), 0, 1
        elif not np.isfinite(kline[max(0, i-2):i+1, 3:5]).all():
            direction = af = ep = f(np.nan)
            dcc, mode = dcc+1, 0
        elif mode == 1:
            prior_high, prior_low = max(kline[i-1, 3], kline[i-2, 3]), min(kline[i-1, 4], kline[i-2, 4])
            af, ep, psar, dcc, mode = start, prior_high if direction else prior_low, prior_low if direction else prior_high, 0, 2
        else:
            prior_high, prior_low = max(kline[i-1, 3], kline[i-2, 3]), min(kline[i-1, 4], kline[i-2, 4])
            old_ep = ep
            unrounded = f(psar+f(af*f(ep-psar)))
            rounded = f(round(float(unrounded), digits))
            psar = min(rounded, prior_low) if direction else max(rounded, prior_high)
            reversal = bool(low < psar if direction else psar < high)
            trace.update(unrounded_psar=float(unrounded), rounded_psar=float(rounded),
                         constrained_psar=float(psar), reversal_margin=float(psar-low if direction else high-psar))
            if direction:
                if ep < high:
                    ep, af = high, min(f(af+acceleration), maximum)
            elif low < ep:
                ep, af = low, min(f(af+acceleration), maximum)
            if reversal:
                direction = f(0 if direction else 1)
                af, ep, dcc, psar = start, high if direction else low, 0, old_ep
            else:
                dcc += 1
        output.append([direction, float(reversal), af, ep, psar, dcc])
        traces.append(trace)
    return np.asarray(output, dtype=np.float64), traces


def _money_window(rows, branch, bits, bar, samples):
    f = np.float64 if bits == 64 else np.float32
    plus, minus, valid = f(0), f(0), 0
    for i in range(bar-samples+1, bar+1):
        tp, before = branch['tp'][i], branch['tp'][i-1]
        flow = f(tp*f(np.nan if rows[i][7] is None else rows[i][7]))
        if np.isfinite(tp) and np.isfinite(before) and np.isfinite(flow):
            if f(tp-before) < 0:
                minus = f(minus+flow)
            elif f(tp-before) > 0:
                plus = f(plus+flow)
            valid += 1
    value = f(.5) if valid == 0 else f(1) if minus == 0 else f(f(1)-f(f(1)/f(f(1)+f(plus/minus))))
    value = f(f(.5)+f(f(value-f(.5))*f(f(valid)/f(samples))))
    return dict(plus_flow=float(plus), minus_flow=float(minus), valid=valid, source_value=float(value))


def _cause_evidence(raw, symbols, precisions, specs, outputs, cases, start):
    index = {spec.name: i for i, spec in enumerate(specs)}
    source = (get_plugin('STS').PATH/'analysis.cu').read_text(encoding='utf-8')
    matches = re.findall(r'([+-]?)\s*weight([A-Z])\s*\*\s*comp([A-Z])\b', source)
    if ([(weight, component) for _, weight, component in matches] != list(zip('MFDW', 'MFDW'))
            or any(operator not in ('+', '-') for operator, _, _ in matches[1:])):
        raise RuntimeError('STS private source component order/operator extraction failed')
    operators = [operator or '+' for operator, _, _ in matches]
    evidence = {}
    for symbol_index, symbol in enumerate(symbols):
        rows = [row for _, row in sorted(raw[symbol]['kline'].items())]
        branch = {bits: _branch_arrays(rows, np.float64 if bits == 64 else np.float32) for bits in (64, 32)}
        ticks = _price_tick_branches(rows, precisions[symbol]['price'])
        item = {}
        def event(bar):
            return dict(bar=int(bar), timestamp=start+int(bar)*60,
                        kline_context=rows[max(0, int(bar)-1):int(bar)+1])
        for name in ('mfi', 'dmi'):
            a, b, tick = branch[64][name], branch[32][name], ticks[name]
            mismatch = np.flatnonzero(a != b)
            strict_ties = tick == 0 if name == 'mfi' else ticks['dmi_ties']
            detail = dict(source='analysis.py:typical_price/money_flow' if name == 'mfi' else 'analysis.py:directional',
                differing_branches=int(len(mismatch)), exact_tick_ties=int(strict_ties.sum()),
                tick_control_changes_fp64=int(np.count_nonzero(tick != a)),
                tick_control_changes_fp32=int(np.count_nonzero(tick != b)),
                tick_strict_ties_break_fp64=int(np.count_nonzero(strict_ties & (tick != a))),
                tick_strict_ties_break_fp32=int(np.count_nonzero(strict_ties & (tick != b))),
                first_difference=None)
            if len(mismatch):
                bar = int(mismatch[0])+1
                first = dict(event(bar), fp64_branch=int(a[bar-1]), fp32_branch=int(b[bar-1]),
                             price_tick_branch=int(tick[bar-1]))
                for bits in (64, 32):
                    values = branch[bits]
                    first[str(bits)] = (dict(previous_tp=_number(values['tp'][bar-1]), tp=_number(values['tp'][bar]),
                        delta=_number(values['tp'][bar]-values['tp'][bar-1])) if name == 'mfi' else
                        dict(up=_number(values['up'][bar-1]), down=_number(values['down'][bar-1]),
                             strict_tie=bool(values['up'][bar-1] == values['down'][bar-1])))
                detail['first_difference'] = first
            item[name] = detail
        first_mfi = item['mfi']['first_difference']
        if first_mfi:
            samples = cases['MFI']['nSamples']
            bar = max(samples, first_mfi['bar'])
            windows = {str(bits): _money_window(rows, branch[bits], bits, bar, samples) for bits in (64, 32)}
            for bits in (64, 32):
                observed = outputs[bits][symbol_index, bar, index['MFI_MFI']]
                windows[str(bits)]['gpu_value'] = _number(observed)
                windows[str(bits)]['source_replay_equals_gpu'] = windows[str(bits)]['source_value'] == observed
            item['mfi']['first_branch_affected_valid_window'] = dict(event(bar), windows=windows)
        # TP is publicly emitted, allowing the independent branch precursor to be checked.
        item['mfi']['tp_replay_vs_gpu_unequal'] = {str(bits): int(np.count_nonzero(~(
            (branch[bits]['tp'] == outputs[bits][symbol_index, :, index['MFI_TP']]) |
            (np.isnan(branch[bits]['tp']) & np.isnan(outputs[bits][symbol_index, :, index['MFI_TP']])))))
            for bits in (64, 32)}
        replay = {bits: _psar_replay(rows, bits, cases['PSAR'], precisions[symbol]['price']) for bits in (64, 32)}
        psar_cols = [index['PSAR_'+field] for field in get_plugin('PSAR').FIELDS]
        item['psar'] = dict(replay_field_unequal={str(bits): dict(zip(get_plugin('PSAR').FIELDS,
            np.count_nonzero(~((replay[bits][0] == outputs[bits][symbol_index][:, psar_cols]) |
                (np.isnan(replay[bits][0]) & np.isnan(outputs[bits][symbol_index][:, psar_cols]))), axis=0).tolist()))
            for bits in (64, 32)}, first_reversal_difference=None)
        reversal = index['PSAR_PDReversed']
        positions = np.flatnonzero(outputs[64][symbol_index, :, reversal] != outputs[32][symbol_index, :, reversal])
        if len(positions):
            bar = int(positions[0])
            item['psar']['first_reversal_difference'] = dict(event(bar), traces={str(bits): replay[bits][1][bar]
                for bits in (64, 32)}, gpu_outputs={str(bits): [_number(v) for v in outputs[bits][symbol_index, bar, psar_cols]]
                for bits in (64, 32)})
        item['ivp'] = {}
        ivp_cols = [index['IVP_NB'+str(i)] for i in range(10)]
        ivp_values = {bits: outputs[bits][symbol_index][:, ivp_cols] for bits in (64, 32)}
        nan_cells = np.isnan(ivp_values[64]) != np.isnan(ivp_values[32])
        groups = {name: dict(bars=0, nan_mismatch_cells=0, first=None) for name in
                  ('different_valid_count', 'same_compact_prices_different_slots', 'different_compact_prices')}
        for bar in np.flatnonzero(nan_cells.any(axis=1)):
            compact = {bits: ivp_values[bits][bar, np.isfinite(ivp_values[bits][bar])] for bits in (64, 32)}
            cast_reference = compact[64].astype(np.float32).astype(np.float64)
            if len(compact[64]) != len(compact[32]):
                category = 'different_valid_count'
            elif np.array_equal(cast_reference, compact[32]):
                category = 'same_compact_prices_different_slots'
            else:
                category = 'different_compact_prices'
            group = groups[category]
            group['bars'] += 1
            group['nan_mismatch_cells'] += int(nan_cells[bar].sum())
            if group['first'] is None:
                group['first'] = dict(event(bar), opening=_number(rows[bar][2]),
                    opening_fp32=_number(np.float32(rows[bar][2])),
                    valid_counts={str(bits): len(compact[bits]) for bits in (64, 32)},
                    valid_slots={str(bits): np.flatnonzero(np.isfinite(ivp_values[bits][bar])).tolist()
                                 for bits in (64, 32)},
                    outputs={str(bits): [_number(v) for v in ivp_values[bits][bar]] for bits in (64, 32)},
                    compact_fp64_cast_fp32=cast_reference.tolist(), compact_fp32=compact[32].tolist(),
                    nan_mismatch_cells=int(nan_cells[bar].sum()))
        item['ivp']['nan_mismatch_classification'] = dict(groups=groups,
            affected_bars=int(nan_cells.any(axis=1).sum()), nan_mismatch_cells=int(nan_cells.sum()),
            classified_bars=sum(group['bars'] for group in groups.values()),
            classified_nan_mismatch_cells=sum(group['nan_mismatch_cells'] for group in groups.values()),
            scope='Only bars with a NaN-position difference across NB0..NB9; compact values retain slot order.',
            caveat='These are observed output categories, not proven internal causes. Representatives do not establish the cause of every bar.')
        for field in ('NB4', 'NB5'):
            column = index['IVP_'+field]
            positions = np.flatnonzero(np.isnan(outputs[64][symbol_index, :, column]) != np.isnan(outputs[32][symbol_index, :, column]))
            detail = dict(missing_position_differences=int(len(positions)), first=None)
            if len(positions):
                bar = int(positions[0])
                detail['first'] = dict(event(bar), boundaries={str(bits): [[_number(v) for v in
                    outputs[bits][symbol_index, i, ivp_cols]] for i in range(max(0, bar-1), bar+1)]
                    for bits in (64, 32)}, initialization_and_recent_ohlcv=rows[max(0, bar-cases['IVP']['nSamples']+1):bar+1])
            item['ivp'][field] = detail
        item['ivp']['unresolved'] = 'Peak/prominence selection uses retained profile history; boundary outputs and a recent window cannot prove the internal peak cause.'
        components = [index['STS_'+name] for name in ('M', 'F', 'D', 'W')]
        result_column = index['STS_S']
        params = cases['STS']
        weights = np.asarray([params[key] for key in ('WMMACD', 'WMFI', 'WDMIxADX', 'WWOI')])

        def composite(values, bits):
            f = np.float64 if bits == 64 else np.float32
            terms = values.astype(f)*weights.astype(f)
            denominator = f(f(f(f(weights[0])+f(weights[1]))+f(weights[2]))+f(weights[3]))
            numerator = -terms[:, 0] if operators[0] == '-' else terms[:, 0].copy()
            for position, operator in enumerate(operators[1:], 1):
                numerator = numerator+terms[:, position] if operator == '+' else numerator-terms[:, position]
            value = numerator/denominator
            return np.asarray([f(round(float(v), 5)) if np.isfinite(v) else np.nan for v in value], dtype=np.float64)

        values = {bits: outputs[bits][symbol_index][:, components] for bits in (64, 32)}
        scores = {bits: outputs[bits][symbol_index, :, result_column] for bits in (64, 32)}
        reconstructed = {bits: composite(values[bits], bits) for bits in (64, 32)}
        paired = np.isfinite(scores[64]) & np.isfinite(scores[32])
        sign_positions = np.flatnonzero(paired & (np.sign(scores[64]) != np.sign(scores[32])))
        item['sts'] = dict(source='short_term_scalar/analysis.cu',
            component_reconstruction_unequal={str(bits): int(np.count_nonzero(~(
                (reconstructed[bits] == scores[bits]) | (np.isnan(reconstructed[bits]) & np.isnan(scores[bits])))))
                for bits in (64, 32)}, sign_differences=int(len(sign_positions)), first_sign_difference=None,
            local_component_substitution={},
            caveat='Substituting emitted components measures local sensitivity only; it does not replay state or prove a unique cause.')
        common64 = composite(values[64], 64)
        for position, name in enumerate(('M', 'F', 'D', 'W')):
            substituted = values[64].copy()
            substituted[:, position] = values[32][:, position]
            control = composite(substituted, 64)
            item['sts']['local_component_substitution'][name] = dict(
                sign_changes_from_fp64=int(np.count_nonzero(paired & (np.sign(control) != np.sign(common64)))),
                max_abs_score_delta=float(np.max(np.abs(control[paired]-common64[paired]))) if paired.any() else None)
        if len(sign_positions):
            bar = int(sign_positions[0])
            weighted_delta = (values[32][bar]-values[64][bar])*weights
            for position, operator in enumerate(operators):
                if operator == '-':
                    weighted_delta[position] = -weighted_delta[position]
            item['sts']['first_sign_difference'] = dict(event(bar),
                components={str(bits): dict(zip(('M', 'F', 'D', 'W'), map(float, values[bits][bar]))) for bits in (64, 32)},
                gpu_scores={str(bits): float(scores[bits][bar]) for bits in (64, 32)},
                weighted_component_delta=dict(zip(('M', 'F', 'D', 'W'),
                    (weighted_delta/weights.sum()).tolist())))
        evidence[symbol] = item
    return evidence


class Stage8IndicatorErrorTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('ATM_STAGE8_CAUSES') == 'confirm',
                         'Explicit opt-in stage-8 branch causes only; no partition reruns')
    def test_branch_causes_only(self):
        """Two fresh full histories; independent controls never alter GPU inputs."""
        import psutil
        from test_gpu_indicator_profile import settings
        from test_optimizer_scale import PublicMarketReplayTests, _ARCHIVE, _START

        self.assertTrue(torch.cuda.is_available(), 'CUDA required; no CPU fallback')
        symbols, raw, precisions = PublicMarketReplayTests()._markets()
        selected = ('MFI', 'DMIxADX', 'PSAR', 'IVP', 'STS')
        cases = {code: copy.deepcopy(settings()[code]) for code in selected}
        cases['IVP'] = dict(nSamples=30, gammaFactor=.05, deltaFactor=1., prominence=.1, distance=5, height=.5)
        specs = tuple(FeatureSpec(code+'_'+field, 0, 'indicator', field, code,
                      tuple(params.items()), closed=True) for code, params in cases.items()
                      for field in get_plugin(code).FIELDS)
        outputs, timings = {}, {}
        for bits in (64, 32):
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            begin = time.perf_counter()
            stream = StreamingAnalysis(precisions, dict.fromkeys(symbols, specs), precision=bits, engine_precision=bits)
            try:
                prepared = stream.prepare(raw)
                torch.cuda.synchronize()
                elapsed = time.perf_counter()-begin
                outputs[bits] = prepared.features.cpu().numpy().astype(np.float64)
                timings[str(bits)] = dict(wall_seconds=elapsed, kips=len(symbols)*10080/elapsed/1000,
                    includes_first_compile=True, rss_bytes=psutil.Process().memory_info().rss,
                    additional_peak_vram_bytes=torch.cuda.max_memory_allocated()-base)
                del prepared
            finally:
                stream.clear()
        with _ARCHIVE.open('rb') as source:
            digest = hashlib.file_digest(source, 'sha256').hexdigest()
        record = dict(archive=str(_ARCHIVE), archive_sha256=digest, start=_START, bars=10080,
            symbols=symbols, precisions=precisions, settings=cases, timings=timings,
            gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
            controls='Exact decimal price ticks compare strict branches only; no production input, formula or tolerance changes.',
            branches=_cause_evidence(raw, symbols, precisions, specs, outputs, cases, _START),
            output_comparison=_comparison(outputs[64], outputs[32], symbols, specs, _START))
        classifications = [record['branches'][s]['ivp']['nan_mismatch_classification'] for s in symbols]
        record['ivp_nan_mismatch_classification_totals'] = dict(
            affected_symbol_bars=sum(item['affected_bars'] for item in classifications),
            nan_mismatch_cells=sum(item['nan_mismatch_cells'] for item in classifications),
            classified_nan_mismatch_cells=sum(item['classified_nan_mismatch_cells'] for item in classifications),
            comparison_nan_mismatch_cells=sum(field['nan_mismatch'] for field in record['output_comparison'].values()
                                               if field['analysis'] == 'IVP'),
            groups={name: dict(symbol_bars=sum(item['groups'][name]['bars'] for item in classifications),
                nan_mismatch_cells=sum(item['groups'][name]['nan_mismatch_cells'] for item in classifications))
                for name in classifications[0]['groups']})
        path = DEFAULT_ARCHIVE.parent/('stage8_indicator_causes_'+str(time.time_ns())+'.json')
        payload = json.dumps(record, default=lambda value: value.item(), allow_nan=False, separators=(',', ':'))
        with path.open('x', encoding='utf-8') as handle:
            handle.write(payload)
        print('STAGE8_INDICATOR_CAUSES', path.name, json.dumps({s: dict(
            mfi_branch_differences=v['mfi']['differing_branches'], dmi_branch_differences=v['dmi']['differing_branches'],
            tick_breaks_fp64={name: v[name]['tick_strict_ties_break_fp64'] for name in ('mfi', 'dmi')},
            psar_first_reversal=v['psar']['first_reversal_difference']['bar'] if v['psar']['first_reversal_difference'] else None,
            ivp_missing={name: v['ivp'][name]['missing_position_differences'] for name in ('NB4', 'NB5')},
            sts_sign_differences=v['sts']['sign_differences']) for s, v in record['branches'].items()}), flush=True)

    @unittest.skipUnless(os.environ.get('ATM_STAGE8_INDICATORS') == 'confirm',
                         'Explicit opt-in frozen-market stage-8 investigation')
    def test_frozen_week_precision_and_execution_paths(self):
        import psutil
        from test_gpu_indicator_profile import settings
        from test_optimizer_scale import PublicMarketReplayTests, _ARCHIVE, _START

        self.assertTrue(torch.cuda.is_available(), 'CUDA required; no CPU fallback')
        bars, day = 10080, 1440
        symbols, raw, precisions = PublicMarketReplayTests()._markets()
        start = _START
        with _ARCHIVE.open('rb') as source:
            archive_id = hashlib.file_digest(source, 'sha256').hexdigest()
        cases = copy.deepcopy(settings())
        del cases['NNA']
        cases['IVP'] = dict(nSamples=30, gammaFactor=.05, deltaFactor=1.,
                            prominence=.1, distance=5, height=.5)
        self.assertEqual(len(cases), 16)
        specs = tuple(FeatureSpec(code+'_'+field, 0, 'indicator', field, code,
                      tuple(params.items()), closed=True)
                      for code, params in cases.items() for field in get_plugin(code).FIELDS)
        expected = tuple(range(start, start+bars*60, 60))
        for tables in raw.values():
            for table in tables.values():
                self.assertEqual(tuple(table), expected)
        record = dict(archive=str(_ARCHIVE), archive_sha256=archive_id, symbols=symbols, bars=bars,
            interval_seconds=60, start=start, settings=cases, precisions=precisions,
            source_digest=hashlib.sha256(repr(raw).encode()).hexdigest(),
            gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
            comparison='FP64 reference versus FP32; no precision-specific formula changes',
            warmup_bars=128, repeats=1, timings={}, comparisons={},
            historical_fp16_vs_fp32=dict(source='GPU_SIMULATION_BENCHMARK.md:1006-1017',
                comparable_to_current=False, reason='Historical true FP16 implementation predates common FP32 minimum.',
                relative_l2_percent=dict(MST=86.53809, STS=53.63207, MMACD=124.78994),
                SWING_validity_difference=974),
            limitations=['Single warmed run per path; throughput is not a statistical benchmark.',
                'No CPU simulator, NNA, strategy, orders, balances or rankings in this scoped test.',
                'Single-symbol execution comparison covers BTCUSDT as a representative packed job.',
                'Rounded-input residual includes coefficients and operation rounding; not accumulation alone.'])
        process = psutil.Process()

        def run(data, bits, chunk, label, order=symbols, columns=specs, length=bars):
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            rss = process.memory_info().rss
            begin = time.perf_counter()
            stream = StreamingAnalysis({s: precisions[s] for s in order},
                dict.fromkeys(order, columns), precision=bits, engine_precision=max(32, bits))
            outputs, elapsed = [], 0.
            try:
                for offset in range(0, length, chunk):
                    low, high = start+offset*60, start+min(offset+chunk, length)*60
                    block = {s: {t: {k: v for k, v in table.items() if low <= k < high}
                                 for t, table in data[s].items()} for s in order}
                    torch.cuda.synchronize()
                    tick = time.perf_counter()
                    prepared = stream.prepare(block)
                    torch.cuda.synchronize()
                    elapsed += time.perf_counter()-tick
                    outputs.append(prepared.features.cpu().numpy().astype(np.float64))
                    del prepared
                    rss = max(rss, process.memory_info().rss)
                record['timings'][label] = dict(requested_bits=bits, effective_bits=stream.precision, chunk_bars=chunk,
                    symbols=len(order), prepare_seconds=elapsed,
                    wall_seconds=time.perf_counter()-begin,
                    kips=len(order)*length/elapsed/1000,
                    sampled_peak_rss_bytes=rss, process_peak_rss_bytes=getattr(process.memory_info(), 'peak_wset', None),
                    additional_peak_vram_bytes=torch.cuda.max_memory_allocated()-base,
                    peak_vram_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_vram_bytes=torch.cuda.max_memory_reserved())
                return np.concatenate(outputs, axis=1)
            finally:
                stream.clear()

        for bits in (64, 32):
            run(raw, bits, 128, 'warmup_'+str(bits), length=128)
        outputs = {bits: run(raw, bits, bars, 'full_'+str(bits)) for bits in (64, 32)}
        self.assertEqual(outputs[64].shape, (3, bars, len(specs)))
        record['comparisons']['precision'] = _comparison(outputs[64], outputs[32], symbols, specs, start)
        path_failures = []

        def compare_path(name, left, right):
            report = _comparison(left, right, symbols, specs, start)
            record['comparisons'][name] = report
            if any(field['unequal'] for field in report.values()):
                path_failures.append(name)

        raised = run(raw, 16, bars, 'requested16_effective32')
        compare_path('requested16_effective32', outputs[32], raised)

        for bits in (64, 32):
            daily = run(raw, bits, day, 'daily_'+str(bits))
            compare_path('daily_'+str(bits), outputs[bits], daily)
            reversed_output = run(raw, bits, bars, 'reordered_'+str(bits),
                                  order=tuple(reversed(symbols)), columns=tuple(reversed(specs)))
            compare_path('reordered_'+str(bits), outputs[bits], reversed_output[::-1, :, ::-1])
            # One representative symbol: same precision, isolated job vs packed batch.
            solo = run(raw, bits, bars, 'single_'+str(bits), order=symbols[:1])
            report = _comparison(outputs[bits][:1], solo, symbols[:1], specs, start)
            record['comparisons']['single_'+str(bits)] = report
            if any(field['unequal'] for field in report.values()):
                path_failures.append('single_'+str(bits))

        missing = copy.deepcopy(raw)
        missing_bars = (day-1, day, day+1, 2*day-1, 2*day)
        for symbol in symbols:
            for bar in missing_bars:
                stamp = start+bar*60
                for target, columns in (('kline', (3, 4, 5)), ('depth', (6,)),
                                        ('aggTrade', (6,)), ('metric', (2,))):
                    row = list(missing[symbol][target][stamp])
                    for column in columns:
                        row[column] = None
                    missing[symbol][target][stamp] = row
        record['missing_value_bars'] = missing_bars
        missing_outputs = {}
        for bits in (64, 32):
            full = run(missing, bits, bars, 'missing_full_'+str(bits))
            chunked = run(missing, bits, day, 'missing_daily_'+str(bits))
            compare_path('missing_partition_'+str(bits), full, chunked)
            missing_outputs[bits] = full
        record['comparisons']['missing_precision'] = _comparison(
            missing_outputs[64], missing_outputs[32], symbols, specs, start)
        # Actual absent timestamps are rejected before execution; record both paths.
        record['absent_timestamp'] = {}
        gap = start+day*60
        for bits in (64, 32):
            for chunked in (False, True):
                stream = StreamingAnalysis(precisions, dict.fromkeys(symbols, specs), precision=bits)
                try:
                    if chunked:
                        prefix = {s: {t: {k: v for k, v in table.items() if k < gap}
                                      for t, table in raw[s].items()} for s in symbols}
                        stream.prepare(prefix)
                    block = {s: {t: {k: v for k, v in table.items()
                                     if (k > gap if chunked else k != gap)}
                                 for t, table in raw[s].items()} for s in symbols}
                    key = str(bits)+'_'+str(chunked)
                    try:
                        stream.prepare(block)
                    except ValueError as caught:
                        record['absent_timestamp'][key] = str(caught)
                        if 'contiguous and nonoverlapping' not in str(caught):
                            path_failures.append('unexpected_gap_error_'+key)
                    else:
                        record['absent_timestamp'][key] = 'UNEXPECTED ACCEPTANCE'
                        path_failures.append('gap_accepted_'+key)
                finally:
                    stream.clear()

        rounded = run(_rounded_inputs(raw), 64, bars, 'rounded_input_fp64')
        record['comparisons']['input_representation_only'] = _comparison(outputs[64], rounded, symbols, specs, start)
        record['comparisons']['remaining_arithmetic_and_parameters'] = _comparison(rounded, outputs[32], symbols, specs, start)
        details = {}
        for spec in specs:
            if spec.analysis not in ('MMACD', 'MST', 'STS', 'SWING', 'IVP'):
                continue
            field = record['comparisons']['precision'][spec.name]
            for kind in ('first_difference', 'first_sign_difference', 'first_nan_difference'):
                event = field[kind]
                if event is None:
                    continue
                symbol, bar = event['symbol'], event['bar']
                col, row = specs.index(spec), symbols.index(symbol)
                detail = dict(event, parameters=cases[spec.analysis],
                    rounded_input_fp64=_number(rounded[row, bar, col]),
                    output_distance_from_zero_fp64=abs(event['reference']) if event['reference'] is not None else None,
                    output_distance_from_zero_fp32=abs(event['actual']) if event['actual'] is not None else None,
                    price_rounding_quantum=10.**(-precisions[symbol]['price']),
                    raw_kline_context=[raw[symbol]['kline'][start+i*60]
                                       for i in range(max(0, bar-3), bar+1)])
                detail['ohlc_fp32_representation'] = [dict(column=i, original=_number(v),
                    fp32=_number(np.float32(v)), ulp32=float(abs(np.spacing(np.float32(v)))))
                    for i, v in enumerate(raw[symbol]['kline'][start+bar*60])
                    if 2 <= i <= 5 and v is not None]
                ref, actual, control = event['reference'], event['actual'], detail['rounded_input_fp64']
                detail['rounded_input_control_equal_to_reference'] = control == ref
                detail['rounded_input_control_equal_to_fp32'] = control == actual
                if ref is not None and actual is not None and control is not None:
                    detail['input_representation_delta'] = control-ref
                    detail['remaining_parameter_and_operation_delta'] = actual-control
                if spec.analysis == 'SWING':
                    detail['source_order_boundary_trace'] = {str(bits): _swing_boundary(
                        raw, symbol, bar, bits, cases['SWING']['swingRange']) for bits in (64, 32)}
                    detail['trace_caveat'] = 'Source-order diagnostic; compare replayed_output with GPU fields before attributing cause.'
                details[spec.name+'_'+kind] = detail
        record['first_event_diagnostics'] = details
        record['execution_path_failures'] = path_failures
        path = DEFAULT_ARCHIVE.parent/('stage8_indicators_'+str(time.time_ns())+'.json')
        with path.open('x', encoding='utf-8') as handle:
            json.dump(record, handle, allow_nan=False, separators=(',', ':'))
        print('STAGE8_INDICATORS', path.name, json.dumps(dict(
            symbols=symbols, bars=bars, path_failures=path_failures,
            differing_fields=sum(bool(v['unequal']) for v in record['comparisons']['precision'].values()),
            timings={name: value['prepare_seconds'] for name, value in record['timings'].items()})), flush=True)
        self.assertFalse(path_failures, 'Same-precision execution paths diverged; inspect '+str(path))
