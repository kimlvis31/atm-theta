"""Short day/week continuation witnesses; preserve the separate CPU cache identity."""
import unittest
import torch
import test_gpu_regression_causality as causality
from test_gpu_analysis import PRECISIONS, marketRows


SYMBOLS = causality.SYMBOLS


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required; boundary coverage is unavailable')
class BoundaryCausalityTests(unittest.TestCase):
    _equal = causality.GPUCausalityTests._equal
    _changed = causality.GPUCausalityTests._changed

    def test_day_and_week_chunk_boundaries_preserve_prior_outputs_during_higher_bar_updates(self):
        from common import constants
        from research.core.simulation.gpu.streaming import StreamingAnalysis
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        specs=(FeatureSpec('raw_sma',0,'indicator','SMA','SMA',(('nSamples',5),)),
            FeatureSpec('raw_ema',0,'indicator','EMA','EMA',(('nSamples',5),)),
            FeatureSpec('five_closed',constants.KLINE_INTERVAL_ID_5m,'kline',5),
            FeatureSpec('five_forming',constants.KLINE_INTERVAL_ID_5m,'kline',5,closed=False),
            FeatureSpec('day_closed',constants.KLINE_INTERVAL_ID_1d,'kline',5),
            FeatureSpec('day_forming',constants.KLINE_INTERVAL_ID_1d,'kline',5,closed=False))
        for days in (1,7):
            with self.subTest(preceding_days=days):
                boundary=days*1440
                # Real dense minutes precede each boundary; no timestamp jump
                # or replacement of the production continuation is involved.
                rows=marketRows(boundary+8)['kline']
                before={s:{'kline':{t:row for t,row in rows.items() if t<boundary*60}} for s in SYMBOLS}
                engines=[StreamingAnalysis(dict.fromkeys(SYMBOLS,PRECISIONS),dict.fromkeys(SYMBOLS,specs),
                    precision=32,max_bytes=128*1024*1024) for _ in range(2)]
                retained=[[],[]]
                try:
                    for index,engine in enumerate(engines):
                        output=engine.prepare(before).features
                        retained[index].append((output,output.clone()))
                    self._equal(retained[0][0][0],retained[1][0][0],'identical completed preceding interval')
                    for first,last in ((0,3),(3,5),(5,8)):
                        actual=[]
                        for variant,engine in enumerate(engines):
                            piece={s:{'kline':{t:list(row) for t,row in rows.items()
                                if (boundary+first)*60<=t<(boundary+last)*60}} for s in SYMBOLS}
                            if variant:
                                for timestamp,row in piece[SYMBOLS[0]]['kline'].items():
                                    offset=timestamp//60-boundary
                                    factor=1.3+.02*offset if offset<3 else 1.8+.03*offset
                                    for column in range(2,6):row[column]*=factor
                            output=engine.prepare(piece).features
                            actual.append(output)
                            # Both the completed long interval and each earlier
                            # forming observation must remain immutable.
                            for previous,snapshot in retained[variant]:
                                self._equal(previous,snapshot,'previous output after later minute/higher-bar update')
                            retained[variant].append((output,output.clone()))
                        self._equal(actual[0][1],actual[1][1],'untouched symbol after day/week boundary')
                        self._changed(actual[0][0,:,:2],actual[1][0,:,:2],'new SMA/EMA continuation')
                        for column in (3,5):
                            self._changed(actual[0][0,:,column],actual[1][0,:,column],'new forming higher close')
                        self._equal(actual[0][0,:,4],actual[1][0,:,4],'last completed daily close')
                        if first==0:
                            self._equal(actual[0][0,:,2],actual[1][0,:,2],'last completed five-minute close')
                        elif first==3:
                            self._changed(actual[0][0,-1:,2],actual[1][0,-1:,2],'newly completed five-minute close')
                finally:
                    for engine in engines:engine.clear()
        print('CAUSALITY_BOUNDARY_SCOPE two symbols; actual 1d/7d preceding histories; '
            'SMA/EMA and 5m/1d closed/forming prices; next 8 minutes in 3/2/3-minute chunks. '
            'No 17-module, account, optimizer or double-buffer day/week claim.',flush=True)
