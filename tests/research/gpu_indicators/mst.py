from .base import IndicatorEquivalenceCase
import unittest
from test_gpu_analysis import PROJECT


class MSTParallelTests(IndicatorEquivalenceCase):
    @unittest.skipUnless((PROJECT / 'sys/data/common/market-analysis/market_sentiment/analysis.cu').is_file(),
                         'Private MST CUDA source unavailable')
    def test_strengths_and_continuation_match_serial(self):
        self.compare((('MST', {'nSamples': 5}), ('MST', {'nSamples': 63})))
