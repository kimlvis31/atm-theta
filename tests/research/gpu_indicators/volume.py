from .base import IndicatorEquivalenceCase
from test_gpu_analysis import marketRows


class VolumeParallelTests(IndicatorEquivalenceCase):
    def test_all_fields_and_missing_recovery_match_serial(self):
        rows = marketRows(bars = 1024, missing = True)
        for index in (0, 1, 19, 20, 28, 83, 127, 128, 510, 511, 512, 600):
            for column in range(7, 11):
                rows['kline'][index * 60][column] = None
        self.compare(tuple(('VOL', {'nSamples': 17, 'MAType': kind})
                           for kind in ('SMA', 'WMA', 'EMA')), rows = rows)
