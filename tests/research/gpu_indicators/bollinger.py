from .base import IndicatorEquivalenceCase


class BollingerParallelTests(IndicatorEquivalenceCase):
    def test_bollinger_all_moving_averages_and_missing_window_carry_match_serial(self):
        cases = tuple(('BOL', {'nSamples': samples, 'MAType': kind, 'bandWidth': 2.})
                      for kind in ('SMA', 'WMA', 'EMA') for samples in (5, 63))
        self.compare(cases)
