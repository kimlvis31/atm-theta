from .base import IndicatorEquivalenceCase


class MMACDParallelTests(IndicatorEquivalenceCase):
    def test_mmacd_independent_mas_and_repeated_pairs_match_serial(self):
        periods = list(range(2, 12))
        cases = (
            ('MMACD', {'signal_nSamples': 4, 'activatedMAs': [3, 5, 5, 17],
                       'activatedMAPairs': [(3, 5), (5, 17), (5, 17)], 'maxMANSamples': 17}),
            ('MMACD', {'signal_nSamples': 3, 'activatedMAs': periods,
                       'activatedMAPairs': [(left, right) for index, left in enumerate(periods) for right in periods[index + 1:]],
                       'maxMANSamples': max(periods)}))
        self.compare(cases)
