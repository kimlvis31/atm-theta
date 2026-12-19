from .base import IndicatorEquivalenceCase


class TPDParallelTests(IndicatorEquivalenceCase):
    def test_ordered_totals_and_continuation_match_serial(self):
        self.compare((('TPD', {'viewLength': 3, 'nSamples': 5, 'nSamplesMA': 7}),
                      ('TPD', {'viewLength': 23, 'nSamples': 17, 'nSamplesMA': 13})))
