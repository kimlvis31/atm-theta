from .base import IndicatorEquivalenceCase


class NESParallelTests(IndicatorEquivalenceCase):
    def test_independent_stages_and_continuation_match_serial(self):
        self.compare((('NES', {'nSamples': 13}),))
