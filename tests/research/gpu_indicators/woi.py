from .base import IndicatorEquivalenceCase


class WOIParallelTests(IndicatorEquivalenceCase):
    def test_independent_stages_and_continuation_match_serial(self):
        self.compare((('WOI', {'nSamples': 13}),))
