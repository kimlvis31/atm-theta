from .base import IndicatorEquivalenceCase


class DMIxADXParallelTests(IndicatorEquivalenceCase):
    def test_independent_stages_and_continuation_match_serial(self):
        self.compare((('DMIxADX', {'nSamples': 13}),))
