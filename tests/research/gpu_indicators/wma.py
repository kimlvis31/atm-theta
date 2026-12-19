from .base import IndicatorEquivalenceCase


class WMAParallelTests(IndicatorEquivalenceCase):
    def test_feedback_seed_recovery_matches_serial(self):
        self.compare(tuple(('WMA', {'nSamples': n}) for n in (5, 63)))
