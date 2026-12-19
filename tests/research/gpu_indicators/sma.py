from .base import IndicatorEquivalenceCase


class SMAParallelTests(IndicatorEquivalenceCase):
    def test_feedback_seed_recovery_matches_serial(self):
        self.compare(tuple(('SMA', {'nSamples': n}) for n in (5, 63)))
