from .base import IndicatorEquivalenceCase


class EMAParallelTests(IndicatorEquivalenceCase):
    def test_feedback_seed_recovery_matches_serial(self):
        self.compare(tuple(('EMA', {'nSamples': n}) for n in (5, 63)))
