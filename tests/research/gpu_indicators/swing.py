from .base import IndicatorEquivalenceCase


class SwingParallelTests(IndicatorEquivalenceCase):
    def test_pivot_state_and_continuation_match_serial(self):
        self.compare((('SWING', {'swingRange': .015}),))
