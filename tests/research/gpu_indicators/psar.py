from .base import IndicatorEquivalenceCase


class PSARParallelTests(IndicatorEquivalenceCase):
    def test_reversal_state_and_continuation_match_serial(self):
        self.compare((('PSAR', {'start': .02, 'acceleration': .02, 'maximum': .2}),))
