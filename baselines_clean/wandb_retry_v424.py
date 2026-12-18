"""Retry transient SDK initialization while retaining the existing scalar spool."""
import time
from baselines_clean.v419_wandb_three_sections import ThreeSectionWandb


class RetryingThreeSectionV424(ThreeSectionWandb):
    def __init__(self, *args, clock=None, **kwargs):
        self._v424_args = args
        self._v424_kwargs = dict(kwargs)
        self._v424_clock = clock or time.monotonic
        self._v424_failures = 0
        self._v424_closed = False
        self._v424_next_retry = self._v424_clock() + 30.
        super().__init__(*args, **kwargs)

    def retry_failed_delivery(self):
        if self._v424_closed:
            return False
        if self.run is None and self._v424_clock() >= self._v424_next_retry:
            self._v424_failures += 1
            self._v424_next_retry = self._v424_clock() + min(900., 30.*2**min(self._v424_failures, 5))
            retry = dict(self._v424_kwargs)
            # Rollback pruning belongs to initial resume, never a live reconnect.
            retry.pop('training_resume_step', None)
            ThreeSectionWandb.__init__(self, *self._v424_args, **retry)
        return super().retry_failed_delivery()

    def close(self):
        if self._v424_closed:
            return
        if self.run is None:
            self._v424_next_retry = self._v424_clock()
            self.retry_failed_delivery()
        super().close()
        self._v424_closed = True
