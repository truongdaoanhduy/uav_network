"""Retry transient SDK initialization while retaining the existing scalar spool."""
import time
from baselines_clean.v419_actor_bank import _atomic_json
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
        self._v424_connected = self.run is not None

    def retry_failed_delivery(self):
        if self._v424_closed:
            return False
        if self.run is None and self._v424_clock() >= self._v424_next_retry:
            self._v424_failures += 1
            self._v424_next_retry = self._v424_clock() + min(900., 30.*2**min(self._v424_failures, 5))
            cleared_pending = False
            if (not self._v424_connected and self.data.get('last_training_step') == -1
                    and self.data.get('last_evaluation_step') == -1
                    and not self.data.get('test_published')
                    and self.data.get('delivery_pending')):
                self.data['delivery_pending'] = False
                _atomic_json(self.path, self.data)
                cleared_pending = True
            retry = dict(self._v424_kwargs)
            # Rollback pruning belongs to initial resume, never a live reconnect.
            retry.pop('training_resume_step', None)
            # Clear stale failure flag so __init__'s replay_spool() replays all rows on reconnect.
            self._delivery_retry_pending_v421 = False
            try:
                ThreeSectionWandb.__init__(self, *self._v424_args, **retry)
            finally:
                if cleared_pending and self.run is None:
                    self.data['delivery_pending'] = True
                    _atomic_json(self.path, self.data)
            self._v424_connected = self._v424_connected or (self.run is not None)
            if self.run is not None:
                return not getattr(self, '_delivery_retry_pending_v421', False)
        return super().retry_failed_delivery()

    def close(self):
        if self._v424_closed:
            return
        if self.run is None:
            self._v424_next_retry = self._v424_clock()
            self.retry_failed_delivery()
        super().close()
        self._v424_closed = True
