"""V422 network dispatch, preserving the validated runtime and buffer semantics."""
import numpy as np
import warp as wp
from zhang_xue.gpu.runtime_v67 import (
    UAVNETSIM_TX_POWER_W,UAVNETSIM_CCA_W,UAVNETSIM_NOISE_W,
    UAVNETSIM_SNR_TH_LIN,FAULT_GENERATION,
)

def network_step_v422(
    self,
    duration_us: int = 1_000_000,
    max_events: int = 4096,
    tx_power_w: float = UAVNETSIM_TX_POWER_W,
    cca_threshold_w: float = UAVNETSIM_CCA_W,
    noise_w: float = UAVNETSIM_NOISE_W,
    snr_threshold: float = UAVNETSIM_SNR_TH_LIN,
    check_host_guards: bool = True,
    failed=None,
    clear_accumulators: bool = True,
    event_budget_baseline = None,
) -> None:
    from baselines_clean.events_v422 import step_v422 as step_v67, step_v422_unfailed as step_v67_unfailed
    if type(duration_us) is not int or duration_us <= 0 or duration_us >= 2_000_000_000:
        raise ValueError("duration_us must be positive int32 microseconds")
    if type(max_events) is not int or max_events <= 0:
        raise ValueError("max_events must be a positive integer")
    for name, value in (("tx_power_w", tx_power_w), ("cca_threshold_w", cca_threshold_w),
                        ("noise_w", noise_w), ("snr_threshold", snr_threshold)):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if check_host_guards and np.any(self.data["now"].numpy().astype(np.int64) + duration_us >= 2_000_000_000):
        raise OverflowError("Network event clock approaching NEVER_US int32 sentinel")
    if type(clear_accumulators) is not bool or (not clear_accumulators and failed is None):
        raise ValueError('clear_accumulators=False requires explicit failed mask')
    if not clear_accumulators and event_budget_baseline is None:
        raise ValueError('sliced MAC steps require a shared event_budget_baseline')
    if event_budget_baseline is not None and (not isinstance(event_budget_baseline, wp.array)
            or event_budget_baseline.shape != (self.envs,)
            or event_budget_baseline.dtype != wp.int32
            or event_budget_baseline.device != wp.get_device(self.device)):
        raise ValueError('event_budget_baseline must be CPU/device-local int32[envs]')
    # One billed accumulator window has one PA base power. Do not
    # mix slices with different base TX powers without settling the window.
    if not clear_accumulators and hasattr(self,'_window_tx_power_w') and abs(
            float(tx_power_w)-self._window_tx_power_w)>1.e-12:
        raise ValueError('tx_power_w must remain constant within one billing window (clear_accumulators=False)')
    if clear_accumulators:
        self._window_tx_power_w=float(tx_power_w)
    inputs = [self.state, self.dims, int(duration_us), int(max_events),
              float(tx_power_w), float(cca_threshold_w), float(noise_w), float(snr_threshold)]
    kernel = step_v67
    if failed is not None:
        kernel = step_v67_unfailed
        if event_budget_baseline is None:
            # Backwards compatible single-window budget; no host readback.
            event_budget_baseline = self.data['event_count']
        inputs.extend((failed, int(clear_accumulators), event_budget_baseline))
    else:
        self.data["tx_airtime"].zero_()
        self.data["hello_extra_energy_j"].zero_()
        self.data["data_extra_energy_j"].zero_()
        self.data["ack_extra_energy_j_v392"].zero_()
        self.data["data_tx_airtime_us"].zero_()
        self.data["rx_decoded_airtime_us"].zero_()
        self.data["tx_union_airtime_us_v388"].zero_()
        self.data["radio_listen_energy_j"].zero_()
        self.data["hello_tx_airtime_us"].zero_()
    wp.launch(kernel, dim=self.envs, inputs=inputs, device=self.device)
    if check_host_guards:
        faults = self.data["overflow"].numpy()
        if np.any(faults == FAULT_GENERATION):
            raise ValueError("EWMA sensing generations must be strictly increasing per source/cell; reset invalid environments")
        if np.any(faults):
            raise RuntimeError("Warp packet-event budget exceeded; invalid transition blocked")
