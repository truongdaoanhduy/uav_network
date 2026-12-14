"""Goodput needs a positive measurement window; never synthesize one microsecond."""
import pytest
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.metrics_v312 import read_neighbor82_gcs_metrics_v381


@pytest.mark.parametrize("elapsed",[0,1_000_000])
def test_goodput_reports_undefined_zero_window_and_actual_positive_window(elapsed):
    net=WarpCompressedRadioNetworkV67(1,num_uavs=6,device="cpu",
        routing_profile="neighbor82",neighbor82_v377=True,
        enable_peer_telemetry=True,pdr_cohort_v308_optin=True)
    net.dims.enable_pdr_audit=1
    net.reset()
    net.data["stats_gcs_delivery_bits_v312"].fill_(2048)
    net.data["mission_epoch_us"].fill_(0)
    net.data["now"].fill_(elapsed)
    row=read_neighbor82_gcs_metrics_v381(net)["rows"][0]
    if elapsed==0:
        assert row["window_goodput_kbps"] is None
    else:
        assert row["window_goodput_kbps"] == pytest.approx(2.048)
