"""V173 regression: direct rollout initializes Warp before CUDA Torch stream."""
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def test_direct_runner_initializes_warp_runtime_before_stream():
    source=(ROOT/'scripts/gpu/run_v151_episode_rollout.py').read_text()
    # The V172 command-line runner reached stream_from_torch before wp.init,
    # producing AttributeError: NoneType.cuda_devices on Warp 1.18.
    init=source.index('wp.init()')
    stream=source.index('wp.stream_from_torch(')
    assert init < stream
