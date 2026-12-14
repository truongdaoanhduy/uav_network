"""Small but positive DS normalizers are not total conflict."""
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.kernels.mission_v79_ds import _combine_ds_masses_v395


@wp.kernel
def combine(output: wp.array2d(dtype=wp.float32), eps: float):
    m = _combine_ds_masses_v395(wp.vec3(1., 0., eps), wp.vec3(0., 1., eps))
    for k in range(3):
        output[0, k] = m[k]


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('eps', [1e-15, 1e-25, 1e-35])
def test_positive_conflict_normalizer_retains_balanced_evidence(device, eps):
    if device.startswith('cuda') and not wp.is_cuda_available():
        pytest.skip('CUDA required')
    out = wp.zeros((1, 3), dtype=wp.float32, device=device)
    wp.launch(combine, 1, [out, eps], device=device)
    np.testing.assert_allclose(out.numpy()[0], [.5, .5, eps / 2.], atol=1e-6)


@pytest.mark.parametrize('eps', [1e-15, 1e-25, 1e-35])
def test_cpu_oracle_retains_small_positive_normalizer(eps):
    from zhang_xue.belief.dempster_shafer import combine_ds_masses
    out = combine_ds_masses([1., 0., eps], [0., 1., eps])
    np.testing.assert_allclose(out, [.5, .5, eps / 2.], atol=1e-6)
