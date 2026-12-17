"""Exercise FP32/int reset and every binary16 value on the actual CPU."""
import numpy as np
import warp as wp


@wp.kernel
def integer_reset(mask: wp.array(dtype=wp.uint8), values: wp.array(dtype=wp.int32)):
    i = wp.tid()
    if mask[i] != wp.uint8(0):
        values[i] = -1


@wp.kernel
def convert(a: wp.array(dtype=wp.float32), b: wp.array(dtype=wp.float16),
            c: wp.array(dtype=wp.float32)):
    i = wp.tid()
    b[i] = wp.float16(a[i])
    c[i] = wp.float32(b[i])


@wp.kernel
def expand(a: wp.array(dtype=wp.float16), b: wp.array(dtype=wp.float32)):
    i = wp.tid()
    b[i] = wp.float32(a[i])


def main():
    wp.init()
    mask = wp.array(np.ones(1000, dtype=np.uint8), device='cpu')
    values = wp.zeros(1000, dtype=wp.int32, device='cpu')
    wp.launch(integer_reset, 1000, inputs=[mask, values], device='cpu')
    np.testing.assert_equal(values.numpy(), np.full(1000, -1, dtype=np.int32))
    rng = np.random.default_rng(44)
    x = np.concatenate([rng.uniform(-65504, 65504, 10000).astype(np.float32),
        np.array([0., -0., np.inf, -np.inf, np.nan, 2**-24, 2**-25,
                  65520., 1.00048828125], np.float32)])
    a = wp.array(x, device='cpu')
    b = wp.zeros(len(x), dtype=wp.float16, device='cpu')
    c = wp.zeros(len(x), dtype=wp.float32, device='cpu')
    wp.launch(convert, len(x), inputs=[a, b, c], device='cpu')
    with np.errstate(over='ignore', invalid='ignore'):
        expected = x.astype(np.float16).astype(np.float32)
    np.testing.assert_equal(c.numpy(), expected)
    # Check signed zero and all finite payloads bitwise; NaN payloads may quiet.
    finite = np.isfinite(expected)
    np.testing.assert_equal(c.numpy()[finite].view(np.uint32), expected[finite].view(np.uint32))
    half = np.arange(65536, dtype=np.uint16).view(np.float16)
    a = wp.array(half, dtype=wp.float16, device='cpu')
    result = wp.zeros(len(half), dtype=wp.float32, device='cpu')
    wp.launch(expand, len(half), inputs=[a, result], device='cpu')
    np.testing.assert_equal(result.numpy(), half.astype(np.float32))
    print('CPU_NOAVX_VERIFY_PASS: 1000 integer resets, 10009 float-to-half,'
          ' all 65536 half-to-float patterns', flush=True)


if __name__ == '__main__':
    main()
