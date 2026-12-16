"""Self-tests for matrix I/O and the correctness checker.

Run from the project root:
    python python/test_reference.py
"""

import tempfile
from pathlib import Path

import numpy as np

from generate import generate_inputs
from matrix_io import read_matrix, write_matrix
from reference import check_result, gamma, matmul_reference

PASS_SHAPES = [(1, 1, 1), (64, 64, 64), (1000, 777, 513), (128, 2048, 128)]


def require(condition, message):
    # Not `assert`: assertions are stripped when Python runs with -O.
    if not condition:
        raise AssertionError(message)


def expect_value_error(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError(f"{fn.__name__} did not raise ValueError")


# ---------------------------------------------------------------- matrix I/O --

def test_roundtrip_is_exact():
    a, _ = generate_inputs(37, 53, 1, seed=1)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "m.bin"
        write_matrix(path, a)
        size = path.stat().st_size
        back = read_matrix(path)
    require(size == 12 + a.size * 4, f"unexpected file size {size}")
    require(back.dtype == np.float32, f"dtype {back.dtype}")
    require(back.shape == a.shape, f"shape {back.shape}")
    require(np.array_equal(back, a), "values changed in round trip")


def test_rejects_bad_files():
    a, _ = generate_inputs(4, 4, 4, seed=0)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        good = tmp / "good.bin"
        write_matrix(good, a)

        bad_magic = tmp / "bad_magic.bin"
        bad_magic.write_bytes(b"XXXX" + good.read_bytes()[4:])
        expect_value_error(read_matrix, bad_magic)

        truncated = tmp / "truncated.bin"
        truncated.write_bytes(good.read_bytes()[:-4])
        expect_value_error(read_matrix, truncated)

        no_header = tmp / "no_header.bin"
        no_header.write_bytes(b"MTR")
        expect_value_error(read_matrix, no_header)


def test_rejects_float64():
    try:
        write_matrix(Path(tempfile.gettempdir()) /
                     "unused.bin", np.zeros((2, 2)))
    except TypeError:
        return
    raise AssertionError("float64 input was accepted")


# ------------------------------------------------------ correctness checker --

def test_numpy_float32_passes():
    for m, k, n in PASS_SHAPES:
        a, b = generate_inputs(m, k, n, seed=0)
        c = a @ b  # float32 BLAS result: a correct but inexact implementation
        r = check_result(a, b, c)
        print(f"    {m}x{k}x{n}: max ratio {r.max_ratio:.3e}, "
              f"mean scaled error {r.mean_scaled_error:.3e}")
        require(
            r.passed, f"{m}x{k}x{n}: correct result rejected (ratio {r.max_ratio})")


def test_single_corrupted_element_fails():
    m, k, n = 200, 300, 100
    a, b = generate_inputs(m, k, n, seed=2)
    c = (a @ b).copy()
    i, j = 123, 45
    scale_ij = float(np.abs(a[i, :]).astype(np.float64)
                     @ np.abs(b[:, j]).astype(np.float64))
    # Only 10x the allowed error, far smaller than a typical indexing bug.
    c[i, j] = np.float32(matmul_reference(a, b)[i, j] +
                         10 * gamma(k + 1) * scale_ij)
    r = check_result(a, b, c)
    require(not r.passed, "corrupted result accepted")
    require(r.worst_index == (i, j),
            f"worst element {r.worst_index}, expected {(i, j)}")
    require(r.num_failures == 1, f"{r.num_failures} failures, expected 1")


def test_transposed_b_fails():
    a, b = generate_inputs(128, 128, 128, seed=3)
    r = check_result(a, b, a @ b.T)  # typical indexing bug
    require(not r.passed, "A @ B.T accepted as A @ B")


def test_nan_fails():
    a, b = generate_inputs(16, 16, 16, seed=4)
    c = (a @ b).copy()
    c[3, 7] = np.nan
    r = check_result(a, b, c)
    require(not r.passed, "NaN accepted")
    require(r.worst_index == (3, 7),
            f"worst element {r.worst_index}, expected (3, 7)")


def test_zero_row_handled():
    a, b = generate_inputs(8, 8, 8, seed=5)
    a[2, :] = 0.0
    r = check_result(a, b, a @ b)
    require(r.passed, "exact zero row rejected")


def test_shape_mismatch_raises():
    a, b = generate_inputs(8, 6, 4, seed=6)
    expect_value_error(check_result, a, b, np.zeros((4, 8), dtype=np.float32))


TESTS = [
    test_roundtrip_is_exact,
    test_rejects_bad_files,
    test_rejects_float64,
    test_numpy_float32_passes,
    test_single_corrupted_element_fails,
    test_transposed_b_fails,
    test_nan_fails,
    test_zero_row_handled,
    test_shape_mismatch_raises,
]


def main():
    failed = 0
    for test in TESTS:
        try:
            test()
            print(f"PASS  {test.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {test.__name__}: {e}")
    print(f"\n{len(TESTS) - failed}/{len(TESTS)} tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
