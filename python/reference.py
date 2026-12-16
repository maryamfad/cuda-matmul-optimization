"""Float64 reference for C = A @ B and an error-bound based correctness check.

Tolerance model (Higham, "Accuracy and Stability of Numerical Algorithms", sec. 3.1):
for any summation order (with or without FMA), a float32 dot product of length K
satisfies

    |c_computed - c_exact| <= gamma(K) * sum_k |a_k| * |b_k|,
    gamma(K) = K*u / (1 - K*u),  u = 2^-24.

The per-element scale sum_k |a_k||b_k| is the matrix product |A| @ |B|. Unlike |C|,
it never collapses to zero through cancellation, so the check is meaningful for
every element. gamma(K + 1) is used to allow one extra rounding.
"""

from dataclasses import dataclass

import numpy as np

UNIT_ROUNDOFF_FP32 = 2.0 ** -24


def gamma(n, u=UNIT_ROUNDOFF_FP32):
    nu = n * u
    if nu >= 1.0:
        raise ValueError(f"gamma({n}) undefined: n*u = {nu} >= 1")
    return nu / (1.0 - nu)


def matmul_reference(a, b):
    """Exact-enough product in float64 (float32 -> float64 conversion is exact)."""
    return a.astype(np.float64) @ b.astype(np.float64)


@dataclass(frozen=True)
class ValidationResult:
    passed: bool
    k: int
    gamma: float
    max_ratio: float          # max |err| / tolerance; <= 1 means pass
    max_scaled_error: float   # max |err| / scale
    mean_scaled_error: float  # mean |err| / scale
    worst_index: tuple        # (row, col) of max_ratio
    num_failures: int


def check_result(a, b, c):
    """Compare a float32 result `c` against the float64 reference of `a @ b`."""
    if a.ndim != 2 or b.ndim != 2 or c.ndim != 2:
        raise ValueError("a, b and c must be 2-D")
    m, k = a.shape
    k_b, n = b.shape
    if k != k_b:
        raise ValueError(
            f"inner dimensions differ: A is {a.shape}, B is {b.shape}")
    if c.shape != (m, n):
        raise ValueError(f"C has shape {c.shape}, expected {(m, n)}")

    c_ref = matmul_reference(a, b)
    scale = np.abs(a).astype(np.float64) @ np.abs(b).astype(np.float64)
    g = gamma(k + 1)
    tolerance = g * scale
    err = np.abs(c.astype(np.float64) - c_ref)

    with np.errstate(divide="ignore", invalid="ignore"):
        # Zero scale means the exact result is 0: any nonzero error is a failure.
        ratio = np.where(tolerance > 0, err / tolerance,
                         np.where(err > 0, np.inf, 0.0))
        scaled = np.where(scale > 0, err / scale,
                          np.where(err > 0, np.inf, 0.0))

    # NaN/Inf in the result (e.g. uninitialized device memory) must fail.
    ratio = np.nan_to_num(ratio, nan=np.inf)
    scaled = np.nan_to_num(scaled, nan=np.inf)

    failures = ratio > 1.0
    worst = np.unravel_index(np.argmax(ratio), ratio.shape)

    return ValidationResult(
        passed=not failures.any(),
        k=k,
        gamma=g,
        max_ratio=float(ratio.max()),
        max_scaled_error=float(scaled.max()),
        mean_scaled_error=float(scaled.mean()),
        worst_index=(int(worst[0]), int(worst[1])),
        num_failures=int(failures.sum()),
    )


def format_result(r):
    status = "PASS" if r.passed else "FAIL"
    return "\n".join([
        f"Validation: {status}",
        f"  K                       : {r.k}",
        f"  gamma(K+1)              : {r.gamma:.3e}",
        f"  max |err| / tolerance   : {r.max_ratio:.3e}  (must be <= 1)",
        f"  max |err| / scale       : {r.max_scaled_error:.3e}",
        f"  mean |err| / scale      : {r.mean_scaled_error:.3e}",
        f"  worst element (row, col): {r.worst_index}",
        f"  failing elements        : {r.num_failures}",
    ])
