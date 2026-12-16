"""Generate random input matrices A (M x K) and B (K x N) for the GPU programs."""

import argparse
from pathlib import Path

import numpy as np

from matrix_io import write_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def generate_inputs(m, k, n, seed):
    """Return float32 matrices A (m x k) and B (k x n), uniform in [-1, 1].

    Mixed signs keep dot products small and exercise cancellation,
    which makes the accuracy check more demanding.
    """
    rng = np.random.default_rng(seed)
    a = rng.uniform(-1.0, 1.0, size=(m, k)).astype(np.float32)
    b = rng.uniform(-1.0, 1.0, size=(k, n)).astype(np.float32)
    return a, b


def default_out_dir(m, k, n, seed):
    return PROJECT_ROOT / "data" / f"{m}x{k}x{n}_seed{seed}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, required=True, help="rows of A and C")
    parser.add_argument("--k", type=int, required=True,
                        help="cols of A, rows of B")
    parser.add_argument("--n", type=int, required=True, help="cols of B and C")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="default: data/<M>x<K>x<N>_seed<SEED>")
    args = parser.parse_args(argv)

    for name in ("m", "k", "n"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name} must be positive")

    out_dir = args.out_dir or default_out_dir(
        args.m, args.k, args.n, args.seed)
    a, b = generate_inputs(args.m, args.k, args.n, args.seed)
    write_matrix(out_dir / "A.bin", a)
    write_matrix(out_dir / "B.bin", b)

    print(
        f"Wrote A ({args.m}x{args.k}) and B ({args.k}x{args.n}) to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
