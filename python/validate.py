"""Check a GPU result file against the float64 reference.

Example:
    python python/validate.py data/1000x777x513_seed0 data/1000x777x513_seed0/C_naive.bin
"""

import argparse
from pathlib import Path

from matrix_io import read_matrix
from reference import check_result, format_result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_dir", type=Path,
                        help="directory containing A.bin and B.bin")
    parser.add_argument("result", type=Path,
                        help="result matrix C written by the GPU program")
    args = parser.parse_args(argv)

    try:
        a = read_matrix(args.data_dir / "A.bin")
        b = read_matrix(args.data_dir / "B.bin")
        c = read_matrix(args.result)
        result = check_result(a, b, c)
    except (OSError, ValueError) as e:
        print(f"ERROR: {e}")
        return 2

    print(format_result(result))
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
