"""Binary matrix file format shared by the Python tools and the CUDA programs.

Layout (all values little-endian):
    offset 0    4 bytes    magic b"MTRX"
    offset 4    uint32     rows
    offset 8    uint32     cols
    offset 12   float32 x (rows * cols), row-major
"""

import struct
from pathlib import Path

import numpy as np

MAGIC = b"MTRX"
HEADER = struct.Struct("<4sII")  # 12 bytes, no padding
DTYPE = np.dtype("<f4")          # little-endian float32


def write_matrix(path, matrix):
    """Write a 2-D float32 array to `path` in the project's binary format."""
    m = np.asarray(matrix)
    if m.ndim != 2:
        raise ValueError(f"expected a 2-D array, got {m.ndim} dimensions")
    if m.dtype != np.float32:
        # Refuse silent conversions: precision changes must be explicit.
        raise TypeError(f"expected float32, got {m.dtype}")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows, cols = m.shape
    with open(path, "wb") as f:
        f.write(HEADER.pack(MAGIC, rows, cols))
        f.write(np.ascontiguousarray(m, dtype=DTYPE).tobytes())


def read_matrix(path):
    """Read a matrix written by `write_matrix` (or the CUDA programs)."""
    path = Path(path)
    with open(path, "rb") as f:
        header = f.read(HEADER.size)
        if len(header) != HEADER.size:
            raise ValueError(f"{path}: file too short for header")
        magic, rows, cols = HEADER.unpack(header)
        if magic != MAGIC:
            raise ValueError(f"{path}: bad magic {magic!r}, expected {MAGIC!r}")
        data = np.fromfile(f, dtype=DTYPE)

    if data.size != rows * cols:
        raise ValueError(
            f"{path}: header says {rows}x{cols} = {rows * cols} values, "
            f"file contains {data.size}"
        )
    return data.reshape(rows, cols).astype(np.float32, copy=False)