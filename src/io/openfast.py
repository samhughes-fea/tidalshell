"""OpenFAST output files (``.outb`` binary, ``.out`` text) as named channel arrays.

The binary layout follows OpenFAST's ``ReadFASTbin`` (``WrBinFAST``): an int16 format id;
for format 4 an int16 channel-name length (else 10); int32 channel count and time-step
count; time as packed int32 with scale/offset (formats 1, 4) or a start and increment
(formats 2, 3); per-channel float32 scale and offset (not format 3); a description; the
channel names and units (time first); then the data, row by time step, as int16 packed
values (``(packed - offset) / scale``) or float64 (format 3).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..core.types import AnyArray, FloatArray

WITH_TIME, WITHOUT_TIME, NO_COMPRESS_WITHOUT_TIME, CHAN_LEN_IN = 1, 2, 3, 4


@dataclass(frozen=True)
class FastOutput:
    names: tuple[str, ...]  # time first
    units: tuple[str, ...]
    data: FloatArray  # (n_steps, n_channels), time in column 0

    def __getitem__(self, name: str) -> FloatArray:
        return np.asarray(self.data[:, self.names.index(name)])

    @property
    def time(self) -> FloatArray:
        return np.asarray(self.data[:, 0])


def read_outb(path: str | Path) -> FastOutput:
    raw = Path(path).read_bytes()
    pos = 0

    def take(dtype: str, count: int = 1) -> AnyArray:
        nonlocal pos
        a = np.frombuffer(raw, dtype=dtype, count=count, offset=pos)
        pos += a.nbytes
        return a

    fmt = int(take("<i2")[0])
    if fmt not in (WITH_TIME, WITHOUT_TIME, NO_COMPRESS_WITHOUT_TIME, CHAN_LEN_IN):
        raise ValueError(f"{path}: unknown OpenFAST binary format id {fmt}")
    len_name = int(take("<i2")[0]) if fmt == CHAN_LEN_IN else 10
    n_ch = int(take("<i4")[0])
    n_t = int(take("<i4")[0])
    with_time = fmt in (WITH_TIME, CHAN_LEN_IN)
    if with_time:
        t_scl, t_off = (float(v) for v in take("<f8", 2))
    else:
        t0, dt = (float(v) for v in take("<f8", 2))
    if fmt == NO_COMPRESS_WITHOUT_TIME:
        scl, off = np.ones(n_ch), np.zeros(n_ch)
    else:
        scl = take("<f4", n_ch).astype(np.float64)
        off = take("<f4", n_ch).astype(np.float64)
    len_desc = int(take("<i4")[0])
    take("u1", len_desc)  # description
    names = [take("u1", len_name).tobytes().decode("latin-1").strip() for _ in range(n_ch + 1)]
    units = [take("u1", len_name).tobytes().decode("latin-1").strip().strip("()")
             for _ in range(n_ch + 1)]
    if with_time:
        time = (take("<i4", n_t).astype(np.float64) - t_off) / t_scl
    else:
        time = t0 + dt * np.arange(n_t)
    if fmt == NO_COMPRESS_WITHOUT_TIME:
        values = take("<f8", n_t * n_ch).reshape(n_t, n_ch)
    else:
        values = (take("<i2", n_t * n_ch).reshape(n_t, n_ch).astype(np.float64) - off) / scl
    return FastOutput(tuple(names), tuple(units), np.column_stack([time, values]))


def read_out(path: str | Path) -> FastOutput:
    """Text output: header lines, then a names row, a units row and the data."""
    lines = Path(path).read_text(encoding="latin-1").splitlines()
    k = next(i for i, ln in enumerate(lines) if ln.split()[:1] == ["Time"])
    names = tuple(lines[k].split())
    units = tuple(u.strip("()") for u in lines[k + 1].split())
    data = np.loadtxt(lines[k + 2:], dtype=np.float64, ndmin=2)
    return FastOutput(names, units, data)


def read_output(path: str | Path) -> FastOutput:
    p = Path(path)
    return read_outb(p) if p.suffix.lower() == ".outb" else read_out(p)
