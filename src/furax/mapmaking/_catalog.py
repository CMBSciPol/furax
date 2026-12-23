"""What a multi-observation run knows of its observations and detectors.

Each observation is probed and read by one process. The rows each process fills are gathered by
`gather_rows`, so that every process holds the same catalog.
"""

import pickle
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
from fastquat import Quaternion
from jax.experimental import multihost_utils as mhu
from jaxtyping import Bool, Float64

from furax.obs.coords import quat_to_xieta

from ._observation import ObservationProbe
from ._reader import ObservationRecord
from ._tile import DROP_REASONS
from .results import _OBSERVATIONS_SCHEMA

type Read = ObservationRecord | str
"""What a process read of an observation, or the exception that stopped its load."""


@dataclass(frozen=True)
class ObservationCatalog:
    """What a run knows of its observations before it reads them, keyed by observation index."""

    names: list[str]
    """The names of the observations, as given, in observation order."""
    probes: dict[int, ObservationProbe | str]
    """The probe of each observation, without its good ranges, or the exception it raised. The
    shapes include the gap amplitudes the detectors need when the gaps are explicit."""

    @property
    def probe_failed(self) -> Bool[np.ndarray, ' obs']:
        """Per observation, whether its probe raised."""
        return np.array([isinstance(self.probes.get(i), str) for i in range(len(self.names))])

    def failures(self, reads: dict[int, Read]) -> list[tuple[str, str]]:
        """The name and the reason of each observation not read, in observation order.

        Args:
            reads: What was read of each observation, or the exception that stopped its load; an
                observation not loaded, such as one whose probe failed, is absent.
        """
        return [
            (self.names[i], self._failure(i, reads.get(i)) or 'not read')
            for i in range(len(self.names))
            if not isinstance(reads.get(i), ObservationRecord)
        ]

    def to_table(
        self,
        reads: dict[int, Read],
        drops: dict[str, Bool[np.ndarray, 'obs det']] | None = None,
    ) -> pl.DataFrame:
        """The catalog as `MapMakingResults.observations` holds it.

        Args:
            reads: What was read of each observation.
            drops: Per detector of each observation, whether it was dropped, by reason; each
                observation counts them in the column of the reason.
        """
        rows = [self._row(i, reads.get(i)) for i in range(len(self.names))]
        for reason, dropped in (drops or {}).items():
            for row, count in zip(rows, dropped.sum(axis=-1), strict=True):
                row[reason] = int(count)
        return pl.DataFrame(rows, schema=_OBSERVATIONS_SCHEMA, orient='row')

    def _row(self, i: int, read: Read | None) -> dict[str, Any]:
        probe = self.probes.get(i)
        row: dict[str, Any] = {
            'name': self.names[i],
            'loaded': False,
            'n_detectors': 0,
            **dict.fromkeys(DROP_REASONS, 0),
            'n_samples': 0,
            'probed_detectors': 0,
            'probed_samples': 0,
            'valid_sample_fraction': None,
            'load_seconds': None,
            'error': None,
        }
        if isinstance(probe, ObservationProbe):
            shape = probe.shape
            row |= {'probed_detectors': shape.detector_count, 'probed_samples': shape.sample_count}
        if isinstance(read, ObservationRecord):
            row |= {
                'name': read.name,
                'loaded': True,
                'n_detectors': read.n_detectors,
                'n_samples': read.n_samples,
                'valid_sample_fraction': read.valid_sample_fraction,
                'load_seconds': read.load_seconds,
                'error': read.error,
            }
        if failure := self._failure(i, read):
            row['error'] = failure
        return row

    def _failure(self, i: int, read: Read | None) -> str | None:
        """Why observation `i` was not probed or loaded, if it was not."""
        probe = self.probes.get(i)
        if isinstance(probe, str):
            return f'probe failed: {probe}'
        if isinstance(read, str):
            return f'load failed: {read}'
        return None


def detector_table(
    reads: dict[int, Read],
    noise: dict[str, np.ndarray] | None = None,
    stokes: str | None = None,
    drops: dict[str, Bool[np.ndarray, 'obs det']] | None = None,
) -> pl.DataFrame:
    """One row per detector read, in observation then detector order.

    This is the table `MapMakingResults.detectors` holds. A detector is keyed by its indices along
    the observation and detector axes of the per-detector products, such as the amplitudes of a
    template with one set per detector.

    Args:
        reads: What was read of each observation, keyed by observation index.
        noise: Each noise model parameter, `(n_observations, [stream,] detector)`.
        stokes: The streams of a demodulated TOD, which suffix the noise parameters; `None`
            otherwise.
        drops: Per detector of each observation, whether it was dropped, by reason; each marks
            the detectors in the column of the reason.
    """
    records = [
        (i, r)
        for i, r in sorted(reads.items())
        if isinstance(r, ObservationRecord) and r.n_detectors
    ]
    n = [r.n_detectors for _, r in records]
    observation = np.repeat(np.array([i for i, _ in records], np.int64), n)
    detector = np.concatenate([np.arange(k) for k in n] or [np.zeros(0, np.int64)])
    columns: dict[str, Any] = {
        'observation': observation,
        'detector': detector,
        'name': [name for _, r in records for name in r.detectors],
    }
    coordinates = _focal_plane_coordinates([r for _, r in records])
    for axis, values in zip(('xi', 'eta', 'gamma'), coordinates, strict=True):
        columns[axis] = pl.Series(axis, values).fill_nan(None)  # null where not read
    for reason, dropped in (drops or {}).items():
        columns[reason] = dropped[observation, detector]
    for name, values in (noise or {}).items():
        if values.ndim == 2:
            columns[name] = values[observation, detector]
            continue
        assert stokes is not None and values.shape[1] == len(stokes)  # one row per stream
        for k, stream in enumerate(stokes.lower()):
            columns[f'{name}_{stream}'] = values[observation, k, detector]
    return pl.DataFrame(columns)


def gather_rows[R](local: dict[int, R]) -> dict[int, R]:
    """The rows held by every process, merged, on every process.

    Each row is held by one process, under its observation index; a process may hold none. The
    rows are pickled, so they can be any Python values.
    """
    payload = np.frombuffer(pickle.dumps(local), dtype=np.uint8)
    # every process sends a buffer of the same length, the longest
    n_proc = jax.process_count()
    sizes = np.asarray(mhu.process_allgather(np.array([payload.size]))).reshape(n_proc)
    padded = np.zeros(int(sizes.max()), dtype=np.uint8)
    padded[: payload.size] = payload
    buffers = np.asarray(mhu.process_allgather(padded)).reshape(n_proc, -1)
    rows: dict[int, R] = {}
    for buffer, size in zip(buffers, sizes, strict=True):
        rows |= pickle.loads(buffer[:size].tobytes())
    return rows


def _focal_plane_coordinates(records: list[ObservationRecord]) -> Float64[np.ndarray, '3 det']:
    """The `(xi, eta, gamma)` of the detectors of all `records`.

    NaN for the detectors of an observation whose quaternions were not read. The quaternions are
    converted in one call, so the conversion compiles once, not once per number of detectors.
    """
    read = np.concatenate(
        [np.full(r.n_detectors, r.quaternions is not None) for r in records] or [np.zeros(0, bool)]
    )
    coordinates = np.full((3, read.size), np.nan)
    quaternions = [r.quaternions for r in records if r.quaternions is not None]
    if quaternions:
        q = Quaternion.from_array(jnp.asarray(np.concatenate(quaternions)))
        coordinates[:, read] = np.stack([np.asarray(a) for a in quat_to_xieta(q)])
    return coordinates
