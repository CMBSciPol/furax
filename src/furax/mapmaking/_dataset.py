"""The observations of a run, planned and ready to be read a bucket at a time."""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Self

import jax
import jax.numpy as jnp
import numpy as np

from furax import tree
from furax.profiling import format_bytes

from ._catalog import Read, gather_rows
from ._observation import AbstractLazyObservation
from ._pass import BucketData
from ._plan import RunPlan, plan_run, reader_fields
from ._reader import ObservationReader, detector_tile_structure
from .config import MapMakingConfig
from .layout import TilePlacement

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Dataset:
    """The observations of a run, laid out over the devices.

    The passes over the data are run on each of its buckets (see
    [`BucketData.run`][furax.mapmaking._pass.BucketData.run]).
    """

    plan: RunPlan
    """How the observations are read and laid out."""
    placement: TilePlacement
    """The tiles of the layout, placed on the devices of the job."""
    buckets: list[BucketData]
    """The data of each bucket of the layout."""

    @classmethod
    def create(
        cls, observations: Sequence[AbstractLazyObservation[Any]], config: MapMakingConfig
    ) -> Self:
        """Probe the observations, lay them out and build the reader of each bucket.

        A reader reads the observations of its bucket in the order of their indices, into buffers
        of whole tiles sized by exactly the observations it can be asked to read.

        This is a collective operation: every process calls it with the same observations.
        """
        plan = plan_run(observations, config)
        placement = TilePlacement.create(plan.layout)
        # Prefetch only where the devices have memory of their own: on a CPU device, the reads would
        # hold the next TOD in the same memory as the current one's working set, and compete with it
        # for the cores
        prefetch = placement.local_devices[0].platform != 'cpu'
        failed = plan.catalog.probe_failed
        buckets = []
        for bucket in plan.layout.buckets:
            shapes = [plan.buffer_shapes[i] for i in bucket.observations]
            reader = ObservationReader.from_observations(
                [observations[i] for i in bucket.observations],
                requested_fields=reader_fields(config),
                stokes=config.read_stokes if config.demodulated else None,
                dtype=config.dtype,
                sample_dtype=jnp.float32,
                shapes=[shape.whole_tiles(bucket.tile_size) for shape in shapes],
                known_failures=np.flatnonzero(failed[bucket.observations]).tolist(),
            )
            buckets.append(BucketData(bucket, reader, plan.sample_rate, placement, prefetch))
        return cls(plan, placement, buckets)

    def gather_reads(self) -> dict[int, Read]:
        """What the last pass read of each observation, or the exception that stopped its load.

        Keyed by observation index, gathered from the readers of every process. An observation
        that was not loaded, such as one whose probe failed, is absent.
        """
        local: dict[int, Read] = {}
        for data in self.buckets:
            for k, record in data.reader.records.items():
                local[int(data.bucket.observations[k])] = record
            for k, error in data.reader.errors.items():
                local[int(data.bucket.observations[k])] = error
        return gather_rows(local)

    def log_layout(self) -> None:
        """Log the device layout and what the bucketing costs in padding (rank 0 only)."""
        if jax.process_index() != 0:
            return
        layout = self.plan.layout
        logger.info(
            f'Layout procs={jax.process_count()} dev_per_proc={len(self.placement.local_devices)} '
            f'dev_total={layout.n_devices} platform={jax.default_backend()}'
        )
        # Every tile holds its detectors' fields, every segment once what its tiles share.
        real_bytes = sum(data.reader.total_nbytes for data in self.buckets)
        padded_bytes = 0
        for b, data in enumerate(self.buckets):
            bucket, reader = data.bucket, data.reader
            tile, strides = detector_tile_structure(reader.out_structure, bucket.tile_size)
            tile_bytes = tree.nbytes(tile)
            held = {1: bucket.n_tiles, 'segment': bucket.n_segments}
            bucket_bytes = sum(
                tree.nbytes(leaf) * held[stride]
                for leaf, stride in zip(
                    jax.tree.leaves(tile), jax.tree.leaves(strides), strict=True
                )
            )
            padded_bytes += bucket_bytes
            logger.info(
                f'Bucket {b}: {bucket.summary()} '
                f'tile_size={format_bytes(tile_bytes)} '
                f'real_size={format_bytes(reader.total_nbytes)} '
                f'pad_size={format_bytes(bucket_bytes - reader.total_nbytes)}'
            )
        byte_overhead = (padded_bytes - real_bytes) / real_bytes
        logger.info(
            f'Dataset {layout.summary()} real={format_bytes(real_bytes)} '
            f'padded={format_bytes(padded_bytes)} byte_overhead=+{byte_overhead:.1%}'
        )
