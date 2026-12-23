"""The plan of a multi-observation run, made before any TOD is read.

The observations are probed for their sizes and their sample rate, which they must share. From the
probes follow the shapes of the buffers they are read into, and the buckets and the detector tiles
they are laid out in. [`plan_run`][] takes these steps in order.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import jax

from ._catalog import ObservationCatalog, gather_rows
from ._gaps import gap_budget, knot_spacing, max_gap_amplitudes
from ._observation import (
    AbstractLazyObservation,
    ObservationBufferShape,
    ObservationProbe,
    ReaderField,
)
from ._tile import Tile
from .config import GapTreatment, MapMakingConfig, WeightingMode
from .layout import TileLayout
from .templates import required_reader_fields

logger = logging.getLogger(__name__)

SAMPLE_RATE_TOLERANCE = 0.01
"""The largest relative difference between the sample rates of the observations of a run."""


@dataclass(frozen=True)
class RunPlan:
    """What a run decides before it reads its observations. Every process holds the same plan."""

    catalog: ObservationCatalog
    """What the run knows of every observation, from its probe."""

    buffer_shapes: list[ObservationBufferShape]
    """The shape the buckets and the readers size the buffers of each observation from."""

    layout: TileLayout
    """How the observations are bucketed, split into tiles and laid out over the devices."""

    sample_rate: float | None
    """The sample rate of the run, in Hz: the lowest probed; `None` if none was."""


def plan_run(
    observations: Sequence[AbstractLazyObservation[Any]], config: MapMakingConfig
) -> RunPlan:
    """Probe the observations and plan how they are read and laid out over the devices.

    This is a collective operation: every process calls it with the same observations.

    Raises:
        ValueError: If the sample rates probed differ, or if the gaps are explicit and a probe does
            not report its own.
    """
    catalog = _probe_observations(observations, config)
    explicit_gaps = config.gap_treatment == GapTreatment.EXPLICIT
    sample_rate = _common_sample_rate(catalog, required=explicit_gaps)
    buffer_shapes = _probe_shapes(catalog, config)
    if config.fft_friendly_sample_count:
        buffer_shapes = [shape.fft_friendly() for shape in buffer_shapes]
    layout = TileLayout.create(
        buffer_shapes,
        n_devices=jax.device_count(),
        max_buckets=config.max_buckets,
        detector_tile_size=config.detector_tile_size,
    )
    if explicit_gaps:
        for b, bucket in enumerate(layout.buckets):
            logger.info(
                f'Bucket {b}: {bucket.envelope.gap_amplitude_count} gap amplitudes per detector'
            )
    return RunPlan(catalog, buffer_shapes, layout, sample_rate)


def reader_fields(config: MapMakingConfig) -> set[str]:
    """The fields of the observations a run under `config` reads."""
    fields = {ReaderField.SAMPLE_DATA} | Tile.required_reader_fields(config)
    if config.templates is not None:
        fields |= required_reader_fields(config.templates)
    return fields


def _probe_observations(
    observations: Sequence[AbstractLazyObservation[Any]], config: MapMakingConfig
) -> ObservationCatalog:
    """The catalog of the observations, from their probes.

    Probing costs an open, so the observations are dealt round-robin to the processes and the
    probes are gathered. A probe that raises must not crash the process (it would deadlock the
    others at the gather), so its exception is kept instead.
    """
    need_intervals = ReaderField.SCANNING_INTERVALS in reader_fields(config)
    explicit = config.gap_treatment == GapTreatment.EXPLICIT
    # the good ranges size the gap amplitudes (`ExplicitGapsConfig.probe`)
    count_gaps = explicit and config.gaps.explicit.probe
    local: dict[int, ObservationProbe | str] = {}
    for i in range(jax.process_index(), len(observations), jax.process_count()):
        try:
            probe = observations[i].probe(need_intervals, explicit, count_gaps)
            local[i] = _probe_record(probe, config)
        except Exception as error:
            logger.exception('Probe of observation %d failed', i)
            local[i] = f'{type(error).__name__}: {error}'
    names = [observation.name for observation in observations]
    return ObservationCatalog(names, gather_rows(local))


def _probe_record(probe: ObservationProbe, config: MapMakingConfig) -> ObservationProbe:
    """What the run keeps of a probe: its sizes and its sample rate.

    With explicit gaps, the sizes include the most amplitudes the gaps of a detector can need: with
    `ExplicitGapsConfig.probe`, those its probed good ranges need at the closest knots the run can
    have, or else the bound that holds for any flags.
    """
    shape = probe.shape
    if config.gap_treatment == GapTreatment.EXPLICIT and probe.sample_rate is not None:
        gaps = config.gaps
        if gaps.explicit.probe and probe.good_ranges is not None:
            # the knots follow the sample rate of the run: not known yet, but no lower than this
            lowest_rate = probe.sample_rate / (1 + SAMPLE_RATE_TOLERANCE)
            spacing = knot_spacing(gaps.explicit.resolution, lowest_rate)
            count = max_gap_amplitudes(probe.good_ranges, spacing, gaps.max_flagged_fraction)
        else:
            count = gap_budget(shape.sample_count, gaps.max_flagged_fraction)
        shape = shape._replace(gap_amplitude_count=count)
    # the good ranges have served: they are not held, nor sent to the other processes
    return probe._replace(shape=shape, good_ranges=None)


def _common_sample_rate(catalog: ObservationCatalog, *, required: bool) -> float | None:
    """The lowest of the sample rates probed, in Hz, which must agree; `None` if none is known.

    Args:
        catalog: The observations and their probes.
        required: Whether every probe must report it.

    Raises:
        ValueError: If two rates differ by more than `SAMPLE_RATE_TOLERANCE`, or if one is
            required and not reported.
    """
    rates = []
    for i, probe in catalog.probes.items():
        if not isinstance(probe, ObservationProbe):
            continue  # an observation whose probe failed is not read
        name = catalog.names[i]
        if probe.sample_rate is not None:
            rates.append((probe.sample_rate, name))
        elif required:
            msg = (
                f'Observation {name}: explicit gaps need its sample rate, '
                'which its probe does not report'
            )
            raise ValueError(msg)
    if not rates:
        return None
    (low, slowest), (high, fastest) = min(rates), max(rates)
    if high > low * (1 + SAMPLE_RATE_TOLERANCE):
        msg = (
            f'The observations must have the same sample rate, within {SAMPLE_RATE_TOLERANCE:.0%}: '
            f'{slowest} has {low:.6g} Hz and {fastest} has {high:.6g} Hz'
        )
        raise ValueError(msg)
    return low


def _probe_shapes(
    catalog: ObservationCatalog, config: MapMakingConfig
) -> list[ObservationBufferShape]:
    """Every observation's buffer shape.

    Observations whose probe failed are skipped by the readers and gated out of the
    accumulation. They inherit the largest successful probe shape so they cannot form an
    undersized bucket of their own.

    The sample count is raised to `_minimum_buffer_samples`, so the buckets and the readers
    size their buffers identically.
    """
    shapes = {i: p.shape for i, p in catalog.probes.items() if isinstance(p, ObservationProbe)}
    largest = ObservationBufferShape(1, 1)
    if shapes:
        largest = ObservationBufferShape(*map(max, zip(*shapes.values(), strict=True)))
    unread = largest._replace(gap_amplitude_count=0)
    minimum = ObservationBufferShape(
        detector_count=0,
        sample_count=_minimum_buffer_samples(config),
        # the gap basis indexes its slots: it needs one
        gap_amplitude_count=int(config.gap_treatment == GapTreatment.EXPLICIT),
    )
    return [
        ObservationBufferShape(*map(max, shapes.get(i, unread), minimum))
        for i in range(len(catalog.names))
    ]


def _minimum_buffer_samples(config: MapMakingConfig) -> int:
    """Smallest sample envelope accepted by the configured TOD operators."""
    minimum = config.pomme_tau if config.pomme_tau is not None else 1
    if config.weighting.mode == WeightingMode.TOEPLITZ:
        minimum = max(minimum, config.weighting.correlation_length)
    return minimum
