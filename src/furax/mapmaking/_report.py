"""What a run reports per observation and per detector, from the per-tile results of its buckets.

The buckets hold what they know of each detector per detector tile, laid out over the devices:
the template amplitudes solved for, the detectors dropped and the noise parameters. The functions
of this module gather them to every process, in observation order (see
[`TileLayout.to_observation_order`][furax.mapmaking.layout.TileLayout.to_observation_order]).
"""

import logging
from collections.abc import Sequence
from typing import Any

import jax
import numpy as np
import polars as pl
from jaxtyping import Array, PyTree

from furax.core import StackedEnsemble, lift

from ._catalog import detector_table
from ._dataset import Dataset
from ._tile import DROP_REASONS, SHARED_TEMPLATES, TEMPLATES, Tile
from .config import MapMakingConfig, WeightingMode
from .layout import TilePlacement
from .templates import TemplateOperator

logger = logging.getLogger(__name__)


def tables(
    data: Dataset, buckets: Sequence[StackedEnsemble], config: MapMakingConfig
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The tables of the observations and of their detectors, once the data has been read.

    The observations excluded and the detectors dropped are logged. This is a collective
    operation.

    Args:
        data: The observations of the run.
        buckets: The [`Tile`][furax.mapmaking._tile.Tile]s of each bucket.
        config: The mapmaking configuration.
    """
    catalog, reads = data.plan.catalog, data.gather_reads()
    if failures := catalog.failures(reads):
        # The reads are the same on every process: one warning is enough
        level = logging.WARNING if jax.process_index() == 0 else logging.DEBUG
        logger.log(level, _excluded_message(failures))
    drops = detector_drops(buckets, data.placement)
    if n_dropped := int(drops['over_flagged'].sum()):
        logger.info(
            f'Dropped {n_dropped} detectors flagged above {config.gaps.max_flagged_fraction:.0%} '
            f'in {int(drops["over_flagged"].any(axis=-1).sum())} observations'
        )
    if n_over := int(drops['over_gap_budget'].sum()):
        # the budget is meant to fit every detector kept: this one did not
        logger.warning(
            f'Dropped {n_over} detectors needing more gap amplitudes than the budget '
            f'in {int(drops["over_gap_budget"].any(axis=-1).sum())} observations'
        )
    noise = None
    if config.weighting.mode != WeightingMode.IDENTITY:
        noise = noise_parameters(buckets, data.placement)
    # the noise model covers the streams of the model's TOD, not all those read
    stokes = buckets[0].template.tod_format.stokes
    return catalog.to_table(reads, drops), detector_table(reads, noise, stokes, drops)


def template_amplitudes(
    tile: Tile, x: dict[str, PyTree[Array]], placement: TilePlacement
) -> dict[str, np.ndarray]:
    """The template amplitudes solved for, by template, per observation, from the unknowns `x`.

    `tile` is any tile of the run, which all have the same templates.

    Every device holds the same replicated copy after the gather, so the host array is
    complete on every process; then back to observation order.
    """
    amplitudes = {}
    if (per_detector := x.get(TEMPLATES)) is not None:
        operator = tile.explicit[TEMPLATES].operator
        assert isinstance(operator, TemplateOperator)
        per_bucket = [placement.gather(a) for a in per_detector]
        for name in per_bucket[0]:
            # the detector axis follows the stream axis, if any (see `Template`), after the
            # tile axis
            axis = 1 + operator.templates[name].per.index('det')
            amplitudes[name] = placement.layout.to_observation_order(
                [a[name] for a in per_bucket], detector_axis=axis
            )
    if (shared := x.get(SHARED_TEMPLATES)) is not None:  # one set per segment, no detector axis
        amplitudes |= jax.tree.map(
            lambda *leaves: placement.layout.to_observation_order(leaves),
            *[placement.gather(a) for a in shared],
        )
    return amplitudes


def detector_drops(
    buckets: Sequence[StackedEnsemble], placement: TilePlacement
) -> dict[str, np.ndarray]:
    """Per detector, whether it was dropped, by reason (see [`DROP_REASONS`][]).

    Each array is `(n_observations, detector)`, in observation order, its detector axis
    padded with `False`.
    """
    per_bucket = []
    for tiles in buckets:
        flags = lift(lambda tile: tile.dropped, tiles)
        leaves, treedef = jax.tree.flatten(placement.gather(flags.stacked))
        # a flag the same in every tile, as when none is dropped, is held once
        leaves = [
            v if stride == 1 else np.broadcast_to(v, (tiles.size, *v.shape))
            for v, stride in zip(leaves, flags.strides, strict=True)
        ]
        per_bucket.append(jax.tree.unflatten(treedef, leaves))
    return {
        reason: placement.layout.to_observation_order(
            [flags[reason] for flags in per_bucket], detector_axis=-1
        )
        for reason in DROP_REASONS
    }


def noise_parameters(
    buckets: Sequence[StackedEnsemble], placement: TilePlacement
) -> dict[str, np.ndarray]:
    """The noise model parameters of every detector, in observation order.

    Each parameter is `(n_observations, [stream,] detector)`, its detector axis padded.
    """
    per_bucket = []
    for tiles in buckets:
        # the parameters of the detectors are held per tile: `(tile, ..., detector)`
        noise = lift(lambda tile: tile.noise_model, tiles)
        leaves, _ = jax.tree_util.tree_flatten_with_path(placement.gather(noise.stacked))
        per_bucket.append(
            {
                _parameter_name(path): leaf
                for (path, leaf), stride in zip(leaves, noise.strides, strict=True)
                if stride == 1
            }
        )
    return {
        name: placement.layout.to_observation_order([p[name] for p in per_bucket], detector_axis=-1)
        for name in per_bucket[0]
    }


def _excluded_message(failures: list[tuple[str, str]], limit: int = 5) -> str:
    """The warning for the observations that were excluded, with the reason of each.

    Args:
        failures: The name and the reason of each excluded observation.
        limit: The number of observations listed; the others are counted.
    """
    lines = [f'Excluded {len(failures)} observation(s):']
    lines += [f'  {name}: {reason}' for name, reason in failures[:limit]]
    if len(failures) > limit:
        lines.append(f'  and {len(failures) - limit} more')
    return '\n'.join(lines)


def _parameter_name(path: tuple[Any, ...]) -> str:
    """The name of a leaf of a noise model, from its path: `sigma`, or `<key>/sigma` if nested."""
    return '/'.join(str(getattr(k, 'name', getattr(k, 'key', k))) for k in path)
