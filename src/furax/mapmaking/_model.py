r"""The model of the data: the operators of every detector tile, and the right-hand side.

The mapmaker reads its observations once, in the pass [`model_pass`][]. It builds the
[`Tile`][furax.mapmaking._tile.Tile] of each group of detectors, which the normal system keeps, and
sums the hit map and the right-hand side $J^\top W M d$. [`build_model`][] runs it over the data.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import Array, Int64

from furax import tree
from furax.core import StackedEnsemble, lift
from furax.obs.landscapes import StokesLandscape
from furax.obs.stokes import StokesI, StokesType

from ._injection import inject, unpadded
from ._observation import ReaderField
from ._pass import BucketData, Contribution, TilePass
from ._tile import SHARED_TEMPLATES, AmplitudeBlock, Tile, acquisition_factors, restrict_streams
from .config import InjectionMode, MapMakingConfig
from .templates.gram import factor


@dataclass(frozen=True)
class DataModel:
    """The model of the observations of a run."""

    tiles: list[StackedEnsemble]
    """The [`Tile`][furax.mapmaking._tile.Tile]s of each bucket."""
    hit_map: Int64[Array, ' ...']
    """Hit map over every observation, replicated on every device."""
    rhs: dict[str, Any]
    """The right-hand side of the normal system, keyed as its unknowns: the map RHS over the full
    sky under `'map'`, replicated on every device, and for each kind of amplitudes present (see
    [`AMPLITUDE_STRIDES`][furax.mapmaking._tile.AMPLITUDE_STRIDES]) a list with the right-hand
    side of each bucket, `(tile, ...)`, or `(segment, ...)` for the amplitudes the detectors of an
    observation share."""


def build_model(
    data: Sequence[BucketData],
    config: MapMakingConfig,
    landscape: StokesLandscape,
    sky: StokesType | None = None,
) -> DataModel:
    """Read the data once, and build its model.

    Args:
        data: The data of each bucket.
        config: The mapmaking configuration.
        landscape: The landscape of the maps.
        sky: The simulated sky to scan into the TOD, if any.
    """
    if sky is not None:
        # an argument of the pass, held whole by every device, not a constant compiled into it
        sky = data[0].placement.broadcast(sky)
    buckets = []
    hit_map = jnp.zeros(landscape.shape, jnp.int64)
    rhs: dict[str, Any] = {'map': landscape.zeros()}
    for bucket in data:
        gap_budget = bucket.bucket.envelope.gap_amplitude_count
        result = bucket.run(model_pass(config, landscape, gap_budget, bucket.sample_rate), sky)
        hits, map_rhs = result.total
        hit_map = hit_map + hits
        rhs['map'] = tree.add(rhs['map'], map_rhs)
        _, amplitude_rhs = result.tiles.stacked
        if result.observation is not None:
            _, shared_rhs = result.observation.stacked
            amplitude_rhs = amplitude_rhs | shared_rhs
        for kind, kind_rhs in amplitude_rhs.items():
            rhs.setdefault(kind, []).append(kind_rhs)
        buckets.append(lift(lambda entry: entry[0], result.tiles))
    return DataModel(buckets, hit_map, rhs)


def model_pass(
    config: MapMakingConfig,
    landscape: StokesLandscape,
    gap_budget: int,
    sample_rate: float | None,
) -> TilePass:
    r"""The pass that builds the model of the data.

    Its shared argument is the sky to inject, `None` without. Its results are:

    - `total`: the hit map of the good samples, and the map block of the right-hand side
      $J^\top W' M d$ (see [`Tile.joint`][furax.mapmaking._tile.Tile.joint]);
    - `observation`: for the templates the detectors of an observation share, the inverse of their
      Gram with its ridge, and their blocks of the right-hand side, keyed by kind;
    - `tiles`: the [`Tile`][furax.mapmaking._tile.Tile], and the blocks of the right-hand side of
      the amplitudes of its own detectors, keyed by kind.

    Args:
        config: The mapmaking configuration.
        landscape: The landscape of the maps.
        gap_budget: The most amplitudes the gaps of a detector can have when they are explicit.
        sample_rate: The sample rate of the run, in Hz; needed by explicit gaps.
    """
    restricted = config.read_stokes != landscape.stokes

    def kernel(read, inputs, sky):
        del inputs  # the only pass over the data
        data, padding, use = read
        read_data = _sample_data(data, padding, sky, config, landscape)
        # The extra streams read, the I one for the T2P template, stay out of the model
        data = restrict_streams(read_data, landscape.stokes) if restricted else read_data
        # Padding/failed observations contribute nothing
        tile = Tile.create(data, padding, config, landscape, use, gap_budget, sample_rate)

        # Hit map = nearest-neighbour coverage of the sample mask
        hit_pointing = tile.P.as_stokes_i(interpolate=False)
        # Read the mask directly: M(ones) = M.to_boolean_mask()
        # the mask as stored: (det, samp) even on a demodulated TOD, whose streams share it
        masked = jax.tree.leaves(tile.M.to_boolean_mask())[0]
        hits = jnp.int64(hit_pointing.T(StokesI(masked)).i)

        tile, gram = tile.with_templates(read_data, config)
        rhs = (tile.joint().T @ tile.system_weight() @ tile.M)(data[ReaderField.SAMPLE_DATA])
        map_rhs = rhs.pop('map')
        shared = coarse = None
        if gram is not None:
            shared = {SHARED_TEMPLATES: rhs.pop(SHARED_TEMPLATES)}
            # the coarse amplitudes follow from the bases alone, the same in every tile
            gram, coarse = replace(gram, coarse=None), gram.coarse
        return Contribution((hits, map_rhs), (gram, shared), coarse, (tile, rhs))

    def finish(summed, coarse):
        gram, rhs = summed
        assert config.templates is not None  # a shared Gram comes with templates
        gram = replace(gram, coarse=coarse)
        return factor(gram, regularization=config.templates.regularization), rhs

    def join(entry, observation):
        (tile, own), (inverse, _) = entry, observation
        shared = AmplitudeBlock(tile.explicit[SHARED_TEMPLATES].operator, *inverse)
        return replace(tile, explicit=tile.explicit | {SHARED_TEMPLATES: shared}), own

    return TilePass(kernel, finish, join)


def _sample_data(
    data: dict[str, Any],
    padding: Any,
    sky: StokesType | None,
    config: MapMakingConfig,
    landscape: StokesLandscape,
) -> dict[str, Any]:
    """The fields read for a tile, with the `sky` injected in their sample data.

    The sample data is in the dtype of the pipeline.
    """
    # The TOD is read in float32, whatever the pipeline's dtype
    tod = data[ReaderField.SAMPLE_DATA].astype(config.dtype)
    data = {**data, ReaderField.SAMPLE_DATA: tod}
    if sky is not None:
        assert config.injection is not None
        shape = jax.tree.leaves(tod)[0].shape
        R, P = acquisition_factors(data, config, landscape.with_stokes(config.read_stokes))
        replaces = config.injection.mode == InjectionMode.REPLACE
        data = inject(R @ P, sky, data, unpadded(padding, shape), replaces)
    return data
