import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from furax import tree
from furax.mapmaking import MapMakingConfig, MultiObservationMapMaker
from furax.mapmaking._model import model_pass
from furax.mapmaking._pass import Contribution, TilePass, run_on_observation
from furax.mapmaking._tile import SHARED_TEMPLATES
from furax.mapmaking.config import (
    GapTreatment,
    HWPSynchronousConfig,
    SotodlibConfig,
    T2PConfig,
    TemplatesConfig,
)
from tests.mapmaking.helpers import FakeLazyGroundObservation, healpix_config


def _t2p_config() -> MapMakingConfig:
    """A model with templates the detectors of an observation share, next to implicit ones."""
    config = healpix_config('QU', nside=8, detector_tile_size=2)
    config.sotodlib = SotodlibConfig(demodulated=True)
    config.gaps.treatment = GapTreatment.MASK
    config.templates = TemplatesConfig(
        t2p=T2PConfig(zernike_order=1), hwp_synchronous=HWPSynchronousConfig(2)
    )
    return config


def test_the_model_of_an_observation_does_not_depend_on_its_tiles() -> None:
    """The model pass gives on a whole observation what it gives on its tiles, combined."""
    observation = FakeLazyGroundObservation(n_dets=5, n_samples=400, focal_plane_radius=0.2)
    run = MultiObservationMapMaker(_t2p_config()).prepare([observation])
    (data,) = run.data.buckets
    bucket = data.bucket
    assert len(bucket.tiles_of(int(bucket.owner[0]))) == 3
    tile_pass = model_pass(run.config, run.landscape, 0, data.sample_rate)
    with jax.set_mesh(data.placement.mesh):
        tiled = data.run(tile_pass, None)
    whole = run_on_observation(tile_pass, data.reader.read(0), None)

    (hits, map_rhs), (expected_hits, expected_rhs) = tiled.total, whole.total
    assert_array_equal(hits, expected_hits)
    assert_allclose(map_rhs.data, expected_rhs.data, rtol=1e-9, atol=1e-12)

    (inverse, _), rhs = tiled.observation.fetch(0)
    (expected_inverse, _), expected = whole.observation
    x = tree.normal_like(expected_inverse.in_structure, jax.random.key(0))
    pairs = [(inverse(x), expected_inverse(x)), (rhs, expected)]
    for got, reference in pairs:
        for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(reference), strict=True):
            assert_allclose(a, b, rtol=1e-7, atol=1e-9 * float(jnp.abs(b).max()))
    # every tile holds the inverse of its observation
    tile, _ = tiled.tiles.fetch(int(np.flatnonzero(bucket.valid)[-1]))
    shared = tile.explicit[SHARED_TEMPLATES].gram_inverse
    assert tree.dot(shared(x), x) == pytest.approx(float(tree.dot(inverse(x), x)), rel=1e-12)


def test_a_pass_takes_the_results_of_an_earlier_one() -> None:
    """The mean of the data of each observation, then the variance about it, in two passes."""

    def summed(read, power, mean):
        data, _, use = read
        tod = jnp.where(use, data['sample_data'].astype(float), 0)
        samples = use * jnp.where(data['valid_sample_masks'], 1.0, 0)
        return (jnp.sum(samples * (tod - mean) ** power), jnp.sum(samples))

    def ratio(sums, use):
        return jnp.where(use, sums[0] / sums[1], 0)

    def join(_, result):
        return result

    mean = TilePass(
        lambda read, _: Contribution(summed=summed(read, 1, 0.0), common=read[2]), ratio, join
    )
    variance = TilePass(
        lambda read, m: Contribution(summed=summed(read, 2, m), common=read[2]), ratio, join
    )

    # 5 and 2 detectors in tiles of 2, the shorter observation padded
    observations = [
        FakeLazyGroundObservation(seed=0, n_dets=5, n_samples=400),
        FakeLazyGroundObservation(seed=1, n_dets=2, n_samples=300),
    ]
    config = healpix_config(nside=8, detector_tile_size=2, max_buckets=1)
    run = MultiObservationMapMaker(config).prepare(observations)
    (data,) = run.data.buckets
    with jax.set_mesh(data.placement.mesh):
        means = data.run(mean)
        variances = data.run(variance, inputs=means.observation)
    for segment, i in enumerate(data.bucket.segment_observations):
        if i < 0:
            continue
        tod = np.asarray(observations[i].get_data().get_tods(), float)
        assert_allclose(means.observation.stacked[segment], tod.mean(), rtol=1e-10, atol=1e-12)
        assert_allclose(variances.observation.stacked[segment], tod.var(), rtol=1e-10)
        read = data.reader.read(int(i))
        alone = run_on_observation(variance, read, inputs=means.observation.stacked[segment])
        assert_allclose(alone.observation, tod.var(), rtol=1e-10)
