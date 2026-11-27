import importlib.util
import logging
from pathlib import Path
from typing import Literal

import equinox as eqx
import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from furax.core._base import structure_equal
from furax.mapmaking import AbstractLazyObservation, MapMakingConfig, MultiObservationMapMaker
from furax.mapmaking._reader import detector_tile_structure
from furax.mapmaking.config import (
    AzimuthSynchronousConfig,
    CirculantBridgeConfig,
    DiagnosticsConfig,
    ExplicitGapsConfig,
    GapsConfig,
    GapTreatment,
    HealpixConfig,
    HWPSynchronousConfig,
    LandscapeConfig,
    LowRankNoiseFitConfig,
    NestedConfig,
    NoiseSource,
    PointingConfig,
    SkyPatch,
    SolverConfig,
    SotodlibConfig,
    TemplatesConfig,
    TwoLevelConfig,
    WCSConfig,
    WeightingConfig,
    WeightingMode,
)
from furax.mapmaking.noise import WhiteNoiseModel
from furax.obs.landscapes import ProjectionType
from furax.obs.stokes import ValidStokesLiteral
from tests.mapmaking.helpers import (
    CorrelatedLazyGroundObservation,
    FailingLazyObservation,
    FakeLazyGroundObservation,
    FakeLazyObservation,
    GapProbingLazyGroundObservation,
    GappyLazyGroundObservation,
    ProbeFailingLazyObservation,
    accumulate,
    assert_same_map,
    assert_same_system,
    furax_records,
    probe_normal_system,
)

# Skip tests for interfaces that are not installed
sotodlib_installed = importlib.util.find_spec('sotodlib') is not None
toast_installed = importlib.util.find_spec('toast') is not None

INTERFACES = [
    pytest.param(
        'sotodlib',
        False,
        id='sotodlib',
        marks=pytest.mark.skipif(not sotodlib_installed, reason='sotodlib is not installed'),
    ),
    pytest.param(
        'sotodlib',
        True,
        id='sotodlib-demod',
        marks=pytest.mark.skipif(not sotodlib_installed, reason='sotodlib is not installed'),
    ),
    pytest.param(
        'toast',
        False,
        id='toast',
        marks=pytest.mark.skipif(not toast_installed, reason='toast is not installed'),
    ),
]
STOKES_TYPES = ['I', 'QU', 'IQU']


@pytest.mark.parametrize(
    ('landscape_type', 'stokes', 'interpolation'),
    [('healpix', 'IQU', 'nearest'), ('car', 'QU', 'bilinear')],
    ids=['healpix-nearest', 'car-bilinear'],
)
@pytest.mark.parametrize('name,demodulated', INTERFACES)
def test_interface_observations_are_mapped(
    name, demodulated, landscape_type, stokes, interpolation
):
    # The fake observations below cover the pipeline itself; this checks that the observations of
    # each interface reach it, on both pixelizations and with either pointing interpolation.
    observations = _observations(name, demodulated)
    config = _config(landscape_type, stokes, demodulated, interpolation=interpolation)
    maker = MultiObservationMapMaker(config).prepare(observations)
    results = maker.make_maps()
    n_stokes = len(stokes)
    assert results.hit_map.shape == maker.landscape.shape
    assert jnp.all(results.hit_map >= 0) and jnp.any(results.hit_map > 0)
    assert results.icov.shape == (n_stokes, n_stokes, *maker.landscape.shape)
    if interpolation == 'nearest':
        # the system of a binned map is block diagonal, which the preconditioner inverts exactly
        assert results.solver_stats['num_steps'] == 1


@pytest.mark.parametrize('demodulated', [False, True], ids=['modulated', 'demodulated'])
@pytest.mark.parametrize('stokes', STOKES_TYPES)
def test_model_matches_the_reader_and_the_landscape(stokes, demodulated):
    observations = [FakeLazyObservation(seed=i) for i in range(2)]
    maker = MultiObservationMapMaker(_config('healpix', stokes, demodulated)).prepare(observations)
    (bucket,) = maker.layout.buckets
    (reader,) = maker.readers
    assert reader.count == len(observations)
    tiles = accumulate(maker)[0][0]
    assert tiles.size == bucket.n_tiles
    template = tiles.template
    # structures compared ignoring sharding (the template is built sharded inside shard_map)
    assert structure_equal(template.H.in_structure, maker.landscape.structure)
    # the samples are read in float32, and cast to the dtype of the template
    tile, _ = detector_tile_structure(reader.out_structure, bucket.tile_size)
    dtype = template.tod_format.dtype
    expected = jax.tree.map(lambda s: jax.ShapeDtypeStruct(s.shape, dtype), tile['sample_data'])
    assert structure_equal(template.tod_format.structure, expected)
    # a single white noise model covers both paths; on a demodulated TOD, its per-detector sigma
    # carries the stream axis (after the tile axis of the accumulation)
    assert isinstance(template.noise_model, WhiteNoiseModel)
    if demodulated:
        assert tiles.stacked.noise_model.sigma.shape[1] == len(stokes)


def test_one_mapmaker_maps_successive_datasets():
    config = _config('healpix', 'IQU', identity_noise=True)
    datasets = [
        [FakeLazyObservation(seed=0)],
        [FakeLazyObservation(seed=1), FakeLazyObservation(seed=2)],
    ]
    maker = MultiObservationMapMaker(config)
    for observations in datasets:
        results = maker.make_maps(observations)
        expected = MultiObservationMapMaker(config).make_maps(observations)
        assert eqx.tree_equal(results.hit_map, expected.hit_map)
        assert eqx.tree_equal(results.map, expected.map, rtol=1e-6, atol=1e-6)


class TestFailedObservations:
    """Observations that fail to load or to be probed: the run goes on without them."""

    @pytest.mark.parametrize('case', ['shared_bucket', 'own_bucket', 'explicit_gaps'])
    def test_map_is_that_of_the_other_observations(self, case):
        """The failed observation is read as placeholder values, which must not reach the map.

        It is padded to the length of the others in a shared bucket, or is the only one of its
        bucket. With explicit gaps, it also has a correlated weight and gap amplitudes of its own.
        """
        if case == 'explicit_gaps':
            config = _correlated_config(correlation_length=64)
            config.solver = SolverConfig(rtol=1e-8, atol=0, max_steps=200)
            good = [GappyLazyGroundObservation(seed=i, n_samples=512) for i in (1, 2)]
        else:
            config = _config('healpix', 'IQU', max_buckets=1 if case == 'shared_bucket' else 3)
            good = [FakeLazyObservation(seed=n, n_samples=n) for n in (640, 1536)]
        failing = FailingLazyObservation(seed=0, n_samples=512)
        results = MultiObservationMapMaker(config).make_maps([failing, *good])
        expected = MultiObservationMapMaker(config).make_maps(good)
        assert results.failed_observations == ['failing_obs']
        assert_array_equal(results.hit_map, expected.hit_map)
        atol = 1e-6 * float(jnp.abs(expected.map.data).max())
        assert_same_map(results, expected, rtol=1e-6, atol=atol)

    @pytest.mark.parametrize('demodulated', [False, True], ids=['modulated', 'demodulated'])
    def test_failed_load_is_reported(self, demodulated):
        """In a warning and in the observations table; the detectors table leaves it out."""
        good = FakeLazyObservation(seed=0)
        config = _config('healpix', 'IQU', demodulated=demodulated)
        with furax_records(logging.WARNING) as records:
            results = MultiObservationMapMaker(config).make_maps([good, FailingLazyObservation()])
        # the reader also logs the traceback, as an error
        (warning,) = [r for r in records if r.levelno == logging.WARNING]
        assert 'simulated preprocessing failure' in warning.getMessage()
        data = good.get_data()
        observations = results.observations
        assert observations['name'].to_list() == [data.name, 'failing_obs']
        assert observations['loaded'].to_list() == [True, False]
        assert observations['n_samples'].to_list() == [data.n_samples, 0]
        error = 'load failed: RuntimeError: simulated preprocessing failure'
        assert observations['error'].to_list() == [None, error]
        assert results.detectors['observation'].to_list() == [0] * data.n_detectors

    def test_failed_probe_is_reported_and_sized_as_the_longest(self):
        """Its length is unknown before the read: its buffer must fit any of the others."""
        observations = [
            ProbeFailingLazyObservation(seed=0, n_samples=32),
            FakeLazyObservation(seed=1, n_samples=128),
            FakeLazyObservation(seed=2, n_samples=256),
        ]
        config = _config('healpix', 'IQU', max_buckets=3)
        maker = MultiObservationMapMaker(config).prepare(observations)
        assert maker._catalog.probe_failed.tolist() == [True, False, False]
        assert maker._probe_shapes[0] == maker._probe_shapes[2]
        row = maker._catalog.to_table().row(0, named=True)
        assert not row['loaded']
        assert row['probed_samples'] == 0
        assert row['error'] == 'probe failed: RuntimeError: simulated shape-probe failure'


class TestBuckets:
    """Observations of different lengths, grouped into buckets of a common buffer shape.

    Bucketing is a layout decision only: the maps must not depend on how many buckets the
    observations are spread over, nor on the padding each bucket carries.
    """

    N_SAMPLES = (512, 640, 1536)

    def _observations(self):
        return [FakeLazyObservation(seed=i, n_samples=n) for i, n in enumerate(self.N_SAMPLES)]

    @pytest.mark.parametrize('max_buckets', [1, 2, 3])
    def test_layout_follows_config(self, max_buckets):
        config = _config('healpix', 'IQU', max_buckets=max_buckets)
        maker = MultiObservationMapMaker(config).prepare(self._observations())
        layout = maker.layout
        assert 1 <= len(layout.buckets) <= max_buckets
        covered = sorted(int(i) for b in layout.buckets for i in b.observations)
        assert covered == list(range(len(self.N_SAMPLES)))
        for bucket, reader in zip(layout.buckets, maker.readers, strict=True):
            assert reader.count == bucket.n_observations
            assert bucket.n_tiles % jax.device_count() == 0
            # each reader pads to its own bucket's envelope, not the dataset's largest
            n_samples = reader.out_structure['sample_data'].shape[-1]
            assert n_samples == bucket.envelope.sample_count
        if max_buckets == 3 and jax.device_count() == 1:
            assert len(layout.buckets) == 3  # singletons never pad on one device

    @pytest.mark.parametrize('stokes', ['I', 'IQU'])
    def test_maps_do_not_depend_on_bucketing(self, stokes):
        # the noise of each observation is fitted on the frequencies of its own samples, whatever
        # the envelope of its bucket
        observations = self._observations()
        one = _config('healpix', stokes)
        many = _config('healpix', stokes, max_buckets=3)
        one_result = MultiObservationMapMaker(one).make_maps(observations)
        many_result = MultiObservationMapMaker(many).make_maps(observations)
        assert eqx.tree_equal(one_result.hit_map, many_result.hit_map)
        assert eqx.tree_equal(one_result.map, many_result.map, rtol=1e-10, atol=1e-12)
        assert eqx.tree_equal(one_result.icov, many_result.icov, rtol=1e-10, atol=1e-12)

    def test_fft_friendly_sample_count_pads_the_buffers(self):
        config = _config('healpix', 'IQU', max_buckets=2)
        config.fft_friendly_sample_count = True
        observations = [FakeLazyObservation(seed=i, n_samples=n) for i, n in enumerate((97, 121))]
        maker = MultiObservationMapMaker(config).prepare(observations)
        assert [shape.sample_count for shape in maker._probe_shapes] == [97, 121]
        for bucket, reader in zip(maker.layout.buckets, maker.readers, strict=True):
            n_samples = bucket.envelope.sample_count
            assert n_samples in (100, 125)
            assert reader.out_structure['sample_data'].shape[-1] == n_samples
        accumulate(maker)

    def test_bucket_envelope_covers_toeplitz_support(self):
        config = _correlated_config(correlation_length=64)
        observations = [GappyLazyGroundObservation(seed=0, n_samples=32)]
        observations.extend(GappyLazyGroundObservation(seed=i, n_samples=256) for i in (1, 2))
        maker = MultiObservationMapMaker(config).prepare(observations)
        assert min(bucket.envelope.sample_count for bucket in maker.layout.buckets) >= 64
        accumulate(maker)

    def test_bucket_envelope_covers_pomme_support(self):
        config = _config('healpix', 'QU', pomme_tau=64, max_buckets=3)
        observations = [FakeLazyObservation(seed=0, n_samples=32)]
        observations.extend(FakeLazyObservation(seed=i, n_samples=256) for i in (1, 2))
        maker = MultiObservationMapMaker(config).prepare(observations)
        assert min(bucket.envelope.sample_count for bucket in maker.layout.buckets) >= 64
        accumulate(maker)


def test_two_level_preconditioner_solves_the_same_system():
    config = _config('healpix', 'IQU')
    config.weighting = WeightingConfig(
        mode=WeightingMode.TOEPLITZ, source=NoiseSource.PRECOMPUTED, correlation_length=64
    )
    config.solver = SolverConfig(rtol=1e-10, max_steps=500)
    observations = [GappyLazyGroundObservation(seed=i, n_samples=256) for i in range(2)]
    expected = MultiObservationMapMaker(config).make_maps(observations)
    for spectrum, which in [
        ('preconditioned', 'small'),
        ('system', 'small'),
        ('preconditioned', 'large'),
    ]:
        config.solver.two_level = TwoLevelConfig(
            rank=4, which=which, spectrum=spectrum, tol=1e-8, max_restarts=50
        )
        results = MultiObservationMapMaker(config).make_maps(observations)
        assert eqx.tree_equal(results.map, expected.map, rtol=1e-6, atol=1e-8), (spectrum, which)


def test_solve_resumes_from_its_checkpoint(tmp_path: Path):
    config = _config('healpix', 'IQU')
    config.weighting = WeightingConfig(
        mode=WeightingMode.TOEPLITZ, source=NoiseSource.PRECOMPUTED, correlation_length=64
    )
    config.solver = SolverConfig(rtol=1e-10, max_steps=500)
    observations = [GappyLazyGroundObservation(seed=i, n_samples=256) for i in range(2)]
    expected = MultiObservationMapMaker(config).make_maps(observations)
    assert expected.solver_stats['num_steps'] > 6

    # a solve that runs out of steps saves its last iterate...
    config.solver = SolverConfig(rtol=1e-10, max_steps=6, checkpoint_every=4)
    stopped = MultiObservationMapMaker(config).make_maps(observations, tmp_path)
    assert not stopped.solver_stats['converged']
    assert int(np.load(tmp_path / 'checkpoint.npz')['n_steps']) == 6

    # ...which a resume with the same budget leaves as it is
    unchanged = MultiObservationMapMaker(config).make_maps(observations, tmp_path, resume=True)
    assert unchanged.solver_stats['resumed_after'] == 6
    assert unchanged.solver_stats['num_steps'] == 6
    assert len(unchanged.solver_stats['residuals']) == 1  # no step taken in this run
    assert int(np.load(tmp_path / 'checkpoint.npz')['n_steps']) == 6

    # ...which a solve with more steps resumes, deleting it once converged
    config.solver = SolverConfig(rtol=1e-10, max_steps=500, checkpoint_every=4)
    maker = MultiObservationMapMaker(config).prepare(observations)
    resumed = maker.make_maps(tmp_path, resume=True)
    assert resumed.solver_stats['converged']
    assert resumed.solver_stats['resumed_after'] == 6
    assert resumed.solver_stats['num_steps'] == 6 + len(resumed.solver_stats['residuals']) - 1
    assert not (tmp_path / 'checkpoint.npz').exists()
    assert eqx.tree_equal(resumed.map, expected.map, rtol=1e-6, atol=1e-8)


def _observations(name: str, demodulated: bool = False) -> list[AbstractLazyObservation]:
    folder = Path(__file__).parents[1] / 'data' / name
    if name == 'toast':
        from furax.interfaces.toast import LazyToastObservation

        files = [folder / 'test_obs.h5'] * 2
        return [LazyToastObservation(f) for f in files]
    elif name == 'sotodlib':
        from furax.interfaces.sotodlib import LazySOTODLibObservation

        sotodlib_config = SotodlibConfig(demodulated=True) if demodulated else None
        files = [folder / 'test_obs.h5', folder / 'test_obs_2.h5']
        return [LazySOTODLibObservation(f, sotodlib_config=sotodlib_config) for f in files]
    raise NotImplementedError


def _config(
    landscape_type: Literal['healpix', 'car'],
    stokes: ValidStokesLiteral,
    demodulated: bool = False,
    interpolation: Literal['nearest', 'bilinear'] = 'nearest',
    pomme_tau: int | None = None,
    ordering: Literal['nest', 'ring'] = 'ring',
    identity_noise: bool = False,
    max_buckets: int = 1,
) -> MapMakingConfig:
    if landscape_type == 'healpix':
        lc = LandscapeConfig(stokes=stokes, healpix=HealpixConfig(nside=16, ordering=ordering))
    else:
        lc = LandscapeConfig(
            stokes=stokes,
            wcs=WCSConfig(
                projection=ProjectionType.CAR,
                resolution=60.0,
                # centred on the footprint of the test observations (RA 303-310, dec -45 to -35),
                # so that samples land on the patch instead of falling off it
                patch=SkyPatch(center=(306.5, -40.0), width=20.0, height=20.0),
            ),
        )
    return MapMakingConfig(
        pointing=PointingConfig(on_the_fly=True, interpolation=interpolation),
        landscape=lc,
        weighting=WeightingConfig(
            mode=WeightingMode.IDENTITY if identity_noise else WeightingMode.DIAGONAL,
        ),
        sotodlib=SotodlibConfig(demodulated=True) if demodulated else None,
        pomme_tau=pomme_tau,
        max_buckets=max_buckets,
    )


def _correlated_config(correlation_length: int) -> MapMakingConfig:
    config = _config('healpix', 'IQU', max_buckets=3)
    config.weighting = WeightingConfig(
        mode=WeightingMode.TOEPLITZ,
        source=NoiseSource.PRECOMPUTED,
        correlation_length=correlation_length,
    )
    return config


@pytest.mark.parametrize(
    'gaps',
    [
        GapsConfig(treatment=GapTreatment.MASK),
        GapsConfig(
            treatment=GapTreatment.EXPLICIT,
            explicit=ExplicitGapsConfig(resolution=0.04, block_size=8),
            max_flagged_fraction=0.5,
        ),
        GapsConfig(
            treatment=GapTreatment.EXPLICIT,
            explicit=ExplicitGapsConfig(resolution=0.04, preconditioner='diagonal'),
            max_flagged_fraction=0.5,
        ),
    ],
    ids=['mask', 'explicit-bridge', 'explicit-bridge-diagonal'],
)
def test_low_rank_weight_on_detector_tiles_gives_the_map_of_whole_observations(gaps):
    """The low-rank fit and its correlated modes span the tiles of each observation."""
    observations = [
        CorrelatedLazyGroundObservation(seed=i, n_dets=12, n_samples=1024) for i in range(2)
    ]
    maps = []
    for tile_size in (0, 4):
        config = MapMakingConfig(
            weighting=WeightingConfig(
                mode=WeightingMode.LOW_RANK,
                low_rank=LowRankNoiseFitConfig(
                    bin_edges=(0.5, 1.0, 1.8),
                    max_modes=4,
                    bridge=CirculantBridgeConfig(length=1.0, resolution=0.2),
                ),
            ),
            solver=SolverConfig(rtol=1e-12, atol=0, max_steps=1000),
            landscape=LandscapeConfig(stokes='IQU', healpix=HealpixConfig(nside=8)),
            pointing=PointingConfig(on_the_fly=True, interpolation='nearest'),
            gaps=gaps,
            detector_tile_size=tile_size,
            fft_friendly_sample_count=True,
            diagnostics=DiagnosticsConfig(bands=(0.5,), residual_map=False),
        )
        maps.append(MultiObservationMapMaker(config).make_maps(observations))
    whole, tiles = maps
    assert_allclose(
        tiles.map.data, whole.map.data, atol=1e-10 * float(np.abs(whole.map.data).max())
    )
    assert whole.detectors is not None and tiles.detectors is not None
    for column in ('chi2', 'chi2_0_0.5hz', 'chi2_0.5_nyquisthz'):
        assert_allclose(tiles.detectors[column], whole.detectors[column], rtol=1e-8)
    assert whole.observations is not None and tiles.observations is not None
    for column in ('chi2', 'chi2_modes'):
        assert_allclose(tiles.observations[column], whole.observations[column], rtol=1e-8)
    # with the correlated modes fitted out, the χ² of each detector is a sum of squares
    assert (whole.detectors['chi2'] > 0).all()


@pytest.mark.parametrize('across_observations', [False, True], ids=['per-observation', 'global'])
def test_low_rank_fit_deprojects_shared_templates_whatever_the_tiles(across_observations):
    """The templates the detectors share are deprojected over whole observations."""
    extra = {'across_observations': True, 'elevations': (46.0,)} if across_observations else {}
    azimuth = AzimuthSynchronousConfig(
        bin_size=120.0, azimuth_range=[(-60.0, 660.0)], per_wafer=True, explicit=True, **extra
    )
    systems = []
    for tile_size in (0, 4):
        config = MapMakingConfig(
            weighting=WeightingConfig(
                mode=WeightingMode.LOW_RANK,
                low_rank=LowRankNoiseFitConfig(
                    bin_edges=(0.5, 1.0, 1.8),
                    max_modes=4,
                    bridge=CirculantBridgeConfig(length=1.0, resolution=0.2),
                ),
            ),
            landscape=LandscapeConfig(stokes='IQU', healpix=HealpixConfig(nside=8)),
            pointing=PointingConfig(on_the_fly=True, interpolation='nearest'),
            templates=TemplatesConfig(azimuth_synchronous=azimuth, regularization=1e-3),
            gaps=GapsConfig(treatment=GapTreatment.MASK),
            detector_tile_size=tile_size,
            fft_friendly_sample_count=True,
        )
        observations = [
            CorrelatedLazyGroundObservation(seed=i, n_dets=12, n_samples=1024) for i in range(2)
        ]
        systems.append(probe_normal_system(MultiObservationMapMaker(config).prepare(observations)))
    whole, tiles = systems
    assert_same_system(tiles, whole)


def test_nested_healpix_gives_the_ring_map():
    observations = _observations('sotodlib')
    ring = MultiObservationMapMaker(_config('healpix', 'IQU', identity_noise=True)).make_maps(
        observations
    )
    nested = MultiObservationMapMaker(
        _config('healpix', 'IQU', identity_noise=True, ordering='nest')
    ).make_maps(observations)
    assert np.array_equal(
        hp.reorder(np.asarray(nested.hit_map), n2r=True), np.asarray(ring.hit_map)
    )
    for expected, actual in zip(
        jax.tree.leaves(ring.map), jax.tree.leaves(nested.map), strict=True
    ):
        reordered = hp.reorder(np.asarray(actual), n2r=True)
        np.testing.assert_allclose(reordered, np.asarray(expected), rtol=1e-10, atol=1e-12)


class TestGapTreatmentMapMaker:
    """End-to-end multi-observation ML mapmaking with the correlated-noise gap treatments."""

    def _config(self, treatment: GapTreatment) -> MapMakingConfig:
        cfg = MapMakingConfig(
            weighting=WeightingConfig(
                mode=WeightingMode.TOEPLITZ,
                source=NoiseSource.PRECOMPUTED,  # use the obs 1/f model (finite)
                correlation_length=128,  # < n_samples, keeps the Toeplitz solve small
            ),
            solver=SolverConfig(rtol=1e-6, atol=0, max_steps=30),
            landscape=LandscapeConfig(stokes='IQU', healpix=HealpixConfig(nside=8)),
            pointing=PointingConfig(on_the_fly=True, interpolation='nearest'),
            detector_tile_size=0,  # nested gaps work on whole observations
        )
        cfg.gaps.treatment = treatment
        return cfg

    @pytest.mark.parametrize('case', ['plain', 'templates', 'demodulated'])
    def test_explicit_gaps_of_one_sample_give_the_nested_map(self, case):
        """With an amplitude per flagged sample, both treatments give the minimum-variance map.

        With explicit templates, their blocks of the system are masked as the map's; on a
        demodulated TOD, each stream has gap amplitudes of its own. The 3 detectors of an
        observation make two tiles of 2, one of them padded.
        """
        observations = [GappyLazyGroundObservation(seed=i, n_dets=3) for i in range(2)]
        maps = []
        for treatment, tile_size in [(GapTreatment.NESTED, 0), (GapTreatment.EXPLICIT, 2)]:
            config = self._config(treatment)
            if case == 'templates':
                config.templates = TemplatesConfig(
                    hwp_synchronous=HWPSynchronousConfig(2, explicit=True)
                )
            if case == 'demodulated':
                config.sotodlib = SotodlibConfig(demodulated=True)
            config.solver = SolverConfig(rtol=1e-10, atol=0, max_steps=200)
            config.detector_tile_size = tile_size
            config.gaps.nested = NestedConfig(inner_steps=200)
            config.gaps.explicit = ExplicitGapsConfig(resolution=0.0)
            config.gaps.max_flagged_fraction = 0.5
            results = MultiObservationMapMaker(config).make_maps(observations)
            assert results.observations is not None
            assert results.observations['over_gap_budget'].to_list() == [0, 0]
            maps.append(results.map.data)
        atol = 1e-8 * float(jnp.abs(maps[0]).max())
        assert_allclose(maps[1], maps[0], rtol=1e-8, atol=atol)

    def _explicit_config(self, probe: bool) -> MapMakingConfig:
        config = self._config(GapTreatment.EXPLICIT)
        config.detector_tile_size = 2
        config.gaps.explicit = ExplicitGapsConfig(resolution=0.04, probe=probe)  # 4 samples
        config.gaps.max_flagged_fraction = 0.5
        return config

    def test_probed_gap_budget_gives_the_same_map(self):
        """The probed budget only sizes the amplitudes: the system, and the map, are the same."""
        observations = [GapProbingLazyGroundObservation(seed=i) for i in range(2)]
        makers = [
            MultiObservationMapMaker(self._explicit_config(probe)).prepare(observations)
            for probe in (False, True)
        ]
        splines = [[g for g in maker._gap_splines if g is not None] for maker in makers]
        assert all(g.spacing == 4 for g in splines[0] + splines[1])  # 0.04 s at 100 Hz
        generic, probed = ([g.budget for g in gaps] for gaps in splines)
        assert all(p < g for p, g in zip(probed, generic, strict=True))
        maps = [maker.make_maps() for maker in makers]
        assert maps[1].observations is not None
        assert maps[1].observations['over_gap_budget'].to_list() == [0, 0]
        assert eqx.tree_equal(maps[1].map, maps[0].map, rtol=1e-8, atol=1e-8)

    def test_gap_budget_without_a_threshold_fits_any_flags(self):
        """With `max_flagged_fraction` at 1, no detector is dropped, however many its flags."""
        observations = [GapProbingLazyGroundObservation(seed=0, n_samples=1024)]
        budgets = []
        for probe, fraction in [(False, 1.0), (True, 1.0), (True, 0.5)]:
            config = self._explicit_config(probe)
            config.gaps.max_flagged_fraction = fraction
            (splines,) = MultiObservationMapMaker(config).prepare(observations)._gap_splines
            assert splines is not None
            budgets.append(splines.budget)
        assert budgets[0] == 1024
        # the probed flags are below the threshold: it does not change the budget they need
        assert budgets[1] == budgets[2] < 1024

    @pytest.mark.parametrize('treatment', [GapTreatment.MASK, GapTreatment.EXPLICIT])
    def test_diagnostics_report_the_residual_chi2(self, treatment):
        observations = [GapProbingLazyGroundObservation(seed=i) for i in range(2)]
        if treatment == GapTreatment.EXPLICIT:
            config = self._explicit_config(probe=True)
        else:
            config = self._config(treatment)
        config.diagnostics = DiagnosticsConfig(bands=(1.0,))
        results = MultiObservationMapMaker(config).make_maps(observations)
        assert results.observations is not None and results.detectors is not None
        chi2 = results.observations['chi2'].to_numpy()
        assert np.all(np.isfinite(chi2)) and np.all(chi2 > 0)
        kept = results.detectors.filter(~pl.col('over_flagged') & ~pl.col('over_gap_budget'))
        for column in ('chi2', 'chi2_0_1hz', 'chi2_1_nyquisthz'):
            assert kept[column].is_finite().all()
        assert results.residual_map is not None
        assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree.leaves(results.residual_map))

    def test_diagnostics_turn_on_and_off_independently(self):
        observations = [GapProbingLazyGroundObservation(seed=i) for i in range(2)]
        config = self._config(GapTreatment.MASK)
        config.diagnostics = DiagnosticsConfig(chi2=False, bands=(), residual_map=True)
        results = MultiObservationMapMaker(config).make_maps(observations)
        assert results.residual_map is not None
        assert results.observations is not None and results.detectors is not None
        assert results.observations['chi2'].is_null().all()
        assert not any(c.startswith('chi2') for c in results.detectors.columns)

    def test_explicit_gaps_need_the_probed_sample_rate(self):
        class RatelessObservation(GapProbingLazyGroundObservation):
            def probe(self, *args, **kwargs):
                return super().probe(*args, **kwargs)._replace(sample_rate=None)

        config = self._explicit_config(probe=False)
        maker = MultiObservationMapMaker(config).prepare([RatelessObservation(seed=0)])
        with pytest.raises(ValueError, match='sample rate'):
            _ = maker._gap_splines

    def test_detectors_over_the_gap_budget_are_dropped(self):
        """An underestimating probe drops the detectors it does not fit, and counts them."""
        observations = [
            GapProbingLazyGroundObservation(seed=0, hide_flags=True),
            GapProbingLazyGroundObservation(gappy=False, seed=1),
        ]
        config = self._explicit_config(probe=True)
        results = MultiObservationMapMaker(config).make_maps(observations)
        assert results.observations is not None and results.detectors is not None
        n_gappy = results.observations['n_detectors'][0]
        assert results.observations['over_gap_budget'].to_list() == [n_gappy, 0]
        assert results.detectors['over_gap_budget'].sum() == n_gappy

        expected = MultiObservationMapMaker(config).make_maps(observations[1:])
        assert eqx.tree_equal(results.hit_map, expected.hit_map)
        assert eqx.tree_equal(results.map, expected.map, rtol=1e-6, atol=1e-6)

    def test_detectors_flagged_above_the_threshold_are_dropped(self):
        """An observation whose detectors are all flagged above the threshold contributes nothing."""
        config = self._config(GapTreatment.NESTED)
        config.gaps.max_flagged_fraction = 0.1  # the gappy observation flags 15% of its samples
        mixed = [GappyLazyGroundObservation(seed=0), FakeLazyGroundObservation(seed=1)]
        results = MultiObservationMapMaker(config).make_maps(mixed)
        assert results.observations is not None and results.detectors is not None
        n_gappy = results.observations['n_detectors'][0]
        assert results.observations['over_flagged'].to_list() == [n_gappy, 0]
        assert results.detectors['over_flagged'].sum() == n_gappy

        expected = MultiObservationMapMaker(config).make_maps([mixed[1]])
        assert eqx.tree_equal(results.hit_map, expected.hit_map)
        assert eqx.tree_equal(results.map, expected.map, rtol=1e-6, atol=1e-6)
