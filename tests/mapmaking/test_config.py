import inspect

import pytest
import yaml
from typedload.exceptions import TypedloadException

from furax.mapmaking import config as config_module
from furax.mapmaking._serialization import deserialize
from furax.mapmaking.config import (
    AzimuthSynchronousConfig,
    BinsConfig,
    CommonModeConfig,
    DiagnosticsConfig,
    ExplicitGapsConfig,
    GapsConfig,
    GapTreatment,
    HealpixConfig,
    HWPSynchronousConfig,
    LandscapeConfig,
    MapMakingConfig,
    NestedConfig,
    NoiseFitConfig,
    NoiseSource,
    PointingConfig,
    PolynomialOrders,
    SotodlibConfig,
    SplineDriftConfig,
    T2PConfig,
    TemplatesConfig,
    TwoLevelConfig,
    WCSConfig,
    WeightingConfig,
    WeightingMode,
    _per_stream_groups,
)

# Every config class whose docstring carries an `Examples:` block.
EXAMPLE_CLASSES = [
    cls
    for _, cls in inspect.getmembers(config_module, inspect.isclass)
    if cls.__module__ == config_module.__name__ and 'Examples:' in (inspect.getdoc(cls) or '')
]


def _extract_yaml_blocks(cls: type) -> list[str]:
    """Pull every indented YAML snippet out of a class's Google-style `Examples:` section.

    Docstring layout (after `inspect.getdoc` dedents it): the `Examples:` header sits at
    column 0, each example's one-line description is indented 4 spaces, and the YAML snippet
    itself is indented 8 spaces. Blank lines only separate examples, never occur inside a
    snippet here, so any non-blank line indented less than 8 spaces closes the current block.
    """
    doc = inspect.getdoc(cls)
    assert doc is not None and 'Examples:' in doc, f'{cls.__name__} has no Examples section'
    after = doc.split('Examples:', 1)[1]

    blocks = []
    current: list[str] = []
    for line in after.split('\n'):
        if line.strip() == '':
            continue
        if line.startswith(' ' * 8):
            current.append(line[8:])
        elif current:
            blocks.append('\n'.join(current))
            current = []
    if current:
        blocks.append('\n'.join(current))
    return blocks


EXAMPLE_CASES = [
    pytest.param(cls, block, id=f'{cls.__name__}[{i}]')
    for cls in EXAMPLE_CLASSES
    for i, block in enumerate(_extract_yaml_blocks(cls))
]


@pytest.mark.parametrize('cls,yaml_block', EXAMPLE_CASES)
def test_docstring_example_parses_and_deserializes(cls: type, yaml_block: str):
    parsed = yaml.safe_load(yaml_block)
    assert isinstance(parsed, dict) and len(parsed) == 1, (
        f'expected a single top-level key, got: {parsed!r}'
    )
    (value,) = parsed.values()
    deserialize(cls, value)


def test_yaml_round_trip_writes_enums_by_name():
    config = MapMakingConfig(
        landscape=LandscapeConfig(wcs=WCSConfig()),
        weighting=WeightingConfig(mode=WeightingMode.IDENTITY),
    )
    text = config._to_yaml()
    assert 'projection: CAR' in text
    assert 'mode: identity' in text
    assert MapMakingConfig.load_dict(yaml.safe_load(text)) == config


def test_two_level_is_not_a_cg_option():
    config = MapMakingConfig.load_dict({'solver': {'two_level': {'rank': 5}}})
    assert config.solver.two_level == TwoLevelConfig(rank=5)
    assert 'two_level' not in config.solver.options


def test_checkpoint_every_is_not_a_cg_option():
    config = MapMakingConfig.load_dict({'solver': {'checkpoint_every': 50}})
    assert config.solver.checkpoint_every == 50
    assert 'checkpoint_every' not in config.solver.options


@pytest.mark.parametrize('which', ['small', 'large', 'both'])
def test_two_level_which(which):
    config = MapMakingConfig.load_dict({'solver': {'two_level': {'which': which}}})
    assert config.solver.two_level == TwoLevelConfig(which=which)


def test_two_level_which_rejects_unknown_target():
    with pytest.raises(TypedloadException, match='two_level'):
        MapMakingConfig.load_dict({'solver': {'two_level': {'which': 'SA'}}})


def test_int_is_accepted_for_float_field():
    config = MapMakingConfig.load_dict({'solver': {'rtol': 1}})
    assert config.solver.rtol == 1.0
    assert isinstance(config.solver.rtol, float)


@pytest.mark.parametrize(
    'data',
    [
        pytest.param({'solver': {'rtl': 1e-6}}, id='unknown-key'),
        pytest.param({'solver': {'max_steps': '12'}}, id='str-for-int'),
        pytest.param({'solver': {'max_steps': 1.5}}, id='float-for-int'),
        pytest.param({'solver': {'max_steps': True}}, id='bool-for-int'),
        pytest.param({'solver': {'rtol': '1e-6'}}, id='str-for-float'),
        pytest.param({'solver': {'rtol': True}}, id='bool-for-float'),
        pytest.param({'weighting': {'mode': 'bogus'}}, id='unknown-enum-value'),
        pytest.param({'landscape': {'wcs': {'projection': 'BOGUS'}}}, id='unknown-projection'),
    ],
)
def test_load_dict_rejects_invalid_input(data: dict):
    with pytest.raises(TypedloadException):
        MapMakingConfig.load_dict(data)


@pytest.mark.parametrize(
    'templates, enabled',
    [
        (TemplatesConfig(), False),
        # a tuning knob always holds a value: setting one must not enable template fitting
        (TemplatesConfig(regularization=0.1), False),
        (TemplatesConfig(hwp_synchronous=HWPSynchronousConfig()), True),
    ],
    ids=['none-enabled', 'tuning-knob-only', 'one-enabled'],
)
def test_use_templates_follows_the_enabled_templates(templates: TemplatesConfig, enabled: bool):
    assert templates.empty == (not enabled)
    assert MapMakingConfig(templates=templates).use_templates == enabled


@pytest.mark.parametrize(
    ('make', 'match'),
    [
        (lambda: MapMakingConfig(max_buckets=0), 'max_buckets must be >= 1'),
        (lambda: SotodlibConfig(downsample=0), 'downsample must be >= 1'),
        (lambda: MapMakingConfig(detector_tile_size=-1), 'detector_tile_size must be >= 0'),
        (lambda: T2PConfig(zernike_order=-1), 'zernike_order'),
        (lambda: T2PConfig(quadrupole_order=0), 'quadrupole_order'),
        (lambda: T2PConfig(zernike_order=2, quadrupole_order=1), 'exclusive'),
        (lambda: T2PConfig(zernike_radius=0.0), 'zernike_radius'),
        (lambda: SplineDriftConfig(samples_per_knot=0), 'samples_per_knot must be >= 1'),
        (lambda: SplineDriftConfig(samples_per_knot={'qu': -1}), 'samples_per_knot must be >= 1'),
        (lambda: AzimuthSynchronousConfig(n_knots={'qu': 3}), 'n_knots must be >= 4'),
        (lambda: AzimuthSynchronousConfig(), 'exactly one'),
        (
            lambda: AzimuthSynchronousConfig(bins=BinsConfig(), n_knots=20),
            'exactly one',
        ),
        (lambda: AzimuthSynchronousConfig(bins=BinsConfig(), per_wafer=True), 'per_wafer'),
        (
            lambda: AzimuthSynchronousConfig(
                bin_size=2.0, azimuth_range=[(0.0, 90.0)], across_observations=True, explicit=True
            ),
            'across_observations',
        ),
        (lambda: AzimuthSynchronousConfig(bin_size=2.0), 'go together'),
        (lambda: AzimuthSynchronousConfig(bins=BinsConfig(), elevations=(50.0,)), 'elevations'),
        (lambda: NestedConfig(inner_steps=-1), 'inner_steps'),
        (lambda: GapsConfig(max_flagged_fraction=0.0), 'max_flagged_fraction'),
        (lambda: ExplicitGapsConfig(resolution=-1.0), 'resolution'),
    ],
    ids=[
        'max_buckets',
        'downsample',
        'detector_tile_size',
        'zernike_order',
        'quadrupole_order',
        'zernike-quadrupole-exclusive',
        'zernike_radius',
        'samples_per_knot',
        'samples_per_knot-per-stream',
        'n_knots',
        'azimuth-no-alternative',
        'azimuth-two-alternatives',
        'per-wafer-implicit',
        'across-observations-without-elevations',
        'bin-size-without-range',
        'elevations-without-across-observations',
        'inner_steps',
        'max_flagged_fraction',
        'resolution',
    ],
)
def test_rejects_out_of_range_values(make, match):
    with pytest.raises(ValueError, match=match):
        make()


def test_bilinear_pointing_rejects_nested_healpix():
    with pytest.raises(ValueError, match='needs ring ordering'):
        MapMakingConfig(
            landscape=LandscapeConfig(healpix=HealpixConfig(ordering='nest')),
            pointing=PointingConfig(interpolation='bilinear'),
        )


def test_nested_gaps_reject_detector_tiles():
    nested = GapsConfig(treatment=GapTreatment.NESTED)
    correlated = WeightingConfig(mode=WeightingMode.TOEPLITZ)
    with pytest.raises(ValueError, match='set detector_tile_size to 0'):
        MapMakingConfig(weighting=correlated, gaps=nested)
    MapMakingConfig(weighting=correlated, gaps=nested, detector_tile_size=0)
    # with diagonal weights, gaps need no special treatment
    MapMakingConfig(gaps=nested, detector_tile_size=16)


def test_correlated_weight_works_with_the_defaults():
    config = MapMakingConfig(weighting=WeightingConfig(mode=WeightingMode.TOEPLITZ))
    assert config.gap_treatment == GapTreatment.EXPLICIT


def test_pca_noise_fit_rejects_detector_tiles():
    fitting = NoiseFitConfig(fill='pca')
    with pytest.raises(ValueError, match='set detector_tile_size to 0'):
        MapMakingConfig(weighting=WeightingConfig(fitting=fitting))
    MapMakingConfig(weighting=WeightingConfig(fitting=fitting), detector_tile_size=0)
    # nothing is fitted
    precomputed = WeightingConfig(source=NoiseSource.PRECOMPUTED, fitting=fitting)
    MapMakingConfig(weighting=precomputed)


@pytest.mark.parametrize(
    ('section', 'expected'),
    [
        ({'fill': 'linear'}, NoiseFitConfig()),
        ({'fill': 'pca'}, NoiseFitConfig(fill='pca')),
        ({'fill': 'pca', 'pca_modes': 5}, NoiseFitConfig(fill='pca', pca_modes=5)),
        ({'fill': None}, NoiseFitConfig(fill=None)),
    ],
)
def test_noise_fit_fill_from_yaml(section, expected, tmp_path):
    config = MapMakingConfig.load_dict({'weighting': {'fitting': section}, 'detector_tile_size': 0})
    assert config.weighting.fitting == expected
    path = tmp_path / 'config.yaml'
    config.dump_yaml(path)
    assert MapMakingConfig.load_yaml(path) == config


@pytest.mark.parametrize(
    ('options', 'match'),
    [
        (
            {
                'weighting': WeightingConfig(
                    mode=WeightingMode.LOW_RANK, source=NoiseSource.PRECOMPUTED
                )
            },
            'source=fit',
        ),
        ({'gaps': GapsConfig(treatment=GapTreatment.NESTED)}, 'mask or explicit'),
        ({'fft_friendly_sample_count': False}, 'fft_friendly_sample_count=true'),
    ],
    ids=['precomputed', 'nested-gaps', 'unpadded'],
)
def test_low_rank_weighting_rejects(options, match):
    base = {
        'weighting': WeightingConfig(mode=WeightingMode.LOW_RANK),
        'detector_tile_size': 0,
        'gaps': GapsConfig(treatment=GapTreatment.MASK),
        'fft_friendly_sample_count': True,
    }
    with pytest.raises(ValueError, match=match):
        MapMakingConfig(**(base | options))


@pytest.mark.parametrize('mode', [WeightingMode.TOEPLITZ, WeightingMode.LOW_RANK])
def test_correlated_weight_rejects_implicit_templates(mode: WeightingMode):
    options = {
        'weighting': WeightingConfig(mode=mode),
        'detector_tile_size': 0,
        'gaps': GapsConfig(treatment=GapTreatment.MASK),
        'fft_friendly_sample_count': True,
    }
    with pytest.raises(ValueError, match='explicit=true for spline_drift'):
        MapMakingConfig(
            **options, templates=TemplatesConfig(spline_drift=SplineDriftConfig(explicit=False))
        )
    MapMakingConfig(
        **options, templates=TemplatesConfig(spline_drift=SplineDriftConfig(explicit=True))
    )


@pytest.mark.parametrize(
    ('stokes', 'demodulated', 'match'),
    [
        ('I', False, 'Q and U only'),
        ('IQU', False, 'Q and U only'),
        ('IQUV', False, 'Q and U only'),
        ('QU', True, 'demodulated'),
    ],
)
def test_pomme_rejects(stokes: str, demodulated: bool, match: str):
    with pytest.raises(ValueError, match=match):
        MapMakingConfig(
            pomme_tau=64,
            landscape=LandscapeConfig(stokes=stokes, healpix=HealpixConfig(nside=16)),
            sotodlib=SotodlibConfig(demodulated=True) if demodulated else None,
        )


@pytest.mark.parametrize('tau', [0, 1])
def test_pomme_rejects_short_interval(tau: int):
    with pytest.raises(ValueError, match='pomme_tau'):
        MapMakingConfig(
            pomme_tau=tau, landscape=LandscapeConfig(stokes='QU', healpix=HealpixConfig(nside=16))
        )


class TestCommonMode:
    @pytest.mark.parametrize(
        ('kwargs', 'match'),
        [
            ({'samples_per_knot': 0}, 'samples_per_knot'),
            ({'quadrupole_order': 0}, 'quadrupole_order'),
            ({'polynomial_order': 0}, 'polynomial_order'),
            ({'radius': 0.0}, 'radius'),
        ],
    )
    def test_rejects_invalid_values(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            CommonModeConfig(**kwargs)

    def test_requires_demodulated_qu_data(self):
        templates = TemplatesConfig(common_mode=CommonModeConfig())
        with pytest.raises(ValueError, match='common-mode template requires demodulated=True'):
            MapMakingConfig(templates=templates)
        with pytest.raises(ValueError, match='common-mode template requires Q and U streams'):
            MapMakingConfig(
                sotodlib=SotodlibConfig(demodulated=True),
                landscape=LandscapeConfig(stokes='I', healpix=HealpixConfig()),
                templates=templates,
            )


class TestT2PRequiresDemodulated:
    def test_raises_without_demodulated(self):
        with pytest.raises(ValueError, match='T2P template requires demodulated=True'):
            MapMakingConfig(templates=TemplatesConfig(t2p=T2PConfig()))

    def test_raises_without_qu_streams(self):
        with pytest.raises(ValueError, match='T2P template requires Q and U streams'):
            MapMakingConfig(
                sotodlib=SotodlibConfig(demodulated=True),
                landscape=LandscapeConfig(stokes='I', healpix=HealpixConfig()),
                templates=TemplatesConfig(t2p=T2PConfig()),
            )

    @pytest.mark.parametrize(
        ('stokes', 't2p', 'read_stokes'),
        [('IQU', True, 'IQU'), ('QU', True, 'IQU'), ('QU', False, 'QU'), ('IQU', False, 'IQU')],
    )
    def test_reads_i_for_t2p_only(self, stokes: str, t2p: bool, read_stokes: str):
        config = MapMakingConfig(
            sotodlib=SotodlibConfig(demodulated=True),
            landscape=LandscapeConfig(stokes=stokes, healpix=HealpixConfig()),
            templates=TemplatesConfig(t2p=T2PConfig() if t2p else None),
        )
        assert config.read_stokes == read_stokes


def _demodulated(templates: TemplatesConfig) -> MapMakingConfig:
    return MapMakingConfig(
        sotodlib=SotodlibConfig(demodulated=True),
        landscape=LandscapeConfig(stokes='IQU', healpix=HealpixConfig()),
        templates=templates,
    )


class TestAzimuthSplinePerStream:
    def test_raises_without_demodulated(self):
        azimuth = AzimuthSynchronousConfig(n_knots={'qu': 20})
        templates = TemplatesConfig(azimuth_synchronous=azimuth)
        with pytest.raises(ValueError, match='per stream requires demodulated=True'):
            MapMakingConfig(templates=templates)

    @pytest.mark.parametrize(
        ('streams', 'match'),
        [
            ([], 'names no stream'),
            (['iv'], r"names streams \['V'\] outside landscape.stokes"),
            (['qu', 'U'], r"azimuth_synchronous.n_knots names streams \['U'\] more than once"),
        ],
    )
    def test_raises_on_invalid_streams(self, streams: list[str], match: str):
        azimuth = AzimuthSynchronousConfig(n_knots={group: 20 for group in streams})
        with pytest.raises(ValueError, match=match):
            _demodulated(TemplatesConfig(azimuth_synchronous=azimuth))

    def test_round_trips_through_yaml(self):
        n_knots = {'i': 10, 'qu': 20}
        azimuth = AzimuthSynchronousConfig(n_knots=n_knots, split_scans=True, explicit=True)
        config = _demodulated(TemplatesConfig(azimuth_synchronous=azimuth))
        assert MapMakingConfig.load_dict(yaml.safe_load(config._to_yaml())) == config


@pytest.mark.parametrize(
    ('legendre', 'expected'),
    [
        (PolynomialOrders(0, 3), {'iqu': PolynomialOrders(0, 3)}),
        (
            {'i': PolynomialOrders(0, 9), 'qu': PolynomialOrders(0, 1)},
            {'i': PolynomialOrders(0, 9), 'qu': PolynomialOrders(0, 1)},
        ),
        # streams fitted alike are grouped whatever groups they are given in
        (
            {'U': PolynomialOrders(0, 1), 'i': PolynomialOrders(0, 1), 'q': PolynomialOrders(2, 3)},
            {'iu': PolynomialOrders(0, 1), 'q': PolynomialOrders(2, 3)},
        ),
        ({'qu': PolynomialOrders(2, 5)}, {'qu': PolynomialOrders(2, 5)}),
    ],
)
def test_per_stream_groups(legendre, expected):
    assert _per_stream_groups(legendre, 'IQU') == expected


class TestSplineDrift:
    def test_round_trips_through_yaml_per_stream(self):
        spline = SplineDriftConfig(samples_per_knot={'i': 2000, 'qu': 560})
        config = _demodulated(TemplatesConfig(spline_drift=spline))
        assert MapMakingConfig.load_dict(yaml.safe_load(config._to_yaml())) == config

    def test_per_stream_needs_demodulated_data(self):
        templates = TemplatesConfig(spline_drift=SplineDriftConfig(samples_per_knot={'qu': 500}))
        with pytest.raises(ValueError, match='per stream requires demodulated=True'):
            MapMakingConfig(templates=templates)


@pytest.mark.parametrize(
    ('value', 'expected'),
    [
        (True, DiagnosticsConfig()),
        (False, None),
        ({'residual_map': False}, DiagnosticsConfig(residual_map=False)),
        ({'chi2': False, 'bands': [], 'residual_map': False}, None),
    ],
)
def test_diagnostics_load_from_a_bool_or_options(value, expected):
    config = MapMakingConfig.load_dict({'diagnostics': value})
    assert config.diagnostics_config == expected
