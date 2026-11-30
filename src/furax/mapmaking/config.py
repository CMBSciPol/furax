"""Hierarchical configuration system for mapmaking runs."""

import math
from dataclasses import asdict, dataclass, field, fields
from enum import Enum
from pathlib import Path
from typing import Any, Literal, NamedTuple, Self

import jax.numpy as jnp
import yaml
from jax.typing import DTypeLike

from furax.mapmaking._serialization import deserialize, serialize
from furax.obs.landscapes import ProjectionType
from furax.obs.stokes import ValidStokesLiteral

# Docs order: main config first, then its sub-configs grouped by topic.
__all__ = [
    'MapMakingConfig',
    'PointingConfig',
    'WeightingConfig',
    'WeightingMode',
    'NoiseSource',
    'NoiseFitConfig',
    'LowRankNoiseFitConfig',
    'CirculantBridgeConfig',
    'SolverConfig',
    'DiagnosticsConfig',
    'TwoLevelConfig',
    'GapsConfig',
    'GapTreatment',
    'NestedConfig',
    'ExplicitGapsConfig',
    'LandscapeConfig',
    'HealpixConfig',
    'WCSConfig',
    'SkyPatch',
    'TemplatesConfig',
    'PolynomialOrders',
    'SplineDriftConfig',
    'BinsConfig',
    'AzimuthSynchronousConfig',
    'HWPSynchronousConfig',
    'AzimuthHWPSynchronousConfig',
    'BinnedAzimuthHWPSynchronousConfig',
    'SplineHWPSynchronousConfig',
    'T2PConfig',
    'GroundConfig',
    'SotodlibConfig',
]


class WeightingMode(Enum):
    """Structure of the weighting matrix (see [`WeightingConfig.mode`][])."""

    IDENTITY = 'identity'
    """No weighting (identity matrix)."""

    DIAGONAL = 'diagonal'
    """Diagonal weighting, from the white level of the noise model."""

    TOEPLITZ = 'toeplitz'
    """Banded Toeplitz weighting, from the PSD of the noise model."""

    LOW_RANK = 'low_rank'
    """Detector-correlated weighting: a diagonal plus a few common modes per frequency bin."""


class NoiseSource(Enum):
    """Where the noise model used for weighting comes from (see [`WeightingConfig.source`][])."""

    FIT = 'fit'
    """Fit the noise model from the TOD PSD."""

    PRECOMPUTED = 'precomputed'
    """Read precomputed noise parameters from the data pipeline."""


class GapTreatment(Enum):
    r"""How the flagged samples (the gaps) are treated in the noise weighting.

    The gaps carry no information on the sky, but a correlated $N^{-1}$ mixes them with the good
    samples around them, so their content matters. The treatments differ in what they assume there,
    with $M$ the mask of the good samples:

    - `MASK` sets the gaps to zero, in the data and in the model of the sky: the weight is
      $M N^{-1} M$. The map is unbiased, but has the minimum variance only if $N$ is diagonal: a
      correlated weight takes the zeros for real samples. It is the cheapest treatment.
    - `NESTED` gives the gaps no weight at all: the weight is $M (M N M)^{-1} M$, with the inverse
      taken over the good samples. The map is unbiased and has the minimum variance, up to the
      accuracy of an inner solve in each step of the solver, which makes the steps expensive.
    - `EXPLICIT` models each gap by a spline, whose amplitudes are solved for with the map. The map
      is unbiased, and tends to that of `NESTED` as the knots get closer. The steps are cheaper than
      those of `NESTED`, but the solver may need more of them, and holds the amplitudes in memory.

    Which one to choose:

    - `EXPLICIT`, the default, suits most maps with correlated weights.
      `ExplicitGapsConfig.resolution` trades the noise of the map against the number of amplitudes.
    - `MASK` is meant for diagonal weights, where it is exact: they always use it, whatever
      the treatment configured. Under a correlated weight, prefer another treatment.
    - `NESTED` suits small runs, as a reference for the others. It needs
      `MapMakingConfig.detector_tile_size = 0`.
    """

    MASK = 'mask'
    """Set the gaps to zero: exact for diagonal weights, suboptimal for correlated ones."""

    NESTED = 'nested'
    """Weight the good samples alone: unbiased and minimum-variance, but expensive."""

    EXPLICIT = 'explicit'
    """Solve for a spline in each gap with the map: unbiased and close to minimum-variance."""


@dataclass
class TwoLevelConfig:
    """Options for the two-level (deflation) preconditioner.

    The eigenpairs of the system matrix (possibly preconditioned) are estimated by thick-restart
    Lanczos ([`lanczos_tr`][furax.linalg.lanczos_tr]) before the solve, and deflated by
    [`make_two_level_preconditioner`][furax.mapmaking.preconditioner.make_two_level_preconditioner].
    Each Lanczos step costs one product with the system matrix, like a CG iteration.

    Examples:
        YAML config section, under `solver`

            two_level:
                rank: 20
    """

    rank: int = 20
    """Number of eigenpairs to deflate."""

    which: Literal['small', 'large', 'both'] = 'small'
    """Which end of the spectrum to deflate.

    - `'small'`: the `rank` smallest eigenvalues.
    - `'large'`: the `rank` largest eigenvalues.
    - `'both'`: half of `rank` at each end, the extra one at the large end if `rank` is odd.

    Deflation pays at the end that sets the condition number, which depends on the system, e.g.
    on the noise model. The mapmaker logs the eigenvalue range of the deflated pairs.
    """

    spectrum: Literal['preconditioned', 'system'] = 'preconditioned'
    r"""Spectrum whose eigenvalues are deflated.

    - `'preconditioned'`: that of $M A$, the block-Jacobi preconditioned system.
    - `'system'`: that of $A$, the bare system operator.
    """

    krylov_size: int | None = None
    """Size of the Lanczos Krylov subspace, larger than `rank`. Defaults to `2 * rank`."""

    max_restarts: int = 20
    """Maximum number of Lanczos restart cycles."""

    tol: float = 1e-6
    """Relative tolerance on the Lanczos residual bound of each eigenpair."""

    seed: int = 0
    """Seed of the random Lanczos starting vector."""

    def __post_init__(self) -> None:
        if self.rank < 1:
            raise ValueError(f'rank must be >= 1, got {self.rank}')


@dataclass
class DiagnosticsConfig:
    r"""Goodness-of-fit statistics of the solution, from one more pass over the data.

    The residual $r = d - J \hat x$ of each detector tile, against every unknown solved for (the
    map, the template and the gap amplitudes), gives the $\chi^2 = r^\top W' r$ of each detector
    under the weight of the system, reported per good sample. Under a correct noise model and the
    exact inverse noise weight it is close to 1; a weight that is not exactly $N^{-1}$ on the good
    samples (inner masking, a truncated band, coarse gap splines) or a noise model fitted on the
    same data moves it, so compare detectors and observations rather than read it absolutely.
    Under a low-rank noise model, it splits into that of each detector, its residual less the
    correlated modes fitted to the observation, and that of the modes, per observation.

    `diagnostics: true` turns every diagnostic on; each can be turned off on its own.

    Examples:
        The $\chi^2$ in bands of a demodulated SAT TOD at 8 Hz, without the residual map

            diagnostics:
                bands: [0.01, 0.1, 1.0]
                residual_map: false
    """

    chi2: bool = True
    r"""The $\chi^2$ of each detector and observation."""

    bands: tuple[float, ...] = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 1.8)
    r"""Interior edges, in Hz, of the frequency bands the $\chi^2$ of each detector is split into,
    each normalized by the share of the band in the samples: the first band starts at 0, the last
    ends at the Nyquist frequency. Empty for no split."""

    residual_map: bool = True
    """The residual binned under the white-noise weight, where sky- or ground-fixed signal the
    model missed shows up."""

    def __post_init__(self) -> None:
        self.bands = tuple(float(b) for b in self.bands)
        if list(self.bands) != sorted(set(self.bands)) or any(b <= 0 for b in self.bands):
            raise ValueError(f"'bands' must be positive and increasing, got {self.bands}")

    @property
    def enabled(self) -> bool:
        """Whether any diagnostic is on, which takes the pass over the data."""
        return self.chi2 or bool(self.bands) or self.residual_map


@dataclass
class SolverConfig:
    """Options for the iterative (conjugate gradient) solver.

    Examples:
        YAML config section

            solver:
                rtol: 1.0e-6  # needs the decimal point, else PyYAML reads it as a string
                max_steps: 1000
    """

    rtol: float = 1e-6
    """Relative tolerance."""

    atol: float = 0
    """Absolute tolerance."""

    max_steps: int = 1_000
    """Maximum allowed number of iterations steps."""

    stabilise_every: int = 50
    """Number of CG steps between two recomputations of the residual from the system, which
    counter the drift of its recursive update. Each costs one more application of the system."""

    verbose: bool = False
    """Log the residual norm at every iteration."""

    two_level: TwoLevelConfig | None = None
    """Two-level preconditioner options. `None` uses the block-Jacobi preconditioner alone."""

    checkpoint_every: int | None = None
    """Number of CG steps between two checkpoints of the solution. `None` for no checkpoints."""

    @property
    def options(self) -> dict[str, Any]:
        """Dictionary of solver options, minus `verbose`, `two_level` and `checkpoint_every`."""
        excluded = ('verbose', 'two_level', 'checkpoint_every')
        return {k: v for k, v in asdict(self).items() if k not in excluded}


@dataclass
class NoiseFitConfig:
    r"""Options for fitting a parametric $1/f$ noise model to each detector's TOD PSD.

    Examples:
        Fill the flagged samples by linear interpolation (the default)

            fitting:
                fill: linear

        Fill them with the modes common to the detectors

            fitting:
                fill: pca
                pca_modes: 5

        Use the values they hold

            fitting:
                fill: null
    """

    max_iter: int = 1_000
    """Maximum number of minimiser iterations."""

    tol: float = 1e-10
    """Relative minimiser tolerance (step size and function value change)."""

    min_freq_nyquist: float = 1e-8
    r"""Only use $f \geq$ `min_freq_nyquist` $\times f_\mathrm{Nyquist}$ for noise fitting."""

    max_freq_nyquist: float = 1.0
    r"""Only use $f <$ `max_freq_nyquist` $\times f_\mathrm{Nyquist}$ for noise fitting.

    The fit also leaves out the frequencies above the low-pass cutoff of the TOD, when the
    observation records one.
    """

    low_freq_nyquist: float = 0.02
    r"""PSD at $f <$ `low_freq_nyquist` $\times f_\mathrm{Nyquist}$ assumed dominated by $1/f$."""

    high_freq_nyquist: float | None = None
    r"""The white band starts at `high_freq_nyquist` $\times f_\mathrm{Nyquist}$.

    The mean PSD over the white band is the level of a [`WhiteNoiseModel`][] fit, and the starting
    level of a [`OneOverFNoiseModel`][] fit, which then fits the level over every frequency.

    By default (`None`), the white band is the top octave of the frequencies fitted: those above
    half the highest one, set by the Nyquist frequency, `max_freq_nyquist` or the low-pass cutoff of
    the TOD.
    """

    fill: Literal['linear', 'pca'] | None = 'linear'
    """How to fill the flagged samples before estimating the PSD.

    - `None`: use the flagged samples as they are.
    - `'linear'`: linear interpolation across each gap. Detectors are filled separately.
    - `'pca'`: common modes across detectors combined with linear interpolation of the residual.
      This requires `detector_tile_size=0`.
    """

    pca_modes: int = 3
    """The number of modes common to the detectors (when `fill` is `'pca'`)."""

    mask_hwp_harmonics: bool = True
    """Mask HWP harmonics: $1f$, $2f$, $4f$."""

    mask_ptc_harmonics: bool = False
    """Mask PTC harmonics: $1f$, $2f$."""

    freq_mask_width: float = 0.5
    """Full width of the frequency mask (if used) around HWP and PTC harmonics, in Hz."""

    ptc_freq: float = 1.4
    """PTC frequency used for masking (if used), in Hz."""

    def __post_init__(self) -> None:
        if self.pca_modes < 1:
            raise ValueError(f"'pca_modes' must be >= 1, got {self.pca_modes}")


@dataclass
class CirculantBridgeConfig:
    """The padding after the data of each observation under the circulant low-rank weight.

    The weight applies across the end of the buffer to its start: without padding, the end of the
    data meets its start there, and the step between them spreads noise into the map. Every
    observation gets at least `length` of padding, more when its bucket pads it further. With
    explicit gaps, a cubic spline over the whole padding, solved for with the map, bridges the end
    of the data to its start across it; under other gap treatments, the padding is left empty.

    The knots of the spline are `resolution` apart next to the data, where the noise it bridges is
    correlated with the data, and their spacing grows by `growth` towards the middle of the
    padding, where a smooth spline is all the noise needs: a long padding takes few more
    amplitudes than a short one.
    """

    length: float = 32.0
    """The least padding after the data, in seconds."""

    resolution: float = 6.4
    """The knot spacing of the spline next to the data, in seconds."""

    growth: float = 1.5
    """The factor by which the knot spacing grows towards the middle of the padding; 1 for
    uniform knots."""

    def __post_init__(self) -> None:
        if self.length <= 0:
            raise ValueError(f"'length' must be positive, got {self.length}")
        if self.resolution <= 0:
            raise ValueError(f"'resolution' must be positive, got {self.resolution}")
        if self.growth < 1:
            raise ValueError(f"'growth' must be at least 1, got {self.growth}")


@dataclass
class LowRankNoiseFitConfig:
    r"""Options for fitting a detector-correlated noise model: a diagonal plus a few common modes.

    The model is $N(f) = D_b + V G_b V^\top$ in each frequency bin $b$. The modes $V$ are the
    same at every frequency: they are the leading eigenvectors of the channel covariance averaged
    over `mode_band`, each channel whitened by its level in `whitening_band`, kept above the
    largest eigenvalue that pure noise would give at `threshold_quantile`. The band should be where
    the correlated noise dominates the white noise: for demodulated data, below the low-pass of
    the demodulation. In each bin, the power of the amplitudes of the modes gives the diagonal
    core $G_b$, and the power left in each channel once they are projected out gives $D_b$. Below
    the first edge the first bin applies; above the last edge the noise is uncorrelated and white.

    Unless `bin_edges` gives them in Hz, the bins grow geometrically by `bin_ratio` up to the top
    of `mode_band`, and none holds fewer than `min_bin_frequencies` frequencies of the shortest
    observation of its bucket: the observations of a bucket share their bins, and shorter ones
    have fewer, wider bins at low frequency.
    """

    bin_edges: tuple[float, ...] | None = None
    """Frequency bin edges in Hz, increasing, up to the top of `mode_band`; by default, from
    `bin_ratio`."""

    bin_ratio: float = 1.1
    """The ratio between consecutive bin edges."""

    min_bin_frequencies: int = 10
    """The fewest frequencies of the shortest observation in a bin."""

    mode_band: tuple[float, float] = (1e-4, 1.8)
    """Frequency band in Hz over which the channel covariance gives the modes."""

    max_modes: int = 50
    """Maximum number of correlated modes."""

    threshold_quantile: float = 0.999
    """Quantile of the largest noise eigenvalue a mode must exceed, between 0.9 and 0.999."""

    taper: float = 2.0
    """Duration in seconds of the cosine taper applied to each end of the observation."""

    whitening_band: tuple[float, float] = (0.5, 1.8)
    """Frequency band in Hz where each channel is assumed white, to set its noise level."""

    deproject: bool = True
    """Whether to fit the model on the TOD less its fit by the configured templates, which their
    amplitudes absorb in the solve, rather than on the TOD itself."""

    bridge: CirculantBridgeConfig | None = field(default_factory=CirculantBridgeConfig)
    """The padding, and its spline, between the end of the data and its start, where the weight
    wraps around; `None` for none."""

    def __post_init__(self) -> None:
        edges = self.bin_edges
        if edges is not None and (len(edges) < 2 or list(edges) != sorted(set(edges))):
            raise ValueError(f'Expected at least two increasing bin edges, got {edges}')
        if edges is not None and edges[-1] > self.mode_band[1]:
            raise ValueError(f'The bin edges {edges} end above the mode band {self.mode_band}')
        if self.bin_ratio <= 1 or self.min_bin_frequencies < 1:
            raise ValueError(
                f'Expected bin_ratio > 1 and min_bin_frequencies >= 1, got {self.bin_ratio} and'
                f' {self.min_bin_frequencies}'
            )
        if not 0 <= self.mode_band[0] < self.mode_band[1]:
            raise ValueError(
                f'Expected an increasing, non-negative mode band, got {self.mode_band}'
            )
        if not 0.9 <= self.threshold_quantile <= 0.999:
            raise ValueError(
                f'threshold_quantile must be in [0.9, 0.999], got {self.threshold_quantile}'
            )


@dataclass
class WeightingConfig:
    """Configuration for the inverse-noise / weighting matrix used in mapmaking.

    Examples:
        Diagonal (white noise) weighting using precomputed noise parameters

            weighting:
                mode: diagonal
                source: precomputed

        Toeplitz ($1/f$) weighting

            weighting:
                mode: toeplitz
                correlation_length: 1000
    """

    mode: WeightingMode = WeightingMode.DIAGONAL
    """Matrix structure."""

    source: NoiseSource = NoiseSource.FIT
    """Where the noise model comes from."""

    correlation_length: int = 1_000
    """Toeplitz bandwidth in samples.  Only relevant in `TOEPLITZ` mode."""

    fitting: NoiseFitConfig = field(default_factory=NoiseFitConfig)
    """Options for fitting the noise PSD to the data."""

    low_rank: LowRankNoiseFitConfig = field(default_factory=LowRankNoiseFitConfig)
    """Options for fitting the detector-correlated noise model. Only relevant in `LOW_RANK` mode."""

    @property
    def diagonal_matrix(self) -> bool:
        """True when the inverse-noise matrix is diagonal (identity or white)."""
        return self.mode not in (WeightingMode.TOEPLITZ, WeightingMode.LOW_RANK)


@dataclass
class HealpixConfig:
    """Configuration for a HEALPix output map."""

    nside: int = 512
    """HEALPix resolution parameter."""

    ordering: Literal['nest', 'ring'] = 'ring'
    """Pixel ordering scheme."""


@dataclass
class SkyPatch:
    """Explicit rectangular sky patch for WCS map construction."""

    center: tuple[float, float]
    """Center ``(ra, dec)`` in degrees."""

    width: float
    """Width in degrees."""

    height: float
    """Height in degrees."""


@dataclass
class WCSConfig:
    """Configuration for a WCS-projected output map.

    The map extent is determined by exactly one of three mutually exclusive modes:

    - read from `geometry_file` (shape and WCS come from the file, all other fields ignored);
    - an explicit `patch` pixelised at `resolution`; or
    - automatic footprint detection from the observations (when neither is set), also pixelised
        at `resolution`.

    `projection` applies to the `patch`/auto modes only.
    """

    projection: ProjectionType = ProjectionType.CAR
    """WCS projection type."""

    resolution: float = 4.0
    """Pixel resolution in arcminutes."""

    geometry_file: str | None = None
    """Path to a FITS/HDF map file to read shape and WCS from via `pixell.enmap.read_map_geometry`."""

    patch: SkyPatch | None = None
    """Explicit sky patch definition."""

    def __post_init__(self) -> None:
        if self.geometry_file is not None and self.patch is not None:
            raise ValueError('geometry_file and patch are mutually exclusive.')

    @property
    def has_geometry(self) -> bool:
        """True if geometry is fixed by the configuration"""
        return self.geometry_file is not None or self.patch is not None


@dataclass
class LandscapeConfig:
    """Configuration of the output sky map: its Stokes components and pixelisation.

    Exactly one of `healpix` or `wcs` must be set.

    Examples:
        HEALPix output

            landscape:
                stokes: IQU
                healpix:
                    nside: 512

        WCS output, automatic footprint detection at 4 arcmin resolution

            landscape:
                stokes: IQU
                wcs:
                    resolution: 4.0

        WCS output, explicit patch

            landscape:
                stokes: IQU
                wcs:
                    resolution: 4.0
                    patch:
                        center: [30.0, -10.0]  # ra, dec in degrees
                        width: 20.0
                        height: 10.0

        WCS output, geometry read from a file

            landscape:
                stokes: IQU
                wcs:
                    geometry_file: /path/to/map.fits
    """

    stokes: ValidStokesLiteral = 'IQU'
    """Which Stokes components (`'I'`, `'QU'`, `'IQU'`, or `'IQUV'`) the output map holds."""

    healpix: HealpixConfig | None = None
    """HEALPix pixelisation. Mutually exclusive with ``wcs``."""

    wcs: WCSConfig | None = None
    """WCS (CAR) pixelisation. Mutually exclusive with ``healpix``."""

    def __post_init__(self) -> None:
        if (self.healpix is None) == (self.wcs is None):
            raise ValueError('exactly one of healpix or wcs must be set.')


class PolynomialOrders(NamedTuple):
    """A polynomial order range, inclusive."""

    min_order: int = 0
    """Lowest polynomial order in the range."""

    max_order: int = 3
    """Highest polynomial order in the range."""

    @property
    def n_orders(self) -> int:
        """Number of orders in the inclusive range."""
        return self.max_order - self.min_order + 1


def _per_stream_groups[T](values: T | dict[str, T], stokes: str) -> dict[str, T]:
    """The value of each group of streams fitted alike, keyed by its lowercase streams.

    Streams with the same value are grouped, in the order of `stokes`, whatever groups `values`
    names them in; streams it leaves out are absent. A plain value applies to every stream.

    Examples:
        >>> _per_stream_groups(PolynomialOrders(0, 3), 'IQU')
        {'iqu': PolynomialOrders(min_order=0, max_order=3)}
        >>> orders = PolynomialOrders(0, 1)
        >>> _per_stream_groups({'u': orders, 'Q': orders}, 'IQU')
        {'qu': PolynomialOrders(min_order=0, max_order=1)}
    """
    if not isinstance(values, dict):
        return {stokes.lower(): values}
    per_stream = {s: value for group, value in values.items() for s in group.lower()}
    groups: dict[T, str] = {}
    for s in stokes.lower():
        if (value := per_stream.get(s)) is not None:
            groups[value] = groups.get(value, '') + s
    return {group: value for value, group in groups.items()}


@dataclass
class BinsConfig:
    """Configuration for binning a variable into `n_bins` intervals."""

    n_bins: int = 4
    """Number of bins."""

    interpolate: bool = False
    """Spread each sample over neighbouring bin centres instead of hard-assigning it to its bin.

    Interpolation uses triangular weights, or sin^2 if `smooth` is set.
    """

    smooth: bool = False
    """When `interpolate` is set, use sin^2 weights instead of triangular ones."""


@dataclass
class SplineDriftConfig:
    """Slow drift of each detector, a cubic B-spline of time over the whole observation.

    Unlike a polynomial, the spline is local: each sample is seen by four neighbouring knots, so a
    flagged stretch leaves some knots unconstrained instead of making the template degenerate. The
    drift follows time scales longer than about twice the knot spacing.

    Examples:
        One knot every 560 samples, about 70 s at 8 Hz

            spline_drift:
                samples_per_knot: 560

        Demodulated data: slower drifts on I than on Q and U

            spline_drift:
                samples_per_knot:
                    i: 2000
                    qu: 560
    """

    samples_per_knot: int | dict[str, int] = 500
    """Samples between knots, for every stream or per group of streams of demodulated data.

    A knot count must be known before the timestamps are, so the spacing is in samples, not
    seconds. On a mapping such as `{'i': ..., 'qu': ...}` the streams of a group are fitted
    independently, and a stream left out has no spline template.
    """
    explicit: bool = False
    """If True, amplitudes are solved jointly and returned; if False, deprojected into W."""

    def __post_init__(self) -> None:
        values = (
            self.samples_per_knot.values()
            if isinstance(self.samples_per_knot, dict)
            else [self.samples_per_knot]
        )
        if any(value < 1 for value in values):
            raise ValueError(f'samples_per_knot must be >= 1, got {self.samples_per_knot}')


@dataclass
class AzimuthSynchronousConfig:
    """Scan-synchronous signal: a function of the telescope's azimuth, by scan direction.

    Represents signals that depend only on the azimuth, such as ground pickup, and on the
    direction of the scan if `split_scans`. The function is one of three alternatives, exactly one
    of which is set:

    - `bins`: `n_bins` bins over the azimuth range of each observation;
    - `bin_size`: bins of that size over `azimuth_range`, the same in every observation, which
      `across_observations` needs;
    - `n_knots`: a cubic B-spline, smooth and local, a feature at one azimuth moving only the few
      coefficients around it. Its constant is left out, for a drift or offset template to hold;
      the offset between the two scan directions is kept.

    Examples:
        Demodulated data: Q and U only, 20 spline functions across the azimuth range for each
        scan direction

            azimuth_synchronous:
                n_knots:
                    qu: 20
                split_scans: true

        Ground pickup shared by every observation of the run, per wafer and scan direction, in
        2-degree bins, at three scan elevations and two boresight rolls

            azimuth_synchronous:
                bin_size: 2.0
                azimuth_range: [[100.0, 260.0]]
                split_scans: true
                per_wafer: true
                across_observations: true
                elevations: [50.0, 55.0, 60.0]
                rolls: [-45.0, 45.0]
                explicit: true
    """

    bins: BinsConfig | None = None
    """Azimuth binning, on every stream."""

    n_knots: int | dict[str, int] | None = None
    """Cubic B-spline functions across the azimuth range of the observation, per scan direction,
    for every stream or per group of streams.

    On demodulated data, a mapping such as `{'qu': ...}` fits the Q and U streams only, each
    independently; a stream left out has no template.
    """

    split_scans: bool = False
    """Whether the left- and right-going scans have their own function of the azimuth."""

    per_wafer: bool = False
    """Whether the detectors of a wafer share one function of the azimuth, instead of each
    detector fitting its own. Needs `explicit`: shared amplitudes are solved for with the map."""

    bin_size: float | None = None
    """The width of the azimuth bins, in degrees, over `azimuth_range`."""

    azimuth_range: list[tuple[float, float]] | None = None
    """The azimuth intervals in degrees that bins of `bin_size` split, the same for every
    observation: one, such as `[[100, 260]]`, or several disjoint ones, such as the separate
    patches a run scans. Each interval is widened to a whole number of bins from its start, and
    intervals that then overlap are merged into one, on the grid of the first; the intervals are
    kept so, in increasing order. A sample outside every interval is in no bin. An interval does
    not wrap: it follows the convention of the observations' azimuths, such as [0, 360), and a
    region across the cut is two intervals, such as `[[0, 10], [350, 360]]`."""

    across_observations: bool = False
    """Whether every observation sees the same function of the azimuth at each setting of the
    run, an elevation of `elevations` and a roll of `rolls`: one set of amplitudes for the run.
    Needs `bin_size` and `explicit`; the detectors share it, per wafer if `per_wafer`. The
    amplitudes have one mode per setting, elevations first.

    The sky moves across the azimuth range from one observation to the next, while the pickup
    stays, which separates them. Within one observation, a constant over the bins it scans is
    degenerate with its offsets or drift (Pomme, `spline_drift`): `TemplatesConfig.regularization`
    settles such directions."""

    elevations: tuple[float, ...] | None = None
    """The elevations in degrees at which the run observes, each with its own function of the
    azimuth when `across_observations`. An observation, at constant elevation, sees that of the
    nearest of them: list every elevation of the run."""

    rolls: tuple[float, ...] | None = None
    """The boresight rolls in degrees at which the run observes, each with its own function of
    the azimuth when `across_observations`, as the elevations: a roll moves the wafers over the
    ground. An observation sees that of the nearest to its roll ([`ReaderField.ROLL`][]) at its
    start; `None` for one function whatever the roll."""

    explicit: bool = False
    """If True, amplitudes are solved jointly and returned; if False, deprojected into W."""

    def __post_init__(self) -> None:
        if sum(x is not None for x in (self.bins, self.bin_size, self.n_knots)) != 1:
            raise ValueError("set exactly one of 'bins', 'bin_size' and 'n_knots'")
        if self.per_wafer and not self.explicit:
            raise ValueError(
                "'per_wafer' needs 'explicit': shared amplitudes cannot be marginalized"
            )
        if (self.bin_size is None) != (self.azimuth_range is None):
            raise ValueError("'bin_size' and 'azimuth_range' go together")
        if self.bin_size is not None and self.azimuth_range is not None:
            if self.bin_size <= 0:
                raise ValueError(f"'bin_size' must be positive, got {self.bin_size}")
            self.azimuth_range = _bin_intervals(self.azimuth_range, self.bin_size)
        if self.across_observations and (
            self.bin_size is None or not self.elevations or not self.explicit
        ):
            raise ValueError("'across_observations' needs 'bin_size', 'elevations' and 'explicit'")
        if not self.across_observations and (self.elevations or self.rolls):
            raise ValueError("'elevations' and 'rolls' set the settings of 'across_observations'")
        if self.rolls is not None and not self.rolls:
            raise ValueError("'rolls' lists at least one roll, or is None")
        if self.n_knots is not None:
            values = self.n_knots.values() if isinstance(self.n_knots, dict) else [self.n_knots]
            if any(value < 4 for value in values):
                raise ValueError(f'n_knots must be >= 4, got {self.n_knots}')

    @property
    def n_bins(self) -> int:
        """The number of bins of `bin_size` covering `azimuth_range`."""
        assert self.bin_size is not None and self.azimuth_range is not None
        return sum(round((hi - lo) / self.bin_size) for lo, hi in self.azimuth_range)

    @property
    def n_settings(self) -> int:
        """The number of settings, elevation and roll, with their own function of the azimuth."""
        return len(self.elevations or (None,)) * len(self.rolls or (None,))


def _bin_intervals(intervals: list[tuple[float, float]], size: float) -> list[tuple[float, float]]:
    """`intervals` in increasing order, each widened to whole bins of `size`, overlaps merged.

    Raises:
        ValueError: If an interval does not increase.
    """
    merged: list[tuple[float, float]] = []
    for lo, hi in sorted(intervals):
        if not lo < hi:
            raise ValueError(f"'azimuth_range' intervals must be increasing, got {intervals}")
        if merged and lo < merged[-1][1]:  # merged into the previous interval, on its grid
            lo, end = merged.pop()
            hi = max(hi, end)
        merged.append((lo, lo + size * math.ceil((hi - lo) / size - 1e-9)))
    return merged


@dataclass
class HWPSynchronousConfig:
    """HWP-synchronous signal on a global Fourier (harmonic) basis in HWP angle."""

    n_harmonics: int = 3
    """Number of HWP harmonics to fit."""

    explicit: bool = False
    """If True, amplitudes are solved jointly and returned; if False, deprojected into W."""


@dataclass
class AzimuthHWPSynchronousConfig:
    """Joint azimuth/HWP-synchronous signal: Legendre in azimuth times Fourier in HWP angle."""

    legendre: PolynomialOrders = field(default_factory=lambda: PolynomialOrders(0, 3))
    """Legendre orders for the azimuth-dependent basis."""

    n_harmonics: int = 4
    """Number of HWP harmonics to fit."""

    split_scans: bool = False
    """Fit independent coefficients per subscan instead of shared ones."""

    explicit: bool = False
    """If True, amplitudes are solved jointly and returned; if False, deprojected into W."""


@dataclass
class BinnedAzimuthHWPSynchronousConfig:
    """Joint azimuth/HWP-synchronous signal: azimuth binning times Fourier in HWP angle.

    The binned-azimuth counterpart of [`AzimuthHWPSynchronousConfig`][].
    """

    bins: BinsConfig = field(default_factory=BinsConfig)
    """Azimuth binning."""

    n_harmonics: int = 4
    """Number of HWP harmonics to fit."""

    explicit: bool = False
    """If True, amplitudes are solved jointly and returned; if False, deprojected into W."""


@dataclass
class SplineHWPSynchronousConfig:
    """HWP-synchronous signal whose harmonic amplitudes vary slowly with time.

    The template is built from harmonics of the HWP angle, each carried by a cubic B-spline in
    *time*: `n_knots` (or `samples_per_knot`) sets how fast the amplitude is allowed to vary.
    """

    n_knots: int | None = None
    """Number of spline knots. If set, takes precedence over `samples_per_knot`."""
    samples_per_knot: int | None = 4000
    """Number of samples per knot."""
    harmonics: tuple[int, ...] = (4,)
    """HWP harmonics to fit with splines."""

    explicit: bool = False
    """If True, amplitudes are solved jointly and returned; if False, deprojected into W."""

    def __post_init__(self) -> None:
        if self.n_knots is None and self.samples_per_knot is None:
            raise ValueError("one of 'n_knots' or 'samples_per_knot' must be provided")

    def resolve_n_knots(self, n_samples: int) -> int:
        """Number of spline knots for `n_samples` samples (at least 2).

        Uses `n_knots` directly when set, otherwise derives it from `samples_per_knot`.
        """
        if self.n_knots is not None:
            return max(2, self.n_knots)
        assert self.samples_per_knot is not None  # guaranteed by __post_init__
        return max(2, n_samples // self.samples_per_knot)


@dataclass
class T2PConfig:
    r"""Temperature-to-polarization leakage template (demodulated data only).

    Each detector's Q and U pick up a fraction of its own temperature stream. By default that
    fraction is a free coefficient per detector and stream. Its amplitudes are always solved for
    with the map, never marginalized.

    With `zernike_order`, the coefficients instead follow the instrumental polarization of the
    optics, a polarization field over the focal plane shared by every detector. Off-axis rays
    cross the half-wave plate and the elements in front of it at an angle, which polarizes
    unpolarized light along the plane of incidence, increasingly with the field angle; a tilted or
    decentred element adds a polarization uniform across the field. Written in the focal-plane
    frame as $P(\xi, \eta) = \sum_k c_k Z_k(\xi / R, \eta / R)$ with complex $c_k$ and the Zernike
    polynomials $Z_k$ up to radial order `zernike_order`, it reaches detector $i$, of
    polarization angle $\gamma_i$, as the coefficient $e^{2i\gamma_i} P(\xi_i, \eta_i)$: its real
    part on Q and its imaginary part on U. A few amplitudes per observation replace a coefficient
    per detector.

    With `quadrupole_order` instead, the field is the one that optics symmetric about their axis
    produce. With $\zeta = (-\eta - i\xi) / R$ the complex position of a detector in the focal
    plane, the polarization makes exactly two turns around the axis, $P = \zeta^2 g(|\zeta|^2)$,
    and grows as the square of the field angle near the axis. `quadrupole_order` is the number of
    terms of the polynomial $g$ in $|\zeta|^2$. An axis shifted from the centre of the focal plane
    adds to the field, to first order in the shift, a polarization linear in $\zeta$ and a uniform
    one: `decentred` includes them. The field has `quadrupole_order` complex amplitudes, or
    three times as many if `decentred`.

    Examples:
        Leakage following the instrumental polarization of the optics, up to fourth order across
        the focal plane, fitted in the signal band

            t2p:
                fit_band: [0.03, 0.15]
                decimation_factor: 10
                zernike_order: 4

        The quadrupolar field of optics whose axis may be off the centre of the focal plane, to
        the first correction in the field angle: 6 complex amplitudes

            t2p:
                fit_band: [0.004, 0.1]
                quadrupole_order: 2
    """

    fit_band: tuple[float, float] | None = None
    """Frequency band (in Hz) used to fit the leakage coefficients. `None` uses the full band."""

    decimation_factor: int = 1
    """Decimation factor applied to the I template before fitting."""

    zernike_order: int | None = None
    """Highest radial order of the polarization field over the focal plane.

    `None` fits a free coefficient per detector instead.
    """

    quadrupole_order: int | None = None
    """Number of terms of the quadrupolar polarization field over the focal plane.

    `None` for no such field: the leakage is then a Zernike field if `zernike_order` is set, and a
    free coefficient per detector otherwise. Exclusive with `zernike_order`.
    """

    decentred: bool = True
    """Whether the quadrupolar field includes the terms of an axis shifted from the centre of the
    focal plane. Only with `quadrupole_order`."""

    zernike_radius: float = 0.31
    """Focal-plane radius $R$ in radians, scaling the detector coordinates of the field.

    The default covers the Simons Observatory SATs, whose detectors lie within 17.5 degrees of the
    boresight.
    """

    quadratic: bool = False
    r"""Whether the leakage has a term quadratic in the temperature stream, for a response of the
    detectors nonlinear in the loading.

    The basis then holds, besides the temperature stream $T$ of each detector, the square of its
    fluctuation $(T - \bar T)^2$, band-passed alike, with amplitudes of its own: per detector, or
    a field of its own over the focal plane. It doubles the memory of the template."""

    joint_qu: bool = True
    r"""Whether Q and U share one complex field, $\mathrm{Re}$ on Q and $\mathrm{Im}$ on U, or each
    fit their own. Only with `zernike_order` or `quadrupole_order`."""

    def __post_init__(self) -> None:
        if self.zernike_order is not None and self.zernike_order < 0:
            raise ValueError(f"'zernike_order' must be >= 0, got {self.zernike_order}")
        if self.quadrupole_order is not None and self.quadrupole_order < 1:
            raise ValueError(f"'quadrupole_order' must be >= 1, got {self.quadrupole_order}")
        if self.zernike_order is not None and self.quadrupole_order is not None:
            raise ValueError("'zernike_order' and 'quadrupole_order' are exclusive")
        if self.zernike_radius <= 0:
            raise ValueError(f"'zernike_radius' must be positive, got {self.zernike_radius}")


@dataclass
class CommonModeConfig:
    r"""Polarization common to the detectors, with a slow time dependence (demodulated data only).

    The window and the half-wave plate emit radiation that is partly polarized. All the detectors
    look through them, so they see the same polarization pattern across the focal plane, rising
    and falling together. The pattern is the quadrupolar field of [`T2PConfig`][], or any
    polynomial field with `polynomial_order`, and each of its modes has its own timestream, a cubic
    B-spline of time: a few spline coefficients per knot replace a signal in every detector. The amplitudes are shared by all the detectors of a run,
    so fit one band at a time. They are always solved for with the map, never marginalized.

    The uniform mode, equal for every detector, has the same effect as the polarization of the
    sky, so it removes sky signal at the time scales of the spline: it is off by default.

    Examples:
        The quadrupolar field and the term of a shifted axis, two complex amplitudes per knot, one
        knot every 10 s at 8 Hz

            common_mode:
                samples_per_knot: 80
    """

    samples_per_knot: int = 80
    """Samples between the knots of the time dependence. The amplitudes follow time scales longer
    than about twice the knot spacing."""

    quadrupole_order: int = 1
    """Number of terms of the quadrupolar field, as in [`T2PConfig`][]."""

    decentred: bool = True
    """Whether the field includes the terms of an axis shifted from the centre of the focal plane,
    as in [`T2PConfig`][]."""

    uniform: bool = False
    """Whether the field includes the polarization uniform across the focal plane."""

    polynomial_order: int | None = None
    r"""Highest degree of a polynomial field, in place of the quadrupolar one.

    The field is every monomial $\zeta^p \bar\zeta^q$ with $1 \le p + q \le$ `polynomial_order`
    (and the constant if `uniform`): $(n + 1)(n + 2) / 2 - 1$ complex amplitudes per knot, any
    smooth polarization pattern across the focal plane, not only the quadrupolar one. At order 2
    it holds the quadrupolar field and the term of a shifted axis. `quadrupole_order` and
    `decentred` are then ignored."""

    radius: float = 0.31
    """Focal-plane radius $R$ in radians, scaling the detector coordinates of the field."""

    per_wafer: bool = False
    """Whether each wafer has its own amplitudes of the field, instead of one for the whole focal
    plane."""

    def __post_init__(self) -> None:
        if self.samples_per_knot < 1:
            raise ValueError(f"'samples_per_knot' must be >= 1, got {self.samples_per_knot}")
        if self.quadrupole_order < 1:
            raise ValueError(f"'quadrupole_order' must be >= 1, got {self.quadrupole_order}")
        if self.polynomial_order is not None and self.polynomial_order < 1:
            raise ValueError(f"'polynomial_order' must be >= 1, got {self.polynomial_order}")
        if self.radius <= 0:
            raise ValueError(f"'radius' must be positive, got {self.radius}")


@dataclass
class GroundConfig:
    """Ground pickup template: binned in (azimuth, elevation), always solved for with the map."""

    azimuth_resolution: float = 0.05
    """Azimuth bin width in radians.

    Defaults to 0.05 (~3 deg).
    """

    elevation_resolution: float = 0.05
    """Elevation bin width in radians.

    Defaults to 0.05 (~3 deg).
    """


@dataclass
class TemplatesConfig:
    """Selection and configuration of templates to deproject/fit alongside sky map reconstruction.

    Each field is `None` by default, meaning that template is disabled; setting it to an instance
    of its config class enables the corresponding template with those options.

    Examples:
        YAML config section (enables the spline drift and ground templates)

            templates:
                spline_drift:
                    samples_per_knot: 560
                ground:
                    azimuth_resolution: 0.05
    """

    spline_drift: SplineDriftConfig | None = None
    """Per-detector drift template, a cubic B-spline of time over the observation."""

    azimuth_synchronous: AzimuthSynchronousConfig | None = None
    """Scan-synchronous template, a function of the azimuth: binned or a spline."""

    hwp_synchronous: HWPSynchronousConfig | None = None
    """HWP-synchronous template on a global Fourier (harmonic) basis."""

    azimuth_hwp_synchronous: AzimuthHWPSynchronousConfig | None = None
    """Joint azimuth/HWP-synchronous template, Legendre in azimuth times Fourier in HWP angle."""

    binned_azimuth_hwp_synchronous: BinnedAzimuthHWPSynchronousConfig | None = None
    """Joint azimuth/HWP-synchronous template, binned azimuth times Fourier in HWP angle."""

    spline_hwp_synchronous: SplineHWPSynchronousConfig | None = None
    """HWP-synchronous template whose harmonic amplitudes follow a cubic B-spline in time."""

    t2p: T2PConfig | None = None
    """Temperature-to-polarization leakage template (demodulated data only)."""

    common_mode: CommonModeConfig | None = None
    """Polarization common to the detectors, with a slow time dependence (demodulated data only)."""

    ground: GroundConfig | None = None
    """Ground pickup template, binned in (azimuth, elevation)."""

    wafer_slots: int = field(default=7, metadata={'template': False})
    """Number of wafer slots of the focal plane, over which the templates `per_wafer` group the
    detectors (see [`ReaderField.WAFER_SLOTS`][furax.mapmaking.ReaderField])."""

    regularization: float = field(default=0.0, metadata={'template': False})
    """Ridge regularization strength applied to the template regression."""

    gram_batch_size: int = field(default=4, metadata={'template': False})
    """Number of detectors whose Grams are assembled together.

    Each detector's Gram takes temporary memory comparable to a few of its own timestreams, so this
    stays small; it is applied within each tile of [`MapMakingConfig.detector_tile_size`][]
    detectors.
    """

    @classmethod
    def full_defaults(cls) -> Self:
        """Create a template config with default values for all templates."""
        return cls(
            spline_drift=SplineDriftConfig(),
            azimuth_synchronous=AzimuthSynchronousConfig(n_knots=20),
            hwp_synchronous=HWPSynchronousConfig(),
            azimuth_hwp_synchronous=AzimuthHWPSynchronousConfig(),
            binned_azimuth_hwp_synchronous=BinnedAzimuthHWPSynchronousConfig(),
            t2p=T2PConfig(),
            common_mode=CommonModeConfig(),
            spline_hwp_synchronous=SplineHWPSynchronousConfig(),
            ground=GroundConfig(),
        )

    @property
    def empty(self) -> bool:
        """True when every template is disabled."""
        # a field counts as a template unless marked otherwise
        return all(
            getattr(self, field.name) is None
            for field in fields(self)
            if field.metadata.get('template', True)
        )

    @property
    def detectors_share_amplitudes(self) -> bool:
        """Whether an enabled template has amplitudes that several detectors share."""
        t2p = self.t2p is not None and (
            self.t2p.zernike_order is not None or self.t2p.quadrupole_order is not None
        )
        azimuth = self.azimuth_synchronous is not None and (
            self.azimuth_synchronous.per_wafer or self.azimuth_synchronous.across_observations
        )
        return t2p or azimuth or self.common_mode is not None

    @property
    def across_observations(self) -> bool:
        """Whether an enabled template has amplitudes shared by every observation of the run."""
        section = self.azimuth_synchronous
        return section is not None and section.across_observations

    def implicit_names(self) -> tuple[str, ...]:
        """The enabled templates whose amplitudes are marginalized rather than solved for."""
        return tuple(
            field.name
            for field in fields(self)
            if (section := getattr(self, field.name)) is not None
            and not getattr(section, 'explicit', True)
        )


@dataclass
class NestedConfig:
    """Inner-solver options for the nested-inverse gap weight (`GapTreatment.NESTED`)."""

    inner_steps: int = 20
    """Number of steps of the solve for the flagged samples.

    The solve is a fixed number of preconditioned Chebyshev steps, which keeps the weight linear,
    symmetric and positive semidefinite however few they are; more steps bring it closer to the
    minimum-variance weight.
    """

    def __post_init__(self) -> None:
        if self.inner_steps < 0:
            raise ValueError(f"'inner_steps' must be >= 0, got {self.inner_steps}")


@dataclass
class ExplicitGapsConfig:
    """Options of the spline model of the gaps (`GapTreatment.EXPLICIT`)."""

    resolution: float = 1.0
    """Knot spacing, in seconds, of the spline that models each gap.

    A gap is a B-spline of degree up to 3 as its length allows, on intervals of about this
    duration, rounded to whole samples at the sample rate of the TOD as read (8 samples at 8 Hz).
    At or below one sample period, every flagged sample is its own unknown and the map is the
    minimum-variance one; a larger spacing takes fewer unknowns, and the map stays unbiased.
    """

    probe: bool = True
    """Size the gap amplitudes from the flags in the metadata of the observations, when available.

    This saves memory and does not change the map, unless the metadata misses some flags: a detector
    with more gaps than expected is dropped, and reported in the `over_gap_budget` column of the
    detectors table. If so, set it to `False` to size the amplitudes for any flags within
    `GapsConfig.max_flagged_fraction`.
    """

    preconditioner: Literal['block', 'diagonal'] = 'block'
    """How the gap amplitudes are preconditioned in the solve.

    - `'block'`: the inverse of their Gram under the per-detector noise, white and correlated, on
      blocks of `block_size` consecutive amplitudes of each detector. The correlated noise leaves
      the slow shapes of a long gap far less constrained than its white level says, which the
      diagonal misses. It needs the low-rank weighting; under another, the diagonal is used.
    - `'diagonal'`: the inverse of the diagonal of their Gram under the white noise level.
    """

    block_size: int = 64
    """The number of consecutive amplitudes of a detector in a block of the `'block'`
    preconditioner. Larger blocks precondition better and take memory in proportion: a tile holds
    `block_size` numbers per gap amplitude."""

    def __post_init__(self) -> None:
        if self.resolution < 0:
            raise ValueError(f"'resolution' must be >= 0, got {self.resolution}")
        if self.block_size < 1:
            raise ValueError(f"'block_size' must be >= 1, got {self.block_size}")


@dataclass
class GapsConfig:
    """Configuration options related to the treatment of gaps.

    Detectors with more than `max_flagged_fraction` of their samples flagged are dropped, under any
    `treatment`: they contribute nothing, and are reported in the `over_flagged` column of the
    detectors table. The fraction is over the samples of the observation, not those padding it to
    the length of its bucket. The default, 1, keeps every detector.

    Under the `explicit` treatment, `max_flagged_fraction` also bounds the number of amplitudes of
    the gaps of a detector. Lower it to save memory when a few detectors are mostly flagged, or when
    the amplitudes are not sized from the good ranges (see `ExplicitGapsConfig.probe`).

    Examples:
        Cheap masking of the gaps, suboptimal with correlated weights

            gaps:
                treatment: mask

        Unbiased, minimum-variance nested-inverse weighting

            gaps:
                treatment: nested
                nested:
                    inner_steps: 20

        Gaps modelled by splines solved for with the map (the default), dropping the detectors more
        than half flagged

            gaps:
                treatment: explicit
                max_flagged_fraction: 0.5
                explicit:
                    resolution: 1.0
    """

    treatment: GapTreatment = GapTreatment.EXPLICIT
    """How flagged samples enter the weighting."""

    nested: NestedConfig = field(default_factory=NestedConfig)
    """Inner-solver options (when `treatment` is `NESTED`)."""

    explicit: ExplicitGapsConfig = field(default_factory=ExplicitGapsConfig)
    """Spline options (when `treatment` is `EXPLICIT`)."""

    max_flagged_fraction: float = 1.0
    """Drop the detectors with more than this fraction of their samples flagged."""

    def __post_init__(self) -> None:
        fraction = self.max_flagged_fraction
        if not 0 < fraction <= 1:
            raise ValueError(f"'max_flagged_fraction' must be in (0, 1], got {fraction}")


@dataclass
class PointingConfig:
    """Configuration options for pointing computation.

    Pre-computed (`on_the_fly: false`) pointing with `interpolation: bilinear` caches the projected
    pixel coordinates and recovers interpolation weights on each apply; it requires a WCS/CAR
    landscape (HEALPix is not supported and raises at build time).

    Examples:
        Pre-computed pointing with bilinear sampling (WCS/CAR)

            pointing:
                on_the_fly: false
                interpolation: bilinear

        Pre-computed pointing, nearest-neighbor sampling (fastest)

            pointing:
                on_the_fly: false
    """

    on_the_fly: bool = True
    """Compute pointing on the fly instead of pre-computing pixel indices/coordinates."""

    batch_samples: int | None = None
    """Number of samples per batch of on-the-fly pointing.

    This is an advanced option. See
    [`PointingOperator.batch_samples`][furax.obs.pointing.PointingOperator.batch_samples].
    """

    interpolation: Literal['nearest', 'bilinear'] = 'nearest'
    """Pixel interpolation scheme used when sampling the sky map.

    Pre-computed `'bilinear'` (`on_the_fly: false`) requires a WCS/CAR landscape.

    - ``'nearest'``: nearest-neighbor (default, fastest).
    - ``'bilinear'``: bilinear interpolation using the four nearest pixels.
    """


@dataclass
class SotodlibConfig:
    """Configuration options specific to the sotodlib interface.

    Examples:
        YAML config section

            sotodlib:
                site: so_sat1
                demodulated: true
    """

    # see https://github.com/simonsobs/so3g/blob/master/python/proj/coords.py#L45
    site: Literal['so', 'so_sat1', 'so_sat2', 'so_sat3', 'so_lat'] = 'so'
    """Observatory site identifier"""

    weather: Literal['toco', 'typical'] = 'toco'
    """Atmospheric condition tag for so3g sightline model"""

    demodulated: bool = False
    """Use demodulated TODs (HWP-specific data from sotodlib preprocessing)."""

    downsample: int = 1
    """Integer factor by which each observation is downsampled (useful with `demodulated`).

    Every sample-axis field is downsampled after loading; timestreams are Fourier-resampled to
    avoid aliasing.
    """

    wobble_correction: bool = False
    """Apply HWP wobble correction to the line of sight."""

    noise_source: Literal['preprocess', 'mapmaking'] = 'preprocess'
    """Precomputed noise model to use: preprocessing fits, or the mapmaking white-noise estimate."""

    def __post_init__(self) -> None:
        if self.downsample < 1:
            raise ValueError(f'downsample must be >= 1, got {self.downsample}')


class InjectionMode(Enum):
    """How a simulated sky enters a run (see [`InjectionConfig.mode`][])."""

    ADD = 'add'
    """Add the sky to the TOD of every observation, before anything is derived from them."""

    REPLACE = 'replace'
    """Replace the data by the sky: no noise is left, and the weights must not be fit from them."""

    RESPONSE = 'response'
    """Leave the data alone and solve for the map of the sky alongside the map of the data."""


@dataclass
class InjectionConfig:
    """A simulated sky scanned into the data of a run, to measure what the run does to a signal.

    The signal is the sky seen through the acquisition operator of each observation: its pointing,
    its detectors' polarization angles and, for modulated data, the half-wave plate.
    """

    path: str
    """FITS file of the sky, on the pixelization of the landscape (a WCS map, or a HEALPix map in
    the landscape's ordering). It is written by a run that saves maps, so one can be a template."""

    stokes: ValidStokesLiteral = 'IQU'
    """The Stokes components stored in the file, in order; the others are zero. The temperature
    is needed for the T2P template, which is built from it, in the modes that add it to the TOD."""

    scale: float = 1.0
    """Factor applied to the sky."""

    mode: InjectionMode = InjectionMode.ADD
    """How the sky enters the run.

    The map is linear in the data once the weights, the pointing and the templates are fixed.
    With `response`, they all come from the data alone, and the sky is only a second right-hand
    side of the normal system, solved by a second CG: the result is the map of the sky through the
    run, `MapMakingResults.injected_map`, without another pass over the data.

    `add` also lets the sky into what is derived from the TOD. The T2P basis, built from the I
    stream, then carries the sky's temperature, and a template can absorb the polarization that
    correlates with it: a loss of signal that `response` does not show, since the basis of the data
    does not carry the sky. The map of the data with the sky added, minus the map of the data
    alone, is the same as the response where no template is built from the TOD.
    """


@dataclass
class MapMakingConfig:
    """Top-level configuration for a mapmaking run."""

    scanning_mask: bool = False
    """Drop samples outside each observation's scanning intervals."""

    sample_mask: bool = False
    """Zero out TOD samples flagged invalid (glitches/cuts)."""

    hits_cut: float = 1e-2
    """Drop pixels whose hit count is below this threshold times the 95th-percentile hit count."""

    cond_cut: float = 1e-2
    """Drop pixels whose weight matrix rcond is smaller than this threshold."""

    double_precision: bool = True
    """Run the pipeline in float64 (`True`) or float32 (`False`); see [`dtype`][].

    The multi-observation mapmaker always reads the TOD in float32, and converts each detector
    batch to [`dtype`][] before using it.
    """

    pointing: PointingConfig = field(default_factory=PointingConfig)
    """Pointing computation options."""

    weighting: WeightingConfig = field(default_factory=WeightingConfig)
    """Inverse-noise weighting / noise model options."""

    debug: bool = True
    """Run mapmaking solve twice to determine JIT time, and compute the reprojected map."""

    solver: SolverConfig = field(default_factory=SolverConfig)
    """Iterative (conjugate gradient) solver options."""

    gaps: GapsConfig = field(default_factory=GapsConfig)
    """Treatment of flagged samples in the correlated-noise weighting."""

    landscape: LandscapeConfig = field(
        default_factory=lambda: LandscapeConfig(healpix=HealpixConfig())
    )
    """Output sky map: Stokes components and pixelisation."""

    templates: TemplatesConfig | None = None
    """Template deprojection options. `None` disables all templates."""

    pomme_tau: int | None = None
    """Enable the Pomme QU estimator, deprojecting baselines of this many samples (`None`: off)."""

    max_buckets: int = 4
    """Largest number of buckets observations are grouped into, by length.

    More buckets pad the samples less but cost a compilation each; see [`furax.mapmaking.layout`][]
    for how to choose it.
    """

    detector_tile_size: int = 16
    """Detectors per tile, the unit of work of the mapmaker.

    Each observation is split into tiles of this many detectors, spread over the devices: beyond
    the TOD itself, everything computed from it only takes memory in proportion to the tile rather
    than to the whole observation. An observation's last tile is padded with empty detectors. A
    size of 0 makes each observation one tile, as wide as the widest of its bucket (required for
    the nested gap treatment with a non-diagonal noise model).
    """

    fft_friendly_sample_count: bool = False
    """Whether to pad observation lengths to an FFT-friendly length.

    Such a length is a product of the factors 2, 3 and 5, which typically adds below 1% of samples.
    FFTs over the whole length of an observation are several times faster at those lengths than at
    one with a large prime factor. Anything that does not take such FFTs only pays for the padding.
    The low-rank weighting, whose every application takes such FFTs, requires it.
    """

    sotodlib: SotodlibConfig | None = None
    """Options specific to the sotodlib interface. `None` when not using sotodlib data."""

    injection: InjectionConfig | None = None
    """A simulated sky to add to the data, or to replace them with. `None` for none."""

    diagnostics: DiagnosticsConfig | bool = False
    """Goodness-of-fit statistics of the solution, at the cost of one more pass over the data:
    `true` for all of them, `false` for none (see [`DiagnosticsConfig`][])."""

    def __post_init__(self) -> None:
        """Validate cross-field constraints that hold regardless of which mapmaker runs."""
        if self.max_buckets < 1:
            raise ValueError(f'max_buckets must be >= 1, got {self.max_buckets}')
        if self.detector_tile_size < 0:
            raise ValueError(f'detector_tile_size must be >= 0, got {self.detector_tile_size}')
        if (
            self.landscape.healpix is not None
            and self.landscape.healpix.ordering == 'nest'
            and self.pointing.interpolation == 'bilinear'
        ):
            raise ValueError('Bilinear pointing needs ring ordering: set healpix.ordering to ring.')
        if self.detector_tile_size and self.gap_treatment == GapTreatment.NESTED:
            raise ValueError(
                'the nested gap treatment works on whole observations: set '
                f'detector_tile_size to 0 (got {self.detector_tile_size})'
            )
        if (
            self.detector_tile_size
            and self.weighting.mode != WeightingMode.IDENTITY
            and self.weighting.source == NoiseSource.FIT
            and self.weighting.fitting.fill == 'pca'
        ):
            raise ValueError(
                'the PCA fill of weighting.fitting works on whole observations: set '
                f'detector_tile_size to 0 (got {self.detector_tile_size})'
            )
        if (
            self.injection is not None
            and self.injection.mode == InjectionMode.REPLACE
            and self.weighting.mode != WeightingMode.IDENTITY
            and self.weighting.source == NoiseSource.FIT
        ):
            raise ValueError(
                'injection.mode=replace removes the noise from the data, so the weights cannot '
                'be fit from them: set weighting.source to precomputed.'
            )
        if self.pomme_tau is not None:
            self._check_pomme()
        if isinstance(self.diagnostics, bool):
            self.diagnostics = DiagnosticsConfig() if self.diagnostics else False
        if self.weighting.mode == WeightingMode.LOW_RANK:
            self._check_low_rank()
        if self.templates is not None and not self.binned:
            self._check_explicit_templates()
        if (templates := self.templates) is not None:
            for label, polarized in (
                ('T2P', templates.t2p),
                ('common-mode', templates.common_mode),
            ):
                if polarized is None:
                    continue
                if not self.demodulated:
                    raise ValueError(f'The {label} template requires demodulated=True.')
                if 'QU' not in self.landscape.stokes:
                    raise ValueError(
                        f'The {label} template requires Q and U streams in landscape.stokes (got '
                        f'{self.landscape.stokes!r}).'
                    )
            azimuth, drift = templates.azimuth_synchronous, templates.spline_drift
            for name, per_stream in (
                ('azimuth_synchronous.n_knots', None if azimuth is None else azimuth.n_knots),
                (
                    'spline_drift.samples_per_knot',
                    None if drift is None else drift.samples_per_knot,
                ),
            ):
                if isinstance(per_stream, dict):
                    self._check_stream_groups(f'templates.{name}', per_stream)

    def _check_low_rank(self) -> None:
        """Check that the detector-correlated weighting supports the config."""
        if self.weighting.source != NoiseSource.FIT:
            raise ValueError('weighting.mode=low_rank requires weighting.source=fit.')
        if self.gaps.treatment == GapTreatment.NESTED:
            # the nested weight solves with a banded Toeplitz N⁻¹, which the low-rank one is not
            raise ValueError('weighting.mode=low_rank requires gaps.treatment=mask or explicit.')
        if not self.fft_friendly_sample_count:
            raise ValueError('weighting.mode=low_rank requires fft_friendly_sample_count=true.')

    def _check_explicit_templates(self) -> None:
        """Check that no template is implicit: a correlated weight needs them all explicit."""
        assert self.templates is not None
        if implicit := self.templates.implicit_names():
            # marginalizing amplitudes needs their exact Gram under the weight, which only a
            # diagonal weight provides
            raise ValueError(
                f'weighting.mode={self.weighting.mode.value} requires explicit templates: set '
                'explicit=true for ' + ', '.join(implicit)
            )

    def _check_pomme(self) -> None:
        """Check that Pomme supports the config."""
        if self.pomme_tau is None or self.pomme_tau < 2:
            raise ValueError(f'Pomme requires pomme_tau >= 2 samples (got {self.pomme_tau}).')
        if not self.binned:
            raise ValueError('Pomme requires diagonal weighting (weighting.mode=DIAGONAL).')
        if self.landscape.stokes != 'QU':
            raise ValueError(
                f"Pomme maps Q and U only: set landscape.stokes='QU' (got {self.landscape.stokes!r})."
            )
        if self.demodulated:
            raise ValueError('Pomme does not work with demodulated data.')

    def _check_stream_groups(self, name: str, per_stream: dict[str, Any]) -> None:
        """Check that a template option per stream names each stream of the landscape at most once."""
        if not self.demodulated:
            raise ValueError(f'{name} per stream requires demodulated=True.')
        streams = ''.join(per_stream).upper()
        if not streams:
            raise ValueError(f'{name} names no stream.')
        if extra := sorted(set(streams) - set(self.landscape.stokes)):
            raise ValueError(
                f'{name} names streams {extra} outside landscape.stokes={self.landscape.stokes!r}.'
            )
        if repeated := sorted({s for s in streams if streams.count(s) > 1}):
            raise ValueError(f'{name} names streams {repeated} more than once.')

    @classmethod
    def load_yaml(cls, path: str | Path) -> Self:
        """Load and instantiate a ``MapMakingConfig`` from a YAML file."""
        data = yaml.safe_load(Path(path).read_text())
        return cls.load_dict(data)

    @classmethod
    def load_dict(cls, data: dict[str, Any]) -> Self:
        """Load and instantiate a ``MapMakingConfig`` from a dictionary."""
        return deserialize(cls, data)

    def dump_yaml(self, path: str | Path) -> None:
        """Dump the config to a YAML file.

        The '.yaml' suffix is automatically added if not already present.
        """
        filename = Path(path).with_suffix('.yaml')
        filename.parent.mkdir(parents=True, exist_ok=True)
        filename.write_text(self._to_yaml())

    def _to_yaml(self) -> str:
        """Serialize the config to a YAML string."""
        data = serialize(self)
        return yaml.dump(data, indent=2)

    @property
    def diagnostics_config(self) -> DiagnosticsConfig | None:
        """The diagnostics to compute, if any is on."""
        diagnostics = self.diagnostics
        if isinstance(diagnostics, DiagnosticsConfig) and diagnostics.enabled:
            return diagnostics
        return None

    @property
    def binned(self) -> bool:
        """True when the inverse-noise weighting is diagonal (identity or white)."""
        return self.weighting.diagonal_matrix

    @property
    def gap_treatment(self) -> GapTreatment:
        """The treatment the gaps get: `gaps.treatment`, or the mask under a diagonal weight.

        Under a diagonal weight, the samples do not couple: masking the gaps is all they need.
        """
        return GapTreatment.MASK if self.binned else self.gaps.treatment

    @property
    def demodulated(self) -> bool:
        """True when using demodulated TODs (sotodlib-specific)."""
        return self.sotodlib.demodulated if self.sotodlib is not None else False

    @property
    def use_templates(self) -> bool:
        """True when at least one template is enabled."""
        return (self.templates is not None) and (not self.templates.empty)

    @property
    def read_stokes(self) -> ValidStokesLiteral:
        """The demodulated streams read: those of the map, and I for the T2P template.

        The T2P template is built from the I timestream, which is read even when the map has no I.
        """
        t2p = self.templates is not None and self.templates.t2p is not None
        return 'IQU' if t2p and self.landscape.stokes == 'QU' else self.landscape.stokes

    @property
    def dtype(self) -> DTypeLike:
        """The floating-point dtype used throughout the pipeline, per `double_precision`."""
        return jnp.float64 if self.double_precision else jnp.float32

    @property
    def minimum_buffer_samples(self) -> int:
        """The fewest samples the configured TOD operators accept in an observation's buffer."""
        minimum = self.pomme_tau if self.pomme_tau is not None else 1
        if self.weighting.mode == WeightingMode.TOEPLITZ:
            minimum = max(minimum, self.weighting.correlation_length)
        return minimum

    def bridge_samples(self, sample_rate: float | None) -> int:
        """The padding after the data of an observation, for the circulant low-rank weight to wrap.

        See [`CirculantBridgeConfig`][]. The sample rate, in Hz, is only read under a low-rank
        weight with a bridge.
        """
        if self.weighting.mode != WeightingMode.LOW_RANK or self.weighting.low_rank.bridge is None:
            return 0
        assert sample_rate is not None
        return max(math.ceil(self.weighting.low_rank.bridge.length * sample_rate), 4)
