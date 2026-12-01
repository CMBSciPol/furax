from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Collection
from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha1
from pathlib import Path
from typing import Any, ClassVar, Literal, NamedTuple, Self, overload

import jax
import jax.numpy as jnp
import numpy as np
from astropy.wcs import WCS
from fastquat import Quaternion
from jax.tree_util import register_dataclass
from jaxtyping import Array, Bool, Float, Int, Key, UInt32
from numpy.typing import NDArray
from scipy.fft import next_fast_len

from furax import tree
from furax.obs.coords import quat_to_lonlat
from furax.obs.landscapes import ProjectionType, StokesLandscape
from furax.obs.stokes import (
    StokesI,
    StokesIQU,
    StokesIQUV,
    StokesQU,
    StokesType,
    ValidStokesLiteral,
)

from .noise import OneOverFNoiseModel


class ReaderField(StrEnum):
    """Canonical names of the data fields an observation reader can load.

    Members are plain strings (``StrEnum``), so they interoperate with string keys in
    field dictionaries and set membership tests. Using members instead of bare literals
    makes typos a name-resolution error caught by linting/type-checking.
    """

    METADATA = 'metadata'
    SAMPLE_DATA = 'sample_data'
    VALID_SAMPLE_MASKS = 'valid_sample_masks'
    VALID_SCANNING_MASKS = 'valid_scanning_masks'
    TIMESTAMPS = 'timestamps'
    HWP_ANGLES = 'hwp_angles'
    Q_BORE_DET = 'q_bore_det'
    Q_SKY_BORE = 'q_sky_bore'
    NOISE_MODEL_FITS = 'noise_model_fits'
    FREQUENCY_CUTOFF = 'frequency_cutoff'
    AZIMUTH = 'azimuth'
    ELEVATION = 'elevation'
    ROLL = 'roll'
    LEFT_SCAN_MASK = 'left_scan_mask'
    RIGHT_SCAN_MASK = 'right_scan_mask'
    SCANNING_INTERVALS = 'scanning_intervals'
    WAFER_SLOTS = 'wafer_slots'
    HWPSS_4F = 'hwpss_4f'

    @property
    def per_detector(self) -> bool:
        """Whether the field has a detector axis, always its second-to-last.

        Such a field is `(..., det, samp)`, `(..., det, 4)` or `(det, 1)`. Every other field except the
        metadata is shared by all detectors.
        """
        return self in {
            ReaderField.SAMPLE_DATA,
            ReaderField.VALID_SAMPLE_MASKS,
            ReaderField.Q_BORE_DET,
            ReaderField.NOISE_MODEL_FITS,
            ReaderField.WAFER_SLOTS,
            ReaderField.HWPSS_4F,
        }


@register_dataclass
@dataclass
class HashedObservationMetadata:
    """Hashed version of some metadata fields for JAX compatibility."""

    uid: UInt32[np.ndarray | Array, '']
    telescope_uid: UInt32[np.ndarray | Array, '']
    detector_uids: UInt32[np.ndarray | Array, '*#dets']

    @classmethod
    def from_observation[T](cls, obs: AbstractObservation[T]) -> Self:
        return cls(
            uid=_names_to_uids(obs.name),
            telescope_uid=_names_to_uids(obs.telescope),
            detector_uids=_names_to_uids(obs.detectors),
        )

    @classmethod
    def structure_for(cls, n_dets: int) -> Self:
        zeros = cls(
            uid=np.zeros((), np.uint32),
            telescope_uid=np.zeros((), np.uint32),
            detector_uids=np.zeros(n_dets, np.uint32),
        )
        return tree.as_structure(zeros)

    def split_key(self, key: Key[Array, '*batch']) -> Key[Array, '*batch_and_dets']:
        """Derive one key per detector from each of the given keys.

        Args:
            key: A random key, or a batch of them.

        Returns:
            The keys, with the axes of `detector_uids` after those of the batch.
        """
        fold = jnp.vectorize(jax.random.fold_in, signature='(),()->()')
        key = fold(fold(key, self.uid), self.telescope_uid)
        return fold(key.reshape(*key.shape, *(1,) * self.detector_uids.ndim), self.detector_uids)


def _names_to_uids(names: str | list[str] | np.ndarray) -> UInt32[np.ndarray, ...]:
    """Converts names to unsigned 32-bit integers using hashing."""
    # SHA-1 hash truncated to a non-negative 32-bit integer
    to_int = lambda s: int(sha1(s.encode()).hexdigest(), 16) & 0x7FFFFFFF
    return np.vectorize(to_int, otypes=[np.uint32])(names)


class AbstractObservation[T](ABC):
    """Abstract class for interfacing with any observation data.

    This class defines what data is needed for making maps. It is meant to be
    used as a base class for interfacing with different containers (e.g. toast's
    ``Observation``, sotodlib's ``AxisManager``, litebird_sim's ``Observation``, etc.)
    """

    AVAILABLE_READER_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            ReaderField.METADATA,
            ReaderField.SAMPLE_DATA,
            ReaderField.VALID_SAMPLE_MASKS,
            ReaderField.TIMESTAMPS,
            ReaderField.HWP_ANGLES,
            ReaderField.Q_BORE_DET,
            ReaderField.Q_SKY_BORE,
            ReaderField.NOISE_MODEL_FITS,
            ReaderField.FREQUENCY_CUTOFF,
            ReaderField.WAFER_SLOTS,
        }
    )
    """Supported data field names for all observations"""

    OPTIONAL_READER_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {ReaderField.NOISE_MODEL_FITS, ReaderField.WAFER_SLOTS}
    )
    """Optional data field names"""

    def __init__(self, data: T) -> None:
        self.data = data

    @classmethod
    @abstractmethod
    def from_file(
        cls, filename: str | Path, requested_fields: Collection[str] | None = None
    ) -> AbstractObservation[T]:
        """Loads the observation from a binary file.

        Args:
            filename: The binary file.
            requested_fields: List of data fields needed.
                If None, the entire file is loaded into memory.
                If `[]` (empty list), loads only what's needed to determine buffer shapes.
                Otherwise, loads whatever is needed to satisfy the request.
        """

    @property
    @abstractmethod
    def name(self) -> str:
        """Observation name."""

    @property
    @abstractmethod
    def telescope(self) -> str:
        """Telescope name."""

    @property
    @abstractmethod
    def n_samples(self) -> int:
        """Returns the number of samples in the observation."""

    @property
    @abstractmethod
    def detectors(self) -> list[str]:
        """Returns a list of the detector names."""

    @property
    def n_detectors(self) -> int:
        return len(self.detectors)

    @property
    @abstractmethod
    def sample_rate(self) -> float:
        """Returns the sampling rate (in Hz) of the data."""

    @abstractmethod
    def get_tods(
        self, out: Float[np.ndarray, 'dets samps'] | None = None
    ) -> Float[np.ndarray, 'dets samps']:
        """Returns the timestream data, in the precision it is stored in.

        Returns a host (numpy) array, which the reader moves to the device once. Returning a device
        (jax) array would force a wasteful device->host->device round trip.

        Args:
            out: Array to write the data into, cast to its dtype, at least as large as the data.
                The data fills its leading corner `out[:n_detectors, :n_samples]`, and the
                rest is left as it is.

        Returns:
            The data, as the corner of `out` it was written to when `out` is given.
        """

    @overload
    def get_demodulated_tods(
        self, stokes: Literal['I'], out: np.ndarray | None = None
    ) -> StokesI: ...
    @overload
    def get_demodulated_tods(
        self, stokes: Literal['QU'], out: np.ndarray | None = None
    ) -> StokesQU: ...
    @overload
    def get_demodulated_tods(
        self, stokes: Literal['IQU'], out: np.ndarray | None = None
    ) -> StokesIQU: ...
    @overload
    def get_demodulated_tods(
        self, stokes: Literal['IQUV'], out: np.ndarray | None = None
    ) -> StokesIQUV: ...
    def get_demodulated_tods(
        self, stokes: ValidStokesLiteral = 'IQU', out: np.ndarray | None = None
    ) -> StokesType:
        """Returns demodulated timestream data as a Stokes pytree, in the precision it is stored in.

        Subclasses that support demodulated data should override this method.

        Args:
            stokes: The streams to return, by Stokes parameter.
            out: Array of shape `(len(stokes), dets, samps)` to write the streams into, as in
                [`get_tods`][furax.mapmaking.AbstractObservation.get_tods].
        """
        raise NotImplementedError(f'{type(self).__name__} does not support demodulated TODs')

    @classmethod
    def _scaled_tod(
        cls, tod: Float[np.ndarray, 'dets samps'], scale: float, out: np.ndarray | None
    ) -> Float[np.ndarray, 'dets samps']:
        """`scale` times `tod`, written into `out` as `get_tods` does; see `_scaled_tods`."""
        return cls._scaled_tods([tod], scale, None if out is None else out[None])[0]

    @staticmethod
    def _scaled_tods(
        streams: list[np.ndarray], scale: float, out: np.ndarray | None
    ) -> Float[np.ndarray, 'streams dets samps']:
        """`scale` times each `(dets, samps)` stream of `streams`, stacked as `get_tods` lays them.

        Each stream is scaled straight into the result, so that the data is copied once.
        """
        shape = streams[0].shape
        if out is None:
            tods = np.empty((len(streams), *shape), np.result_type(*streams))
        elif out.shape[0] != len(streams) or any(o < n for o, n in zip(out.shape[1:], shape)):
            raise ValueError(f'out has shape {out.shape}, too small for {len(streams)} x {shape}')
        else:
            tods = out[:, : shape[0], : shape[1]]
        for stream_out, stream in zip(tods, streams, strict=True):
            np.multiply(stream, scale, out=stream_out)
        return tods

    def get_demodulated_noise_model(self, stokes: ValidStokesLiteral = 'IQU') -> OneOverFNoiseModel:
        """The precomputed 1/f model of the noise of each detector in each requested stream.

        Its parameters carry a leading Stokes axis, so I/Q/U may have distinct fit values without
        being separate models. Like [`get_noise_model`][], it holds no correlation across
        detectors or streams.

        Subclasses that support demodulated data should override this method.
        """
        raise NotImplementedError(
            f'{type(self).__name__} does not support demodulated noise models'
        )

    @abstractmethod
    def get_detector_offset_angles(self) -> Float[np.ndarray, ' dets']:
        """Returns the detector offset angles ('gamma')."""

    @abstractmethod
    def get_hwp_angles(self) -> Float[np.ndarray, ' a']:
        """Returns the HWP angles."""

    def get_hwp_frequency(self) -> Float[np.ndarray, '']:
        """Returns the average HWP rotation frequency in Hz."""
        hwp_angles = self.get_hwp_angles()
        timestamps = self.get_timestamps()
        return np.asarray(
            (np.unwrap(hwp_angles)[-1] - hwp_angles[0]) / np.ptp(timestamps) / (2 * np.pi)
        )

    @abstractmethod
    def get_sample_mask(self) -> Bool[np.ndarray, 'dets samps']:
        """Returns boolean sample mask (True=valid) of the TOD."""

    @abstractmethod
    def get_timestamps(self) -> Float[np.ndarray, ' a']:
        """Returns timestamps (sec) of the samples."""

    def get_elapsed_times(self) -> Float[np.ndarray, ' a']:
        """Returns time (sec) of the samples since the observation began."""
        timestamps = self.get_timestamps()
        return timestamps - timestamps[0]

    @abstractmethod
    def get_wcs_shape_and_kernel(
        self,
        resolution_arcmin: float,
        projection: ProjectionType = ProjectionType.CAR,
    ) -> tuple[tuple[int, int], WCS]:
        """Returns the shape and object corresponding to a WCS projection."""

    @abstractmethod
    def get_pointing_and_spin_angles(
        self, landscape: StokesLandscape
    ) -> tuple[Float[Array, ' ...'], Float[Array, ' ...']]:
        """Obtain pointing information and spin angles from the observation."""

    @abstractmethod
    def get_noise_model(self) -> None | OneOverFNoiseModel:
        """The precomputed 1/f model of the noise of each detector, or `None` if the data hold none.

        Each detector is described on its own: the model holds no correlation across detectors.
        """

    def get_frequency_cutoff(self) -> float | None:
        """The frequency in Hz above which the TOD was low-passed, or `None` if it is not known.

        A noise fit uses no frequency above it. The default returns `None`.
        """
        return None

    @abstractmethod
    def get_q_sky_bore(self) -> Float[np.ndarray, 'samp 4']:
        """Returns the boresight orientation in the frame of the map at each time sample."""

    @abstractmethod
    def get_q_bore_det(self) -> Float[np.ndarray, 'det 4']:
        """Returns the detector orientations in the boresight frame."""

    def get_wafer_slots(self) -> Int[np.ndarray, ' det']:
        """Returns the index of the wafer slot of each detector; all in slot 0 by default."""
        return np.zeros(self.n_detectors, dtype=np.int32)

    def get_hwpss_4f(self) -> Float[np.ndarray, 'det 2']:
        """Returns the 4f HWP-synchronous coefficients of each detector, `(cos, sin)`.

        They are those of the signal at four times the HWP angle, in the convention of the
        demodulated Q and U streams.

        Raises:
            NotImplementedError: If the observation does not provide them.
        """
        raise NotImplementedError(f'{type(self).__name__} does not provide the 4f HWPSS')


class AbstractSatelliteObservation[T](AbstractObservation[T]):
    """Class for interfacing with satellite observation data."""


class AbstractGroundObservation[T](AbstractObservation[T]):
    """Class for interfacing with ground-based observation data."""

    AVAILABLE_READER_FIELDS: ClassVar[frozenset[str]] = (
        AbstractObservation.AVAILABLE_READER_FIELDS
        | {
            ReaderField.VALID_SCANNING_MASKS,
            ReaderField.AZIMUTH,
            ReaderField.ELEVATION,
            ReaderField.ROLL,
            ReaderField.LEFT_SCAN_MASK,
            ReaderField.RIGHT_SCAN_MASK,
            ReaderField.SCANNING_INTERVALS,
        }
    )

    OPTIONAL_READER_FIELDS: ClassVar[frozenset[str]] = (
        AbstractObservation.OPTIONAL_READER_FIELDS
        | {
            ReaderField.VALID_SCANNING_MASKS,
            ReaderField.AZIMUTH,
            ReaderField.ELEVATION,
            ReaderField.ROLL,
            ReaderField.LEFT_SCAN_MASK,
            ReaderField.RIGHT_SCAN_MASK,
            ReaderField.SCANNING_INTERVALS,
        }
    )

    @abstractmethod
    def get_scanning_intervals(self) -> NDArray[Any]:
        """Returns scanning intervals.

        The output is a list of the starting and ending sample indices
        """

    @abstractmethod
    def get_left_scan_mask(self) -> Bool[np.ndarray, ' samps']:
        """Returns boolean mask (True=valid) for selection of left-going scans."""

    @abstractmethod
    def get_right_scan_mask(self) -> Bool[np.ndarray, ' samps']:
        """Returns boolean mask (True=valid) for selection of right-going scans."""

    @abstractmethod
    def get_azimuth(self) -> Float[np.ndarray, ' a']:
        """Returns the azimuth of the boresight for each sample."""

    @abstractmethod
    def get_elevation(self) -> Float[np.ndarray, ' a']:
        """Returns the elevation of the boresight for each sample."""

    def get_roll(self) -> Float[np.ndarray, ' a']:
        """Returns the boresight roll angle in radians at each sample; zero by default."""
        return np.zeros(self.n_samples)

    def get_scanning_mask(self) -> Bool[np.ndarray, ' samp']:
        """Returns a boolean sample mask from scanning intervals (True=scanning)."""
        intervals = self.get_scanning_intervals()
        mask = np.zeros(self.n_samples, dtype=bool)
        for l, u in intervals:
            mask[l:u] = True

        return mask

    def get_detector_pointing_lonlat(
        self,
        thin_samples: int = 1,
        use_scanning_mask: bool = True,
        use_degrees: bool = True,
    ) -> tuple[Float[Array, 'det samp'], Float[Array, 'det samp']]:
        """Compute the pointing trajectory in longitude/latitude coordinates for all detectors.

        This method calculates the sky coordinates (longitude, latitude) for each detector
        at each time sample by combining boresight quaternions with detector offset quaternions.

        Args:
            thin_samples (int, default=1):
                Factor by which to subsample the time axis. If > 1, only every nth sample
                is included in the output. Applied after scanning mask if both are used.
            use_scanning_mask (bool, default=True):
                Whether to apply the scanning mask to exclude non-scanning periods.
                When True, only samples during active scanning are included.
            use_degrees (bool, default=True):
                If True, return angles in degrees. If False, return in radians.

        Returns:
            alpha (Float[Array, 'det samp']):
                Longitude coordinates (RA or azimuth) for each detector and sample.
                Shape is (n_detectors, n_samples_final) where n_samples_final depends
                on scanning mask and subsampling.
            delta (Float[Array, 'det samp']):
                Latitude coordinates (Dec or elevation) for each detector and sample.
                Shape is (n_detectors, n_samples_final).

        Notes:
            - The coordinate system depends on the boresight quaternion convention:
              typically equatorial (RA/Dec) or horizontal (Az/El)
            - Processing order: scanning mask is applied first, then subsampling
            - The quaternion multiplication combines the boresight pointing with
              detector offsets to get the absolute pointing of each detector

        Examples:
            >>> # Get pointing in degrees for all detectors
            >>> lon, lat = obs.get_detector_pointing_lonlat()
            >>> print(f"Shape: {lon.shape}")  # (n_dets, n_samples_scanning)

            >>> # Get pointing in radians without scanning mask, subsampled by 10
            >>> lon_rad, lat_rad = obs.get_detector_pointing_lonlat(
            ...     thin_samples=10, use_scanning_mask=False, use_degrees=False
            ... )

        """
        # Get quaternions for boresight and detector offsets
        q_sky_bore = Quaternion.from_array(self.get_q_sky_bore())  # (n_samples,)
        q_bore_det = Quaternion.from_array(self.get_q_bore_det())  # (n_dets,)

        # Apply scanning mask first if requested
        if use_scanning_mask:
            mask = self.get_scanning_mask()  # (n_samples,) boolean array
            q_sky_bore = q_sky_bore[mask]

        # Apply subsampling after masking if requested
        if thin_samples > 1:
            q_sky_bore = q_sky_bore[::thin_samples]

        # Combine boresight pointing with detector offsets via quaternion multiplication
        # Broadcasting: (1, n_final_samples) * (n_dets, 1) -> (n_dets, n_final_samples)
        q_sky_det = q_sky_bore[None, :] * q_bore_det[:, None]

        # Convert quaternions to longitude/latitude angles in radians
        alpha, delta, _ = quat_to_lonlat(q_sky_det)

        # Convert to degrees if requested
        if use_degrees:
            alpha = jnp.degrees(alpha)
            delta = jnp.degrees(delta)

        return alpha, delta


class ObservationBufferShape(NamedTuple):
    """Sizes of the buffers one observation is read into.

    Attributes:
        detector_count: Number of detectors.
        sample_count: Number of time samples per detector.
        interval_count: Number of scanning intervals; 0 when they were not requested.
    """

    detector_count: int
    sample_count: int
    interval_count: int = 0

    @property
    def volume(self) -> int:
        """Number of time-ordered elements, ``detector_count * sample_count``.

        Scanning intervals are metadata rather than samples, so the interval axis does not count.
        """
        return self.detector_count * self.sample_count

    def whole_tiles(self, tile_size: int) -> Self:
        """This shape with its detector count padded up to whole tiles of `tile_size` detectors.

        An observation with no more detectors than one tile is a single tile, left unpadded.

        Args:
            tile_size: Detectors per tile; 0 for a single tile of every detector.

        Examples:
            >>> ObservationBufferShape(100, 10).whole_tiles(64).detector_count
            128
            >>> ObservationBufferShape(50, 10).whole_tiles(64).detector_count
            50
        """
        if tile_size == 0 or self.detector_count <= tile_size:
            return self
        return self._replace(detector_count=-(-self.detector_count // tile_size) * tile_size)

    def fft_friendly(self) -> Self:
        """This shape with its sample count padded up to a product of the factors 2, 3 and 5.

        Examples:
            >>> ObservationBufferShape(10, 101).fft_friendly().sample_count
            108
            >>> ObservationBufferShape(10, 100).fft_friendly().sample_count
            100
        """
        return self._replace(sample_count=next_fast_len(self.sample_count, real=True))


class SampleRanges(NamedTuple):
    """Ranges of the samples of each detector, among its first `n_samples`."""

    n_samples: int
    """The number of samples the ranges are among."""
    ranges: list[Int[np.ndarray, 'range 2']]
    """Per detector, its ranges as sorted, disjoint `[start, stop)` rows."""


class ObservationProbe(NamedTuple):
    """What a probe of an observation reads before the observation is loaded.

    Attributes:
        shape: The sizes of the buffers the observation is read into, an upper bound.
        sample_rate: The sample rate of the TOD as loaded, in Hz; `None` if not requested or
            unknown.
        good_ranges: Per detector loaded, the ranges of its good samples, those not flagged by
            the flags the observation's loaders mask, among the samples loaded; `None` if not
            requested or unknown. The samples loaded may be fewer than `shape.sample_count`:
            those past them pad the buffer and are neither good nor flagged.
    """

    shape: ObservationBufferShape
    sample_rate: float | None = None
    good_ranges: SampleRanges | None = None


class AbstractLazyObservation[T](ABC):
    """Deferred handle to an observation: opens its backing store only when read.

    The default implementation is file-backed, but subclasses are free to back the
    observation by any source (e.g. a preprocessing database) by overriding ``get_data``.
    """

    interface_class: type[AbstractObservation[T]]

    @abstractmethod
    def get_data(self, requested_fields: Collection[str] | None = None) -> AbstractObservation[T]:
        """Loads observation data from the underlying source.

        Args:
            requested_fields: List of data fields needed.
                If None, the entire observation is loaded into memory.
                If `[]` (empty list), loads only what's needed to determine buffer shapes.
                Otherwise, loads whatever is needed to satisfy the request.
        """

    @property
    def name(self) -> str:
        """Human-readable identifier, used e.g. to report observations that failed to load."""
        return type(self).__name__

    def probe(
        self, intervals: bool = False, sample_rate: bool = False, good_ranges: bool = False
    ) -> ObservationProbe:
        """What the mapmaker needs to know of the observation before it is read.

        A probe reports what the observation's metadata tells, without loading its TOD; the
        mapmaker derives the rest. The default opens the observation with a minimal field request
        and reports no good ranges. Subclasses may override it with a cheaper query, and report
        what costs nothing to read even when not requested.

        Args:
            intervals: Whether to count the scanning intervals.
            sample_rate: Whether to report the sample rate.
            good_ranges: Whether to report the good ranges, when the metadata records them.
        """
        available = self.interface_class.AVAILABLE_READER_FIELDS
        fields = []
        if sample_rate and ReaderField.TIMESTAMPS in available:
            # an interface may derive its sample rate from the timestamps
            fields.append(ReaderField.TIMESTAMPS)
        if intervals:
            if ReaderField.SCANNING_INTERVALS not in available:
                msg = 'observation does not support reading scanning intervals'
                raise RuntimeError(msg)
            fields.append(ReaderField.SCANNING_INTERVALS)
        data = self.get_data(fields)
        n_intervals = data.get_scanning_intervals().shape[0] if intervals else 0  # ty: ignore[missing-attribute]
        shape = ObservationBufferShape(data.n_detectors, data.n_samples, n_intervals)
        return ObservationProbe(shape, data.sample_rate if sample_rate else None)


class FileBackedLazyObservation[T](AbstractLazyObservation[T]):
    """Lazy observation whose backing store is a single binary file."""

    def __init__(self, filename: str | Path):
        self.file = Path(filename).resolve()
        if not self.file.exists():
            raise FileNotFoundError(f'Observation file {self.file} does not exist')

    @property
    def name(self) -> str:
        return self.file.stem

    def get_data(self, requested_fields: Collection[str] | None = None) -> AbstractObservation[T]:
        return self.interface_class.from_file(self.file, requested_fields)


def real_extent(
    padding: dict[str, Any], shape: tuple[int, ...]
) -> tuple[Int[Array, ''], Int[Array, '']]:
    """The detectors and samples of an observation's sample data before its padding.

    A read pads the sample data at the end of its detector and sample axes, to the buffer of the
    observation's bucket and to whole detector tiles.

    Args:
        padding: The padding widths read for the observation, one per axis of each field.
        shape: The shape of its sample data, `(..., dets, samples)`.
    """
    # the widths follow the structure of the sample data: an array, or the single leaf of a Stokes
    # container on a demodulated TOD
    widths = jax.tree.leaves(padding[ReaderField.SAMPLE_DATA])[0]
    return shape[-2] - widths[-2], shape[-1] - widths[-1]


def _sample_rate(timestamps: Float[Array, ...]) -> Float[Array, '']:
    """The sample rate of an observation, from its timestamps."""
    # the reader extrapolates the timestamps over the padding, keeping the sample rate constant
    return (timestamps.size - 1) / jnp.ptp(timestamps)
