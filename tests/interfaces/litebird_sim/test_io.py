from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from furax.interfaces.litebird_sim import LazyLBSObservation
from furax.mapmaking import (
    AbstractSatelliteObservation,
    HashedObservationMetadata,
    ObservationReader,
)
from furax.tree import as_structure

FOLDER = Path(__file__).parents[2] / 'data/litebird_sim'
FILES = ['test_obs.h5', 'test_obs.h5']
OBS_NDET = [2, 2]
OBS_NSAMPLE = [7200, 7200]


@pytest.fixture
def observations():
    return [LazyLBSObservation(FOLDER / f) for f in FILES]


def test_reader_all_fields(observations) -> None:
    """Test consistency for all available fields."""
    reader = ObservationReader.from_observations(
        observations, requested_fields=AbstractSatelliteObservation.AVAILABLE_READER_FIELDS
    )
    ndet_max, nsample_max = max(OBS_NDET), max(OBS_NSAMPLE)

    # check output structure is as expected
    assert reader.out_structure == {
        'metadata': HashedObservationMetadata(
            uid=jax.ShapeDtypeStruct((), dtype=jnp.uint32),
            telescope_uid=jax.ShapeDtypeStruct((), dtype=jnp.uint32),
            detector_uids=jax.ShapeDtypeStruct((ndet_max,), dtype=jnp.uint32),
        ),
        'sample_data': jax.ShapeDtypeStruct((ndet_max, nsample_max), dtype=jnp.float64),
        'valid_sample_masks': jax.ShapeDtypeStruct((ndet_max, nsample_max), dtype=jnp.bool),
        'timestamps': jax.ShapeDtypeStruct((nsample_max,), dtype=jnp.float64),
        'hwp_angles': jax.ShapeDtypeStruct((nsample_max,), dtype=jnp.float64),
        'q_bore_det': jax.ShapeDtypeStruct((ndet_max, 4), dtype=jnp.float64),
        'q_sky_bore': jax.ShapeDtypeStruct((nsample_max, 4), dtype=jnp.float64),
        'noise_model_fits': jax.ShapeDtypeStruct((ndet_max, 4), dtype=jnp.float64),
        'frequency_cutoff': jax.ShapeDtypeStruct((), dtype=jnp.float64),
    }

    for i in range(len(FILES)):
        datum, padding, _ = reader.read(i)

        # check structure
        assert as_structure(datum) == reader.out_structure

        # check padding consistency
        ndet, nsample = OBS_NDET[i], OBS_NSAMPLE[i]
        assert tuple(padding['metadata'].uid) == ()
        assert tuple(padding['metadata'].telescope_uid) == ()
        assert tuple(padding['metadata'].detector_uids) == (ndet_max - ndet,)
        assert tuple(padding['sample_data']) == (ndet_max - ndet, nsample_max - nsample)
        assert tuple(padding['valid_sample_masks']) == (ndet_max - ndet, nsample_max - nsample)
        assert tuple(padding['timestamps']) == (nsample_max - nsample,)
        assert tuple(padding['hwp_angles']) == (nsample_max - nsample,)
        assert tuple(padding['q_bore_det']) == (ndet_max - ndet, 0)
        assert tuple(padding['q_sky_bore']) == (nsample_max - nsample, 0)
        assert tuple(padding['noise_model_fits']) == (ndet_max - ndet, 0)
        assert datum['frequency_cutoff'] == jnp.inf  # the interface knows of none


def test_reader_invalid_data_field_name(observations) -> None:
    """Test that passing an invalid data field name raises a ValueError."""
    # Test with single invalid field name
    with pytest.raises(
        ValueError, match="Requested data fields {'invalid_field'} are not supported"
    ):
        ObservationReader.from_observations(observations, requested_fields=['invalid_field'])

    # Test with mix of valid and invalid field names
    with pytest.raises(ValueError, match="Requested data fields {'bad_field'} are not supported"):
        ObservationReader.from_observations(
            observations, requested_fields=['sample_data', 'bad_field']
        )


@pytest.mark.parametrize(
    'requested_fields',
    [
        ['sample_data', 'valid_sample_masks', 'q_bore_det'],  # detector-related
        ['timestamps', 'q_sky_bore'],  # time/boresight-related
        ['sample_data', 'timestamps', 'q_sky_bore'],  # mixed
        ['sample_data'],  # detector data only
        ['valid_sample_masks'],  # detector flags only
        ['q_sky_bore'],  # boresight quats only
        ['q_bore_det'],  # detector quats only
        ['timestamps'],  # timestamps only
        ['hwp_angles'],  # HWP angles only
        ['noise_model_fits'],  # optional field only
    ],
)
def test_reader_subset_of_data_fields(observations, requested_fields: list[str]) -> None:
    """Test that passing a subset of data fields loads only those fields."""
    reader = ObservationReader.from_observations(observations, requested_fields=requested_fields)
    assert set(reader.out_structure.keys()) == set(requested_fields)
