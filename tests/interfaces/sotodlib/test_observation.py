from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose
from sotodlib.core import AxisManager

from furax.interfaces.sotodlib import SOTODLibObservation
from furax.mapmaking.config import SotodlibConfig

FOLDER = Path(__file__).parents[2] / 'data/sotodlib'
FILE = FOLDER / 'test_obs.h5'


def test_from_file() -> None:
    ndet = 2
    nsample = 1000

    obs = SOTODLibObservation.from_file(FILE)
    assert obs.n_detectors == ndet
    assert obs.n_samples == nsample


def test_from_file_missing() -> None:
    with pytest.raises(FileNotFoundError):
        SOTODLibObservation.from_file('non_existing_file.h5')


def test_get_hwp_frequency() -> None:
    obs = SOTODLibObservation.from_file(FILE)
    freq = obs.get_hwp_frequency()
    assert_allclose(float(freq), 2.0, rtol=1e-5)


@pytest.mark.parametrize(
    ('demodulated', 'cutoffs', 'expected'),
    [
        (True, {'signal': 63.0, 'dsT': 3.9, 'demodQ': 3.8, 'demodU': 3.9}, 3.8),
        (False, {'signal': 63.0, 'dsT': 3.9, 'demodQ': 3.8, 'demodU': 3.9}, 63.0),
        (False, {'signal': np.nan, 'dsT': 3.9}, None),  # not computed by the preprocessing
        (True, {'signal': 63.0}, None),  # no demodulation step
        (True, None, None),  # preprocessed before sotodlib recorded cutoffs
    ],
)
def test_get_frequency_cutoff(demodulated, cutoffs, expected) -> None:
    preprocess = AxisManager()
    if cutoffs is not None:
        record = AxisManager()
        for name, value in cutoffs.items():
            record.wrap(name, value)
        preprocess.wrap('frequency_cutoffs', record)
    data = AxisManager()
    data.wrap('preprocess', preprocess)
    obs = SOTODLibObservation(data, SotodlibConfig(demodulated=demodulated))
    assert obs.get_frequency_cutoff() == expected


def test_from_file_reads_the_frequency_cutoff(tmp_path) -> None:
    data = AxisManager.load(str(FILE))
    record = AxisManager()
    record.wrap('signal', 63.0)
    data.preprocess.wrap('frequency_cutoffs', record)
    data.save(str(tmp_path / 'obs.h5'))
    obs = SOTODLibObservation.from_file(tmp_path / 'obs.h5', ['frequency_cutoff'])
    assert obs.get_frequency_cutoff() == 63.0
