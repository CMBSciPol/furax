from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose
from sotodlib import core, hwp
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


def _hwpss_observation(h: np.ndarray, modes: list[int]) -> core.AxisManager:
    """A 4f HWP-synchronous signal Re(h) cos 4χ + Im(h) sin 4χ, with the fit of its modes."""
    fs, f_hwp, n = 200.0, 2.0, 4000
    t = np.arange(n) / fs
    chi = (2 * np.pi * f_hwp * t) % (2 * np.pi)
    signal = h.real[:, None] * np.cos(4 * chi) + h.imag[:, None] * np.sin(4 * chi)
    dets = core.LabelAxis('dets', [f'd{i}' for i in range(h.size)])
    aman = core.AxisManager(dets, core.OffsetAxis('samps', n))
    aman.wrap('timestamps', t, [(0, 'samps')])
    aman.wrap('hwp_angle', chi, [(0, 'samps')])
    aman.wrap('signal', signal.astype(np.float32), [(0, 'dets'), (1, 'samps')])
    aman.wrap('flags', core.AxisManager(aman.dets, aman.samps))
    stats = hwp.get_hwpss(aman, modes=modes, bin_signal=False, merge_stats=False)
    aman.wrap('preprocess', core.AxisManager(aman.dets))
    aman.preprocess.wrap('pre_hwpss_stats', stats)
    return aman


def test_hwpss_4f_is_in_the_convention_of_the_demodulated_streams() -> None:
    # sotodlib fits the HWPSS and demodulates the TOD in its own conventions: the 4f coefficients
    # must be the demodulated Q and U of the same signal
    h = np.array([1.0 + 0.5j, -0.3 + 2.0j, 0.7 - 1.1j])
    aman = _hwpss_observation(h, modes=[2, 4])
    hwp.demod_tod(aman)
    middle = aman.samps.count // 2
    demodulated = np.stack([aman.demodQ[:, middle], aman.demodU[:, middle]], axis=-1)
    hwpss = SOTODLibObservation(aman).get_hwpss_4f()
    # the fit is filtered and apodized: a wrong convention would be off by order one, not 1%
    assert_allclose(hwpss, demodulated, rtol=1e-2)
    assert_allclose(hwpss, np.stack([h.real, h.imag], axis=-1), rtol=1e-2)


def test_hwpss_4f_needs_a_fit_of_the_4f_mode() -> None:
    aman = _hwpss_observation(np.array([1.0 + 0.5j]), modes=[2])
    with pytest.raises(ValueError, match='no 4f mode'):
        SOTODLibObservation(aman).get_hwpss_4f()
