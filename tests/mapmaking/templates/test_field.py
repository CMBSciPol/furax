import jax.numpy as jnp
import jax.random as jr
import pytest
from numpy.testing import assert_allclose

from furax.mapmaking.config import FieldConfig
from furax.mapmaking.templates.field import field_functions, polarization_field_couplings
from furax.math.zernike import zernike
from furax.obs import HWPOperator, LinearPolarizerOperator, QURotationOperator
from furax.obs.stokes import StokesIQU
from tests.mapmaking.templates.helpers import TOL, detector_angles

N_DETS = 3


@pytest.mark.parametrize(
    ('field', 'exponents'),
    [
        (
            FieldConfig(kind='quadrupole', order=2, uniform=True),
            [(0, 0), (1, 0), (2, 0), (2, 1), (3, 0), (3, 1)],
        ),
        (
            FieldConfig(kind='quadrupole', order=2, uniform=False, shifted_axis=False),
            [(2, 0), (3, 1)],
        ),
        (FieldConfig('polynomial', 2, uniform=False), [(0, 1), (1, 0), (0, 2), (1, 1), (2, 0)]),
    ],
    ids=['quadrupole-shifted-axis', 'quadrupole-centred', 'polynomial'],
)
def test_field_functions_are_the_monomials_by_degree_and_turns(field, exponents):
    # the monomials ζ^p ζ̄^q of ζ = (-η - iξ) / R, by degree p + q, then by turns p - q: two turns
    # about the axis for a centred quadrupole
    xi, eta, _ = detector_angles(N_DETS)
    zeta = (-eta - 1j * xi) / 0.31
    expected = jnp.stack([zeta**p * jnp.conj(zeta) ** q for p, q in exponents], axis=-1)
    assert_allclose(field_functions(field, xi, eta), expected, atol=TOL)


@pytest.mark.parametrize('uniform', [True, False])
def test_zernike_field_functions_are_the_zernike_polynomials(uniform):
    xi, eta, _ = detector_angles(N_DETS)
    modes = [(n, m) for n in range(3) for m in range(-n, n + 1, 2)][0 if uniform else 1 :]
    expected = jnp.stack([zernike(n, m, xi / 0.31, eta / 0.31) for n, m in modes], axis=-1)
    field = FieldConfig(kind='zernike', order=2, uniform=uniform)
    assert_allclose(field_functions(field, xi, eta), expected, atol=TOL)


def test_quadrupole_field_is_the_demodulated_response_to_a_radial_leakage():
    # The leakage is a polarization field of the focal plane, passed through the HWP and the
    # analyzer of each detector, then demodulated at 4× the HWP angle. A detector whose analyzer is
    # along the direction of its own position angle φ = arg ζ sees a polarization along the radius
    # in full; the field Q + iU = ζ² is such a radial polarization.
    xi, eta, gamma = detector_angles(N_DETS)
    zeta = (-eta - 1j * xi) / 0.31
    n_det, n_samp = gamma.size, 64
    shape = (n_det, n_samp)
    field = jnp.broadcast_to(zeta[:, None] ** 2, shape)
    sky = StokesIQU(jnp.ones(shape), field.real, field.imag)

    radial = QURotationOperator.create(shape, jnp.float64, 'IQU', angles=jnp.angle(zeta)[:, None])
    polarizer = LinearPolarizerOperator.create(shape=shape, dtype=jnp.float64, stokes='IQU')
    along_radius = (polarizer @ radial)(sky)
    assert_allclose(along_radius, 0.5 * (1 + jnp.abs(field)), atol=TOL)

    # whole turns of the HWP, so that the lock-in sums are exact
    psi = jnp.broadcast_to(jnp.pi * jnp.arange(n_samp) / n_samp, shape)
    rot = QURotationOperator.create(shape, jnp.float64, 'IQU', angles=gamma[:, None])
    hwp = HWPOperator.create(shape, jnp.float64, 'IQU', angles=psi)
    tod = (polarizer @ rot @ hwp)(sky)
    demodulated = jnp.stack(
        [
            4 * jnp.mean(tod * jnp.cos(4 * psi), axis=-1),
            4 * jnp.mean(tod * jnp.sin(4 * psi), axis=-1),
        ]
    )  # (stream, det): Q and U

    functions = field_functions(
        FieldConfig(kind='quadrupole', order=1, uniform=False, shifted_axis=False), xi, eta
    )  # ζ² alone
    # (stream, det, mode): the amplitude of the mode ζ² is (Re, Im) = (1, 0)
    coupling = polarization_field_couplings(functions * jnp.exp(2j * gamma)[:, None], 'qu')
    assert_allclose(demodulated, coupling[..., 0], atol=TOL)


def test_polarization_field_couplings_are_the_real_and_imaginary_parts_of_the_sum():
    re, im = jr.normal(jr.key(7), (2, N_DETS, 3))
    weights = re + 1j * im
    c = jr.normal(jr.key(8), (3, 2))  # (Re, Im) of each amplitude
    coupling = polarization_field_couplings(weights, 'qu')
    assert coupling.shape == (2, N_DETS, 6)
    leakage = weights @ (c[:, 0] + 1j * c[:, 1])
    assert_allclose(coupling @ c.ravel(), jnp.stack([leakage.real, leakage.imag]), atol=1e-12)


def test_polarization_field_couplings_reject_other_streams_than_q_and_u():
    with pytest.raises(ValueError, match='Q and U streams only'):
        polarization_field_couplings(jnp.ones((N_DETS, 1)), 'qi')
