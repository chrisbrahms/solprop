# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""Prototype checks of the solid's carriers and of its two currents' energy balance."""

import dataclasses

import numpy as np
import pytest
from scipy.constants import c, e, epsilon_0, m_e
from scipy.integrate import solve_ivp

pytest.importorskip("optmat.solid.ionisation")

from optmat.solid.ionisation import (
    DynamicalAvalanche,
    KeldyshRate,
    NoAvalanche,
    SimpleAvalanche,
    solid_ionisation,
)

from solprop.nonlinear.solid_plasma import carrier_density, solid_currents
from solprop.translate.solid_plasma import damping_factor

T = np.linspace(-200e-15, 200e-15, 4001)
DT = T[1] - T[0]
AMPLITUDE = 1e10 * np.exp(-2 * np.log(2) * (T / 50e-15) ** 2)


@pytest.mark.parametrize("field", [[[1.0]], [[1.0], [1j]]], ids=["linear", "circular"])
def test_loss_current_pays_the_gap(field):
    """The cycle-averaged work Re(a* J)/2 is the gap per event, at any polarisation."""
    laws = solid_ionisation("SiO2", 800e-9)
    a = np.array(field) * AMPLITUDE
    rate = laws.photoionisation.rate(np.linalg.norm(a, axis=0))
    density, _, loss = solid_currents(laws, a, rate, DT)
    work = np.sum(np.real(np.conj(a) * loss), axis=0) / 2
    np.testing.assert_allclose(
        work, laws.gap * rate * (1 - density / laws.density), rtol=1e-12
    )


def test_drude_absorption_is_the_heating_power():
    """The damped spectral factor absorbs what the avalanche laws say heats a carrier."""
    laws = solid_ionisation("SiO2", 800e-9)
    omega = np.array([laws.omega])
    drude = -1 / omega**2 * damping_factor(omega, np.array([True]), laws.collision_time)
    a, n = 1e10, 1e26
    polarisation = drude * (1.602176634e-19**2 / laws.drude_mass) * n * a
    absorbed = np.real(np.conj(a) * 1j * omega * polarisation) / 2
    assert absorbed[0] == pytest.approx(n * laws.heating_power(a), rel=1e-12)
    assert polarisation[0].real < 0  # carriers lower the index


def test_simple_avalanche_closed_form():
    """A constant field and rate grow as (W/G)(exp(G t) - 1)."""
    laws = solid_ionisation("Al2O3", 800e-9, avalanche=SimpleAvalanche(saturates=False))
    a = np.full(T.shape, 1e10)
    rate = np.full(T.shape, 1e36)
    growth = float(laws.simple_impact_rate(1e10)) - 1e36 / laws.density
    expected = 1e36 / growth * np.expm1(growth * (T - T[0]))
    np.testing.assert_allclose(carrier_density(laws, a, rate, DT), expected, rtol=1e-5)


@pytest.mark.parametrize(
    ("peak", "bound"), [(2.4e16, 0.002), (2.8e16, 0.01), (5e16, 0.01), (2e17, 0.02)]
)
def test_saturating_avalanche_against_direct_integration(peak, bound):
    """Galinis 2015's Eq. 5 for a 1.3 ps pulse, from 1 % to nearly full ionisation."""
    laws = dataclasses.replace(
        solid_ionisation("YAG", 1055e-9, avalanche=SimpleAvalanche(corrected=False)),
        photoionisation=KeldyshRate(1055e-9, 6.5 * e, m_e, 2.0),
        gap=6.5 * e,
        density=2.1e28,
        collision_time=0.1e-15,
        trapping_time=1e-12,
    )
    t = np.linspace(-2.5e-12, 2.5e-12, 8001)
    top = np.sqrt(2 * peak / (1.8148 * epsilon_0 * c))
    a = top * np.exp(-2 * np.log(2) * (t / 1.3e-12) ** 2)
    rate, impact = laws.photoionisation.rate(a), laws.simple_impact_rate(a)

    def slope(time, share):
        w, g = np.interp(time, t, rate), np.interp(time, t, impact)
        return (w / 2.1e28 + g * share) * (1 - share) - share / 1e-12

    reference = solve_ivp(
        slope, (t[0], t[-1]), [0.0], "LSODA", t, rtol=1e-9, atol=1e-16, max_step=2e-15
    ).y[0]
    share = carrier_density(laws, a, rate, t[1] - t[0]) / 2.1e28
    assert reference.max() > 0.005
    np.testing.assert_allclose(share.max(), reference.max(), rtol=bound)
    np.testing.assert_allclose(share, reference, atol=bound * reference.max())


def test_window_of_many_trapping_times():
    """The closed form overflows in a 120 ps window with 150 fs traps."""
    laws = solid_ionisation("SiO2", 800e-9, avalanche=NoAvalanche())
    peaks = []
    for window in (60e-12, 120e-12):
        t = np.arange(-window / 2, window / 2, 4e-15)
        a = 4e9 * np.exp(-2 * np.log(2) * (t / 5e-12) ** 2)
        density = carrier_density(laws, a, 1e34 * (a / 4e9) ** 12, 4e-15)
        assert np.all(np.isfinite(density))
        peaks.append(density.max())
    assert peaks[0] == pytest.approx(peaks[1], rel=1e-9)


@pytest.mark.parametrize("step", [0.1e-15, 0.025e-15])
def test_dynamical_avalanche_saturates(step):
    """Unlimited, the density reached 17 times the units in this pulse."""
    laws = solid_ionisation("SiO2", 800e-9, avalanche=DynamicalAvalanche())
    t = np.arange(-150e-15, 150e-15, step)
    top = np.sqrt(2 * 3e17 / (1.453 * epsilon_0 * c))
    a = top * np.exp(-2 * np.log(2) * (t / 100e-15) ** 2)
    knots = np.geomspace(1e8, 2 * top, 4000)
    rate = np.interp(a, knots, laws.photoionisation.rate(knots))
    share = carrier_density(laws, a[None], rate[None], step) / laws.density
    assert share.max() == pytest.approx(0.9985, abs=2e-3)


def test_loss_never_feeds_the_field():
    """Past full ionisation, which only an unsaturated avalanche can reach."""
    laws = solid_ionisation("SiO2", 800e-9, avalanche=SimpleAvalanche(saturates=False))
    a = np.full((1, 4001), 3e10)
    density, _, loss = solid_currents(laws, a, np.full(4001, 1e40), DT)
    assert density.max() > laws.density
    assert np.all(np.real(np.conj(a) * loss) >= 0)
