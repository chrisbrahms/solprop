# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""Prototype checks of the solid's carriers and of its two currents' energy balance."""

import numpy as np
import pytest

pytest.importorskip("optmat.solid.ionisation")

from optmat.solid.ionisation import SimpleAvalanche, solid_ionisation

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
    laws = solid_ionisation("Al2O3", 800e-9, avalanche=SimpleAvalanche())
    a = np.full(T.shape, 1e10)
    rate = np.full(T.shape, 1e36)
    growth = float(laws.simple_impact_rate(1e10)) - 1e36 / laws.density
    expected = 1e36 / growth * np.expm1(growth * (T - T[0]))
    np.testing.assert_allclose(carrier_density(laws, a, rate, DT), expected, rtol=1e-5)
