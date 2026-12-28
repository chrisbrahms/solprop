# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""Prototype: the solid's carriers on the native backend against the reference."""

import dataclasses

import numpy as np
import pytest

pytest.importorskip("optmat.solid.ionisation")

from optmat.solid.ionisation import (
    DynamicalAvalanche,
    NoAvalanche,
    SimpleAvalanche,
    solid_ionisation,
)

from solprop.driver import SimulationSettings, prop_free
from solprop.exceptions import BackendError
from solprop.grid import EnvelopeGrid, RadialGrid
from solprop.nonlinear.solid_plasma import SolidPlasmaResponse
from solprop.physdata.glasses import glass
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stats import StatsSpec


def _run(backend, avalanche, energy):
    laws = dataclasses.replace(
        solid_ionisation("SiO2", 800e-9, avalanche=avalanche), collision_time=5e-15
    )
    return prop_free(
        EnvelopeGrid.from_limits(8e-6, 800e-9, (500e-9, 1.6e-6), 300e-15, thg=False),
        RadialGrid(40e-6, 80),
        SpatialMedium(glass("SiO2")),
        [SolidPlasmaResponse(laws)],
        SpatialPulse(
            GaussianPulse(wavelength=800e-9, fwhm=50e-15, energy=energy), 1e-5
        ),
        settings=SimulationSettings(
            backend=backend,
            n_save=3,
            stats=StatsSpec(names=("energy", "electron_density")),
            ionisation_field_range=(1e8, 5e10),
        ),
        noise=None,
    )


@pytest.mark.parametrize("energy", [1e-6, 4e-6], ids=["weak", "strong"])
@pytest.mark.parametrize(
    "avalanche",
    [
        NoAvalanche(),
        SimpleAvalanche(),
        SimpleAvalanche(corrected=False),
        SimpleAvalanche(saturates=False),
    ],
    ids=["none", "corrected", "old", "unsaturated"],
)
def test_native_matches_reference(avalanche, energy):
    """Fields and the density statistic agree to far below the step tolerance."""
    reference = _run("numpy_ref", avalanche, energy)
    native = _run("native", avalanche, energy)
    expected = np.asarray(reference["field"])[-1]
    np.testing.assert_allclose(
        np.asarray(native["field"])[-1], expected, atol=1e-9 * np.abs(expected).max()
    )
    density = np.asarray(reference["stats/electron_density"])
    assert density.max() > 1e22
    np.testing.assert_allclose(
        np.asarray(native["stats/electron_density"]), density, rtol=1e-8
    )


def test_native_refuses_the_dynamical_avalanche():
    """The unsupported law is refused by name."""
    with pytest.raises(BackendError, match="dynamical avalanche"):
        _run("native", DynamicalAvalanche(), 1e-6)
