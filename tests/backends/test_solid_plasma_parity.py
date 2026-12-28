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
from solprop.exceptions import BackendError, SolpropError
from solprop.grid import EnvelopeGrid, RadialGrid
from solprop.nonlinear.solid_plasma import SolidPlasmaResponse
from solprop.physdata.glasses import glass
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stats import StatsSpec


def _run(backend, avalanche, energy, jones=None, **changes):
    laws = dataclasses.replace(
        solid_ionisation("SiO2", 800e-9, avalanche=avalanche),
        **{"collision_time": 5e-15, **changes},
    )
    beam = {} if jones is None else {"jones": jones}
    return prop_free(
        EnvelopeGrid.from_limits(8e-6, 800e-9, (500e-9, 1.6e-6), 300e-15, thg=False),
        RadialGrid(40e-6, 80),
        SpatialMedium(glass("SiO2")),
        [SolidPlasmaResponse(laws)],
        SpatialPulse(
            GaussianPulse(wavelength=800e-9, fwhm=50e-15, energy=energy),
            1e-5,
            **beam,
        ),
        settings=SimulationSettings(
            backend=backend,
            n_save=3,
            stats=StatsSpec(
                names=("energy", "electron_density", "peak_ionisation_rate")
            ),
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
        SimpleAvalanche(coefficient=0.7e-4, index=1.8),
    ],
    ids=["none", "corrected", "old", "unsaturated", "coefficient"],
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


def test_two_components_match_reference():
    """Oblique linear light on two components: the density follows their sum."""
    fields = [
        np.asarray(_run(name, SimpleAvalanche(), 2e-6, (0.6, 0.8))["field"])[-1]
        for name in ("numpy_ref", "native")
    ]
    np.testing.assert_allclose(
        fields[1], fields[0], atol=1e-9 * np.abs(fields[0]).max()
    )


def test_peak_rate_is_per_unit():
    """In s^-1 per ionisable unit, as a gas's rate is per atom."""
    values = [
        np.asarray(_run(name, NoAvalanche(), 1e-6)["stats/peak_ionisation_rate"])
        for name in ("numpy_ref", "native")
    ]
    np.testing.assert_allclose(values[1], values[0], rtol=1e-8)
    assert 0 < values[0].max() < 1e14


@pytest.mark.parametrize("backend", ["numpy_ref", "native"])
@pytest.mark.parametrize("jones", [(1.0, 1j), (1.0, 0.3j)], ids=["circular", "ellipse"])
def test_a_linear_rate_refuses_other_light(backend, jones):
    """A rate made for linear light is not used for any other."""
    with pytest.raises(SolpropError, match="for linear light"):
        _run(backend, NoAvalanche(), 1e-6, jones)


@pytest.mark.parametrize("backend", ["numpy_ref", "native"])
def test_passing_full_ionisation_stops(backend):
    """An avalanche told not to saturate stops the run instead of being clipped."""
    with pytest.raises(SolpropError, match=r"fractions in \[0, 1\]"):
        _run(
            backend,
            SimpleAvalanche(corrected=False, saturates=False),
            8e-6,
            collision_time=1e-15,
        )
