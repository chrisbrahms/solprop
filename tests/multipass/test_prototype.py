# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""Known answers for the SEP 50 prototype. Written by Claude, 2026-12-29."""

import math

import numpy as np
import pytest

from solprop.constants import C
from solprop.driver.multipass import MultipassSimulation, read_exit
from solprop.grid import FieldGrid, RadialGrid
from solprop.multipass import CellMirror, MultipassCell, Plate
from solprop.nonlinear.responses import KerrResponse
from solprop.optics import TaylorPhase
from solprop.physdata.nonlinear_data import chi3_from_n2
from solprop.spatial import SpatialMedium
from solprop.stepper import PIController

WAVELENGTH, FWHM = 1030e-9, 60e-15
OMEGA0 = 2 * math.pi * C / WAVELENGTH
AIR, GLASS = SpatialMedium(1.0), SpatialMedium(1.45)


def spectrum(omega):
    return np.exp(-(((omega - OMEGA0) * FWHM) ** 2) / (8 * math.log(2)))


def cell(plates=(), passes=4, reflectance=1.0):
    mirror = CellMirror(0.1, reflectance=reflectance, model_error=1e-2)
    return MultipassCell((mirror, mirror), 0.19, passes, AIR, plates)


def launch(c, energy=1e-6):
    grid = FieldGrid.from_limits(1.0, WAVELENGTH, (800e-9, 1400e-9), 400e-15)
    return c.matched_plane(grid, RadialGrid(1.6e-3, 192), spectrum, energy, WAVELENGTH)


def radius(plane):
    fluence = np.sum(np.abs(plane.node_spectra()[:, 0]) ** 2, axis=-1)
    space = plane.basis.space
    weight = fluence * space.radial_weights
    return math.sqrt(2 * np.sum(weight * space.r**2) / np.sum(weight))


def test_empty_cell_mode_matches_closed_form():
    size, curvature = cell().eigenmode(WAVELENGTH)
    rayleigh = math.sqrt(0.19 * 0.01) / 2
    assert size == pytest.approx(
        rayleigh / math.pi * (1 + (0.095 / rayleigh) ** 2), rel=1e-12
    )
    assert curvature == pytest.approx(-1 / 0.1, rel=1e-12)


def test_passes_reverse_the_plates():
    first, second = Plate(GLASS, 1e-3, 0.03), Plate(GLASS, 2e-3, 0.1)
    c = cell((first, second))
    assert [s.plate for s in c.segments(0)] == [None, first, None, second, None]
    assert [s.plate for s in c.segments(1)] == [None, second, None, first, None]
    assert [s.length for s in c.segments(1)] == pytest.approx(
        [0.088, 2e-3, 0.069, 1e-3, 0.03]
    )


def test_plates_with_different_responses_do_not_share_a_stage():
    kerr = KerrResponse(chi3_from_n2(2.5e-20, 1.45), thg=False)
    plates = (Plate(GLASS, 1e-3, 0.03), Plate(GLASS, 1e-3, 0.1, (kerr,)))
    sim = MultipassSimulation(cell(plates), launch=launch(cell(plates)))
    assert sim._stage(plates[0], 1e-3) is not sim._stage(plates[1], 1e-3)


def test_each_reflection_takes_its_own_coating(tmp_path):
    """Passes 0, 1, 2 end on the second, first and second mirror; GDD and glass add up."""
    gdd = (-500e-30, 200e-30)
    mirrors = tuple(
        CellMirror(0.1, TaylorPhase((0.0, 0.0, g), WAVELENGTH), model_error=1e-2)
        for g in gdd
    )
    c = MultipassCell(mirrors, 0.19, 3, AIR, (Plate(GLASS, 2e-3, 0.03),))
    start = launch(c)
    sim = MultipassSimulation(c, launch=start)
    sim.run(tmp_path / "cell")
    weight = start.basis.space.radial_weights[:, None]
    x = start.omega - OMEGA0
    use = np.abs(x) < 0.05e15
    for index, expected in ((0, 200e-30), (1, -300e-30), (2, None)):
        end = read_exit(tmp_path / "cell", index, c)
        if expected is None:
            continue
        back = sim.reflect(end, index)
        product = np.sum(
            weight * start.node_spectra()[:, 0].conj() * back.node_spectra()[:, 0],
            axis=0,
        )
        fit = np.polyfit(x[use] * 1e-15, np.unwrap(np.angle(product[use])), 2)
        assert 2 * fit[0] * 1e-30 == pytest.approx(expected, rel=0.02)


@pytest.mark.parametrize("plated", [False, True])
def test_linear_cell_repeats_its_mode(plated, tmp_path):
    plates = (Plate(GLASS, 2e-3, 0.03), Plate(GLASS, 2e-3, 0.12)) if plated else ()
    c = cell(plates, passes=4)
    start = launch(c)
    sim = MultipassSimulation(c, launch=start)
    ledger = sim.run(tmp_path / "cell")
    assert ledger[-1]["exit"] == pytest.approx(1e-6, rel=1e-6)
    # Two passes are the period: the exit of pass 1, reflected, is the launch.
    back = sim.reflect(read_exit(tmp_path / "cell", 1, c), 1)
    assert radius(back) == pytest.approx(radius(start), rel=2e-3)
    a, b = start.node_spectra()[:, 0], back.node_spectra()[:, 0]
    w = start.basis.space.radial_weights[:, None]
    overlap = abs(np.sum(np.abs(np.sum(w * a.conj() * b, axis=0)))) / np.sum(
        w * np.abs(a) ** 2
    )
    assert overlap == pytest.approx(1.0, abs=2e-3)


def test_declared_losses(tmp_path):
    c = cell((Plate(GLASS, 2e-3, 0.03, face_transmission=0.99),), 3, 0.98)
    ledger = MultipassSimulation(c, launch=launch(c)).run(tmp_path / "cell")
    assert ledger[-1]["exit"] == pytest.approx(1e-6 * 0.99**6 * 0.98**2, rel=1e-5)


def test_plate_phase_is_the_b_integral(tmp_path):
    n2, thickness = 2.5e-20, 1e-3
    kerr = KerrResponse(chi3_from_n2(n2, 1.45), thg=False)
    ends = {}
    for name, responses in (("linear", ()), ("kerr", (kerr,))):
        c = cell((Plate(GLASS, thickness, 0.01, responses),), 1)
        sim = MultipassSimulation(
            c, launch=launch(c, 3e-6), controller=PIController(rtol=1e-7, atol=0.0)
        )
        sim.run(tmp_path / name)
        ends[name] = read_exit(tmp_path / name, 0, c)
    # Mean phase of the pulse over beam and time: <phi> = B / 2 (beam) / sqrt 2 (time).
    a, b = ends["linear"].samples[:, 0], ends["kerr"].samples[:, 0]
    w = ends["linear"].basis.space.spectral_weights[:, None]
    phase = np.angle(np.sum(w * a.conj() * b))
    size, _ = c.eigenmode(WAVELENGTH)
    rayleigh2 = 0.19 * 0.01 / 4
    w2 = size * WAVELENGTH * (1 + 0.085**2 / rayleigh2) / (1 + 0.095**2 / rayleigh2)
    peak = 2 * 3e-6 / (math.pi * w2) / (FWHM * math.sqrt(math.pi / (4 * math.log(2))))
    b_axis = 2 * math.pi / WAVELENGTH * n2 * peak * thickness
    print("B", b_axis, "phase", phase, "expected", b_axis / 2 / math.sqrt(2))
    assert phase == pytest.approx(b_axis / 2 / math.sqrt(2), rel=0.03)
