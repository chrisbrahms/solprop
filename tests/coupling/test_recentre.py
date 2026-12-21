# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The held shift and re-centring after a plate (SEP 62 Q3, the laboratory frame).

A plate's ``displacement="window"`` and ``"origin"`` store the same beam two ways:
the shift in the field, or held beside the path in ``PlaneGeometry.held``; the path
origin is the same. ``displacement="recentre"`` and :class:`Recentre` are physical
moves (an ideal realignment) back onto the path axis. Positions are in m on the
plane's own axes; centroids are read from the stored (kernel) spectrum by its inverse
DFT, so no transverse sign convention enters them.
"""

import math
from typing import Literal

import numpy as np
import pytest

from solprop.constants import C
from solprop.coupling import (
    FieldPlane,
    LinearPlate,
    Mirror,
    PlaneGeometry,
    Recentre,
    transport,
)
from solprop.exceptions import CouplingError
from solprop.fourier import spectrum_to_internal
from solprop.grid import EnvelopeGrid, FreeGrid, LineGrid, RadialGrid
from solprop.physdata import SellmeierGlass
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium

LAMBDA = 800e-9
OMEGA = 2 * math.pi * C / LAMBDA
AIR = SpatialMedium(material=1.0 + 0j)
BK7 = SellmeierGlass(
    name="BK7 (illustrative)",
    source="illustrative",
    wavelength_range=(2e-7, 5e-6),
    citation="Schott's Sellmeier form; illustrative test values",
    poles=(
        (1.03961212, math.sqrt(0.00600069867)),
        (0.231792344, math.sqrt(0.0200179144)),
        (1.01046945, math.sqrt(103.560653)),
    ),
)
GLASS = SpatialMedium(material=BK7)
D = 1e-3
ALPHA = 0.5
ROUNDING = 1e-12
"""Relative agreement of exact DFT translations and their sums, a test value."""


def _plane(space, geometry=None) -> FieldPlane:
    grid = EnvelopeGrid.from_limits(0.1, LAMBDA, (700e-9, 920e-9), 400e-15)
    beam = SpatialPulse(
        GaussianPulse(wavelength=LAMBDA, fwhm=30e-15, energy=1e-6), 100e-6
    )
    return FieldPlane.from_pulse(
        beam,
        grid,
        PlaneGeometry(0.0) if geometry is None else geometry,
        space=space,
        medium=AIR,
    )


def _plate(mode: Literal["window", "origin", "recentre"]) -> LinearPlate:
    return LinearPlate(
        GLASS, D, AIR, "reflectionless", tilt=("y", ALPHA), displacement=mode
    )


def _centroid(plane: FieldPlane, space: FreeGrid) -> tuple[float, float]:
    """Energy centroid over both components and every bin (index 1: plain |E|^2)."""
    internal = spectrum_to_internal(plane.samples, kind=plane.grid.kind)
    shape = (space.n_y, space.n_x, *internal.shape[1:])
    field = np.fft.ifft2(internal.reshape(shape), axes=(0, 1))
    intensity = np.sum(np.abs(field) ** 2, axis=(2, 3))
    total = intensity.sum()
    return (
        float(np.sum(intensity.sum(0) * space.x) / total),
        float(np.sum(intensity.sum(1) * space.y) / total),
    )


def _relative(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(a))


def _closed_form() -> float:
    n = float(np.real(BK7.index(np.array([OMEGA])))[0])
    beta = math.asin(math.sin(ALPHA) / n)
    return D * math.sin(ALPHA - beta) / math.cos(beta)


SPACE = FreeGrid(800e-6, 64, 600e-6, 32)


def test_the_storage_mode_moves_no_beam():
    # Window and origin store one beam: lab position = held + window centroid, and
    # the path origin is the same in both.
    plane = _plane(SPACE)
    window, _ = transport(plane, [_plate("window")])
    held, report = transport(plane, [_plate("origin")])
    shift = report.elements[0].diagnostics["held_shift_x"]
    assert shift == pytest.approx(_closed_form(), rel=1e-8)
    assert window.geometry.held == (0.0, 0.0)
    assert held.geometry.held == (shift, 0.0)
    assert held.geometry.origin == window.geometry.origin
    lab_window = _centroid(window, SPACE)[0]
    lab_held = held.geometry.held[0] + _centroid(held, SPACE)[0]
    assert lab_held == pytest.approx(lab_window, abs=ROUNDING * D)


def test_recentre_is_mode_independent_and_lands_on_the_axis():
    # Recentre after either storage gives one field, centred, held zero, and the
    # same reported move -(held + centroid); the plate's own "recentre" removes the
    # reference displacement at the carrier only, so it leaves the lateral colour's
    # share of the centroid: its centroid is the window centroid less Delta(omega0).
    plane = _plane(SPACE)
    outputs = {}
    moves = {}
    for mode in ("window", "origin"):
        out, report = transport(plane, [_plate(mode), Recentre()])
        assert out.geometry.held == (0.0, 0.0)
        x, y = _centroid(out, SPACE)
        assert abs(x) < ROUNDING * D
        assert abs(y) < ROUNDING * D
        outputs[mode] = out.samples
        moves[mode] = report.elements[1].diagnostics["recentred_x"]
    assert _relative(outputs["window"], outputs["origin"]) < ROUNDING
    assert moves["origin"] == pytest.approx(moves["window"], abs=ROUNDING * D)
    window, plate_report = transport(plane, [_plate("window")])
    assert moves["window"] == pytest.approx(
        -_centroid(window, SPACE)[0], abs=ROUNDING * D
    )
    recentred, report = transport(plane, [_plate("recentre")])
    removed = report.elements[0].diagnostics["recentred_x"]
    assert removed == plate_report.elements[0].diagnostics["displacement_slow_x"]
    assert report.elements[0].diagnostics["held_shift_x"] == 0.0
    assert recentred.geometry.held == (0.0, 0.0)
    colour = _centroid(window, SPACE)[0] - removed
    assert _centroid(recentred, SPACE)[0] == pytest.approx(colour, abs=ROUNDING * D)
    # The lateral colour is small against the shift but not zero (30 fs at 800 nm).
    assert 0.0 < abs(colour) < 1e-2 * removed
    # Recentre after the plate's recentre lands on the other two.
    again, _ = transport(plane, [_plate("recentre"), Recentre()])
    assert _relative(outputs["window"], again.samples) < ROUNDING


def test_a_mirror_images_the_held_shift_as_the_window():
    # The held shift is a window position: a mirror whose p lies along x images it
    # as it images the pattern, so lab position stays mode-independent after a fold
    # (no origin bookkeeping after a mirror is needed).
    plane = _plane(SPACE)
    fold = Mirror(1.0, -1.0, (0, 0, 1), (1, 0, 0), (0, 1, 0))
    window, _ = transport(plane, [_plate("window"), fold])
    held, _ = transport(plane, [_plate("origin"), fold])
    shift = _closed_form()
    assert held.geometry.held[0] == pytest.approx(-shift, rel=1e-8)
    lab_window = _centroid(window, SPACE)[0]
    lab_held = held.geometry.held[0] + _centroid(held, SPACE)[0]
    assert lab_held == pytest.approx(lab_window, abs=ROUNDING * D)
    assert held.geometry.origin == window.geometry.origin
    final_window, _ = transport(window, [Recentre()])
    final_held, _ = transport(held, [Recentre()])
    assert _relative(final_window.samples, final_held.samples) < ROUNDING


def test_recentre_on_a_line_moves_x_only():
    line = LineGrid(800e-6, 64)
    plane = _plane(line)
    out, report = transport(plane, [_plate("origin"), Recentre()])
    diagnostics = report.elements[1].diagnostics
    assert diagnostics["recentred_y"] == 0.0
    assert diagnostics["held_cleared_x"] == pytest.approx(_closed_form(), rel=1e-8)
    assert out.geometry.held == (0.0, 0.0)
    assert abs(_centroid(out, line)[0]) < ROUNDING * D


def test_recentre_on_a_radial_plane():
    radial = RadialGrid(800e-6, 32)
    plane = _plane(radial)
    out, report = transport(plane, [Recentre()])
    np.testing.assert_array_equal(out.samples, plane.samples)
    assert report.elements[0].diagnostics["recentred_x"] == 0.0
    off = _plane(radial, PlaneGeometry(0.0, held=(1e-5, 0.0)))
    with pytest.raises(CouplingError, match="radial plane holds a shift"):
        transport(off, [Recentre()])
