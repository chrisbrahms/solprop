# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""A radial plane on a Cartesian grid (SEP 62, V30).

The reference is independent of the conversion: the same beam built on the Cartesian
grid by the package's beam builder, or a closed-form field sampled at the nodes.
Tolerances are set by the radial transform's truncation and the light the two grids cut,
stated at each test.
"""

import dataclasses

import numpy as np
import pytest
from scipy.special import erf, j0

from solprop.constants import C
from solprop.coupling import (
    FieldPlane,
    FreeSpace,
    PlaneGeometry,
    PlaneReference,
    ThinLens,
    to_cartesian,
    transport,
)
from solprop.exceptions import CouplingError
from solprop.grid import EnvelopeGrid, FieldGrid, FreeGrid, LineGrid, RadialGrid
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium

GLASS = SpatialMedium(1.45)
WAIST = 40e-6
RADIAL = RadialGrid(300e-6, 96)
SQUARE = FreeGrid(200e-6, 64, 200e-6, 64)
PULSE = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6)
LIMITS = (600e-9, 1.2e-6)


def _grid(kind="envelope"):
    maker = EnvelopeGrid if kind == "envelope" else FieldGrid
    return maker.from_limits(1.0, 800e-9, LIMITS, 2e-13)


def _plane(space, grid=None, *, waist=WAIST, jones=(1.0 + 0j,), medium=GLASS):
    return FieldPlane.from_pulse(
        SpatialPulse(PULSE, waist, jones=jones),
        _grid() if grid is None else grid,
        PlaneGeometry(0.0),
        space=space,
        medium=medium,
    )


def _departure(plane, reference):
    return np.linalg.norm(plane.samples - reference.samples) / np.linalg.norm(
        reference.samples
    )


@pytest.mark.parametrize("kind", ["envelope", "field"])
@pytest.mark.parametrize(
    "space",
    [
        SQUARE,
        FreeGrid(200e-6, 63, 200e-6, 63),  # odd: no node on the axis
        FreeGrid(180e-6, 48, 220e-6, 80),  # unequal windows and spacings
        FreeGrid(170e-6, 64, 170e-6, 64, 0.2),  # room for a collar
    ],
)
@pytest.mark.parametrize("jones", [(1.0 + 0j,), (0.6 + 0j, 0.8j)])
def test_a_gaussian_is_the_beam_built_on_the_cartesian_grid(kind, space, jones):
    # The beam at the smallest window edge, 4.25 waists, is exp(-18) = 1.4e-8, which
    # the Cartesian DFT wraps and the Hankel integral does not: 1e-7 allowed.
    grid = _grid(kind)
    moved, report = to_cartesian(_plane(RADIAL, grid, jones=jones), space)
    reference = _plane(space, grid, jones=jones)
    assert _departure(moved, reference) < 1e-7
    assert (moved.units, moved.kind) == (reference.units, reference.kind)
    assert moved.basis.identity == reference.basis.identity
    # The radial measure is the azimuthal mean of the Cartesian one: the quadratures of
    # one smooth beam agree far below its tails' share.
    assert report.energy_out == pytest.approx(report.energy_in, rel=1e-12)
    assert max(report.window_loss, report.band_loss) < 1e-12


def _structured(space, grid):
    """A ring and a curved, frequency-dependent core, sampled at a grid's nodes."""
    r = np.asarray(space.r)[:, None]
    omega = np.where(grid.active_mask, grid.omega, grid.omega0)[None, :]
    detuning = (omega - grid.omega0) / (0.1 * grid.omega0)
    width = WAIST * grid.omega0 / omega
    core = np.exp(-((r / width) ** 2) * (1 + 1.5j))
    ring = 0.4j * (r / WAIST) ** 4 * np.exp(-2.0 * (r / WAIST) ** 2 + 0.7j * detuning)
    field = 1e9 * (core + ring) * np.exp(-(detuning**2)) * grid.active_mask
    return FieldPlane.from_samples(
        field[:, None, :],
        grid,
        PlaneGeometry(0.0),
        exterior="zero",
        space=space,
        medium=GLASS,
    )


def test_a_structured_beam_is_its_samples_at_the_cartesian_nodes():
    # Off-axis structure, a curved front and a width that varies with frequency, as a
    # broadened beam has. Tails at the window as for the Gaussian.
    grid = _grid()
    moved, report = to_cartesian(_structured(RADIAL, grid), SQUARE)
    assert _departure(moved, _structured(SQUARE, grid)) < 1e-6
    assert report.energy_out == pytest.approx(report.energy_in, rel=1e-10)


def test_conversion_commutes_with_a_lens_and_free_space():
    # The same optics on either side of the conversion: the lens curves the front and
    # the gap moves the focus, so a wrong phase, sign or scale of any column shows. The
    # lens is sampled at other nodes, with an error set by the tails at the edge.
    optics = [ThinLens(20e-3, model_error=0.01), FreeSpace(5e-3, GLASS)]
    plane = _plane(RADIAL)
    first, _ = to_cartesian(transport(plane, optics)[0], SQUARE)
    second, _ = transport(to_cartesian(plane, SQUARE)[0], optics)
    assert _departure(first, second) < 1e-6
    assert first.reference == second.reference
    assert first.geometry == second.geometry


def test_conversion_keeps_the_plane_around_the_field():
    plane = dataclasses.replace(
        _plane(RADIAL),
        reference=PlaneReference(0.3, 2e-13),
        geometry=PlaneGeometry(0.02, origin=(1e-3, 0.0, 0.02)),
    )
    moved, _ = to_cartesian(plane, SQUARE)
    assert moved.reference == plane.reference
    assert moved.geometry == plane.geometry
    assert moved.medium == plane.medium
    assert moved.provenance.history[-1].startswith("to_cartesian")
    assert moved.energy() == pytest.approx(plane.energy(), rel=1e-12)


def test_light_outside_the_window_is_measured_and_refused():
    # The share of a Gaussian's flux outside a centred square of half-width a is
    # 1 - erf(sqrt(2) a / w)^2. The radial rule sums across the arcs' kink at r = a, an
    # error that falls with the node spacing: 3 % of the share at 96 nodes, 0.3 % at
    # 384.
    plane = _plane(RadialGrid(300e-6, 384))
    half = 1.2 * WAIST
    small = FreeGrid(half, 32, half, 32)
    expected = 1 - erf(np.sqrt(2) * 1.2) ** 2
    with pytest.raises(CouplingError, match="outside the Cartesian window"):
        to_cartesian(plane, small)
    _, report = to_cartesian(plane, small, tolerance=0.1)
    assert report.window_loss == pytest.approx(expected, rel=1e-2)


def test_waves_beyond_the_band_are_measured_and_left_out():
    # |E(kappa)|^2 = exp(-(kappa w)^2 / 2), so the share outside a square of
    # half-width K is 1 - erf(K w / sqrt(2))^2, the flux's cos(theta) within 1e-3 of
    # one here. The kink again: 1.2 % of the share at this radial spacing in kappa.
    plane = _plane(RadialGrid(1200e-6, 384))
    coarse = FreeGrid(200e-6, 10, 200e-6, 10)
    band = np.pi / 40e-6
    expected = 1 - erf(band * WAIST / np.sqrt(2)) ** 2
    with pytest.raises(CouplingError, match="beyond the Cartesian grid's band"):
        to_cartesian(plane, coarse, tolerance=1e-4)
    _, report = to_cartesian(plane, coarse, tolerance=0.1)
    assert report.band_loss == pytest.approx(expected, rel=4e-2)
    # Left out, not folded back: the energy falls by about the share.
    assert report.energy_out < report.energy_in


@pytest.mark.parametrize(
    ("jones", "balance"),
    [((1.0,), 1.0), ((0.0, 1.0), -1.0), ((1.0, 1.0j), 0.0), ((1.0, 0.5j), 0.6)],
)
def test_the_band_loss_of_a_steep_ring_depends_on_its_polarisation(jones, balance):
    # A ring at 30 degrees, cut at q/2 in x and not in y: two thirds of the circle is
    # lost, and the lost arcs lie round the x axis, where light along x is a p wave and
    # carries 1/cos(theta) of |E|^2 against cos(theta) for an s wave. Integrated over
    # the arcs, the lost share of the flux is
    #   2/3 + balance (sqrt(3) / (2 pi)) sin^2(theta) / (1 + cos^2(theta)):
    # 0.706 along x, 0.627 along y. The ring's width, 5 % of q, sets the tolerance.
    grid = _grid()
    source = RadialGrid(30e-6, 96)
    space = FreeGrid(24e-6, 30, 24e-6, 96)
    q = 2 * np.pi / (space.x[1] - space.x[0])
    omega0 = 2 * q * C  # sin(theta) = 1/2 in vacuum
    omega = np.where(grid.active_mask, grid.omega, 0.0)
    r = np.asarray(source.r)
    profile = j0(q * r) * np.exp(-((r / 10e-6) ** 2))
    line = np.exp(-(((omega - omega0) / (0.01 * omega0)) ** 2)) * grid.active_mask
    plane = FieldPlane.from_samples(
        1e9 * profile[:, None, None] * np.array(jones, complex)[None, :, None] * line,
        grid,
        PlaneGeometry(0.0),
        exterior="zero",
        space=source,
        medium=SpatialMedium(),
    )
    _, report = to_cartesian(plane, space, tolerance=0.9)
    expected = 2 / 3 + balance * np.sqrt(3) / (2 * np.pi) / 7
    assert report.band_loss == pytest.approx(expected, abs=5e-3)
    # What the conversion left out, counted on the Cartesian columns.
    assert 1 - report.energy_out / report.energy_in == pytest.approx(
        report.band_loss, abs=1e-2
    )


def _core_and_halo(space, along, share=5e-5, wide=1e-3):
    """A 30 um core along x and a wide halo holding a small share of its energy."""
    grid = _grid()
    square = np.asarray(space.r)[:, None] ** 2
    line = np.exp(-(((grid.omega - grid.omega0) / (0.02 * grid.omega0)) ** 2))
    core = np.exp(-square / 30e-6**2) * line * grid.active_mask
    halo = np.sqrt(share) * 30e-6 / wide * np.exp(-square / wide**2)
    halo = halo * line * grid.active_mask
    field = np.zeros((square.size, 2, grid.n_omega), dtype=complex)
    field[:, 0] = core
    field[:, along] += halo
    return FieldPlane.from_samples(
        1e9 * field,
        grid,
        PlaneGeometry(0.0),
        exterior="zero",
        space=space,
        medium=GLASS,
    )


@pytest.mark.parametrize("along", [0, 1])
def test_a_wide_halo_does_not_fold_into_the_window(along):
    # A share of 5e-5 passes the window's guard, but it covers some eighty periods,
    # whose images add in phase on the periodic grid: summed whole, it would add
    # 2 pi (w / L)^2 = 157 times its own energy, 0.8 % of the core's.
    source = RadialGrid(2.6e-3, 640)
    space = FreeGrid(100e-6, 32, 100e-6, 32)
    moved, report = to_cartesian(_core_and_halo(source, along), space)
    assert 4e-5 < report.window_loss < 6e-5
    reference = _core_and_halo(space, along)
    # At most the lost light folds, once: error energy within the share lost.
    assert _departure(moved, reference) ** 2 < 5e-5
    assert report.energy_out <= report.energy_in
    assert report.energy_out == pytest.approx(report.energy_in, rel=1e-4)


def test_folding_in_a_narrow_window_counts_every_image():
    # The disc through the corners of a 5 to 1 window holds several periods of its short
    # side, so the same share outside is no longer within the budget.
    source = RadialGrid(2.6e-3, 640)
    narrow = FreeGrid(500e-6, 160, 100e-6, 32)
    plane = _core_and_halo(source, 1)
    with pytest.raises(CouplingError, match="outside the Cartesian window"):
        to_cartesian(plane, narrow)
    _, report = to_cartesian(plane, narrow, tolerance=1e-3)
    assert report.window_loss < 1e-4


def test_a_weak_wing_lost_to_the_window_shows_in_its_own_share():
    # A broadened seed: 1e-6 of the energy near 650 nm in a beam four times wider. The
    # total passes the budget; the wing's own share says that it is mostly cut.
    grid = _grid()
    plane = _plane(RADIAL)
    wing = _plane(RADIAL, waist=4 * WAIST)
    blue = grid.omega > 2 * np.pi * C / 700e-9
    samples = np.where(blue, 0.0, plane.samples)
    chosen = np.where(blue, wing.samples, 0.0)
    scale = np.sum(np.abs(samples) ** 2) / np.sum(np.abs(chosen) ** 2)
    mixed = dataclasses.replace(plane, samples=samples + chosen * np.sqrt(1e-6 * scale))
    window = FreeGrid(120e-6, 48, 120e-6, 48)
    _, report = to_cartesian(mixed, window)
    is_blue = report.omega > 2 * np.pi * C / 700e-9
    assert report.window_loss < 1e-5
    # 1 - erf(sqrt(2) 120 / 160)^2 = 0.25 for the untruncated wing.
    occupied = report.window_spectrum[is_blue] > 0
    assert np.any(occupied)
    np.testing.assert_allclose(
        report.window_spectrum[is_blue][occupied], 0.25, rtol=0.1, atol=0.0
    )


def test_a_flux_the_grids_do_not_resolve_is_refused():
    # A p wave's flux per |E|^2 goes as 1/cos(theta). A focus of half a wavelength fills
    # the propagating disc to its rim, where neither grid's sum resolves that weight:
    # the energies differ by 0.3 % at a period of 20 wavelengths, with nothing outside
    # the window or beyond the band. A period whose twentieth column lies at grazing
    # raises it by 9 % instead. At two wavelengths the rim is dark.
    wavelength = 800e-9
    grid = _grid()
    source = RadialGrid(10 * wavelength, 128)
    r = np.asarray(source.r)[:, None, None]
    line = np.exp(-(((grid.omega - grid.omega0) / (0.01 * grid.omega0)) ** 2))

    def focus(waist):
        samples = 1e9 * np.exp(-((r / waist) ** 2)) * line * grid.active_mask
        return FieldPlane.from_samples(
            samples.astype(complex),
            grid,
            PlaneGeometry(0.0),
            exterior="zero",
            space=source,
            medium=SpatialMedium(),
        )

    for mismatch, gain in ((1e-6, 8.9e-2), (1e-3, -2.6e-3)):
        half = 10 * wavelength * (1 + mismatch)
        space = FreeGrid(half, 64, half, 64)
        with pytest.raises(CouplingError, match="grazing angles"):
            to_cartesian(focus(0.5 * wavelength), space)
        _, report = to_cartesian(focus(0.5 * wavelength), space, tolerance=0.2)
        assert max(report.window_loss, report.band_loss) < 1e-12
        assert report.energy_out / report.energy_in - 1 == pytest.approx(gain, rel=0.1)
        _, report = to_cartesian(focus(2 * wavelength), space)
        assert report.energy_out == pytest.approx(report.energy_in, rel=1e-6)


def test_a_field_the_radial_grid_does_not_resolve_is_refused():
    # Light at the last wavenumber of the radial grid's own band, which its nodes just
    # represent and its quadrature does not integrate between them: the Cartesian sum
    # gains 1.2 % with no loss to report and the flux in proportion.
    source = RadialGrid(0.8e-3, 32)
    grid = _grid()
    line = np.exp(-(((grid.omega - grid.omega0) / (0.01 * grid.omega0)) ** 2))
    samples = 1e9 * j0(source.k_r[-1] * source.r)[:, None, None] * line
    plane = FieldPlane.from_samples(
        (samples * grid.active_mask).astype(complex),
        grid,
        PlaneGeometry(0.0),
        exterior="zero",
        space=source,
        medium=SpatialMedium(),
    )
    space = FreeGrid(0.804e-3, 128, 0.804e-3, 128)
    with pytest.raises(CouplingError, match="does not resolve the field"):
        to_cartesian(plane, space)
    _, report = to_cartesian(plane, space, tolerance=0.02)
    assert max(report.window_loss, report.band_loss) == 0.0
    assert report.energy_out / report.energy_in == pytest.approx(1.0116, abs=2e-4)


def test_what_cannot_be_converted_is_refused():
    plane = _plane(RADIAL)
    with pytest.raises(CouplingError, match="takes a radial plane"):
        to_cartesian(_plane(SQUARE), SQUARE)
    with pytest.raises(CouplingError, match="uniform in y"):
        to_cartesian(plane, LineGrid(200e-6, 64))
    with pytest.raises(CouplingError, match="share"):
        to_cartesian(plane, SQUARE, tolerance=1.0)
    held = dataclasses.replace(plane, geometry=PlaneGeometry(0.0, held=(1e-6, 0.0)))
    with pytest.raises(CouplingError, match="holds no shift"):
        to_cartesian(held, SQUARE)
