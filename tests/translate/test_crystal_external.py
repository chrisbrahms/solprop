# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""A crystal launch from outside through the entrance face (SEP 62 section 4.5).

The energy account (Q7: the request applies before the face, in the outside vector
flux), the Fresnel transmittance at normal incidence, the sign of a tilt on the stored
axis, the tilted beam built in its own frame against an exact angular spectrum and
against the paraxial screen (V21), and the exit's account (V7).
"""

import dataclasses
import math
from typing import Literal, cast

import numpy as np
import pytest
from optmat.solid.models.registry import default_model
from scipy.special import j0

from crystal_route_cases import THRESHOLDS
from solprop import fourier
from solprop.constants import C
from solprop.crystal import (
    CrystalFrame,
    CrystalLaunch,
    CrystalMedium,
    CrystalOrientation,
)
from solprop.exceptions import TranslationError
from solprop.grid import FieldGrid, FreeGrid, LineGrid, PlaneWaveGrid
from solprop.output import MemoryOutput
from solprop.physdata import OptmatGlass
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.translate.crystal import crystal_columns
from solprop.translate.crystal_external import (
    central_polarisation,
    outside_amplitudes,
    screen_error,
)
from solprop.translate.crystal_face import (
    apply_exit,
    crystal_face_maps,
    equal_flux_energy,
    outside_index,
    sp_to_transverse,
)
from solprop.translate.crystal_launch import crystal_launch_state

AIR = SpatialMedium(material=1.0 + 0j)
"""A dispersionless outside medium of index 1."""

GRID = FieldGrid.from_limits(1e-3, 800e-9, (500e-9, 1.6e-6), 300e-15)

# Test values: the cone limited so that BBO's optic axis, 40 deg from z, clears it
# on a grid fine enough to hold a tilted beam inside the product box.
CONE = dataclasses.replace(THRESHOLDS, cutoff_fraction=1.5)

ORIENTATION = CrystalOrientation.from_wave_normal(
    math.radians(40.0), math.radians(30.0)
)
"""Off the principal planes: s and p each meet both branches."""


def _bbo() -> CrystalMedium:
    ordinary, extraordinary = (
        OptmatGlass.from_model(default_model("BBO", axis=axis)) for axis in "oe"
    )
    return CrystalMedium.uniaxial(
        ordinary=ordinary,
        extraordinary=extraordinary,
        chi2=np.zeros((3, 6)),
        form="d",
        source="no tensor",
        symmetry_tolerance=1e-12,
    )


BBO = _bbo()
FRAME = CrystalFrame.branch("ordinary", wavelength=800e-9)
ENERGY = 1e-6


def _pulse(energy: float = ENERGY) -> GaussianPulse:
    return GaussianPulse(wavelength=800e-9, fwhm=50e-15, energy=energy)


def _realise(launch, space):
    return crystal_launch_state(
        launch, GRID, space, BBO, ORIENTATION, frame=FRAME, thresholds=CONE
    )


@pytest.mark.parametrize("model", ["reflectionless", "fresnel"])
@pytest.mark.parametrize("polarisation", ["s", "p", (0.6, 0.8j)])
def test_external_launch_energy_applies_before_the_face(model, polarisation):
    # Q7 (decided): the request is the outside vector-flux energy before the face;
    # what crosses is the request (reflectionless) or the request less the
    # reflection (Fresnel); the crystal state carries exactly what crossed.
    space = LineGrid(200e-6, 512)
    beam = SpatialPulse(_pulse(), 30e-6)
    launch = CrystalLaunch.external(
        beam, angle=(0.1, 0.0), polarisation=polarisation, outside=AIR, model=model
    )
    realised, _ = _realise(launch, space)
    (account,) = realised.external
    rounding = 1e-12  # sums of ~1e5 positive terms
    assert account.before == pytest.approx(ENERGY, rel=rounding)
    inside = float(np.sum(equal_flux_energy(realised.state, GRID, space)))
    assert inside == pytest.approx(account.transmitted, rel=rounding)
    if model == "reflectionless":
        assert abs(account.reflected) <= rounding * ENERGY
    else:
        # A bare BBO face at 0.1 rad: 4.6 to 6.2 % by branch (n_e to n_o).
        assert 0.04 * ENERGY < account.reflected < 0.07 * ENERGY
    # The per-component reading is low by cos^2(theta) for p only (Q9), to the
    # beam's angular spread (w = 30 um: about 1e-2 rad).
    if polarisation == "s":
        assert account.scalar_reading == pytest.approx(ENERGY, rel=1e-3)
    if polarisation == "p":
        assert account.scalar_reading == pytest.approx(
            ENERGY * math.cos(0.1) ** 2, rel=1e-3
        )


def test_fresnel_normal_incidence_on_one_branch_is_the_textbook_transmittance():
    # On the plane wave at q = 0, a laboratory Jones vector along a branch's own
    # transverse field crosses onto that branch alone with 4 n / (1 + n)^2.
    space = PlaneWaveGrid()
    probe, tables = _realise(CrystalLaunch.slow(_pulse()), space)
    del probe
    carrier = int(np.argmin(np.abs(np.asarray(GRID.omega) - 2 * math.pi * C / 800e-9)))
    for branch in (0, 1):
        field = tables.field_map[0, :2, branch, carrier]
        jones = (complex(field[0]), complex(field[1]))
        launch = CrystalLaunch.external(
            _pulse(), angle=(0.0, 0.0), polarisation=jones, outside=AIR, model="fresnel"
        )
        realised, _ = _realise(launch, space)
        index = float(tables.k_z[0, branch, carrier] / (GRID.omega[carrier] / C))
        state = realised.state[0, :, carrier]
        assert abs(state[1 - branch]) <= 1e-12 * abs(state[branch])
        # The transmittance of that bin, from its equal-flux amplitudes: the pulse
        # spectrum spans ~2 % in omega, over which BBO's index moves ~1e-3, so
        # the transmittance is compared at the carrier bin only.
        outside = outside_amplitudes(
            launch.members[0], GRID, space, outside_index(AIR, GRID)
        )[0, :, carrier]
        scale = math.sqrt(
            realised.external[0].before
            / float(
                np.sum(
                    equal_flux_energy(
                        outside_amplitudes(
                            launch.members[0], GRID, space, outside_index(AIR, GRID)
                        ),
                        GRID,
                        space,
                    )
                )
            )
        )
        transmittance = abs(state[branch]) ** 2 / (
            np.sum(np.abs(outside) ** 2) * scale**2
        )
        assert transmittance == pytest.approx(4 * index / (1 + index) ** 2, rel=1e-12)


@pytest.mark.parametrize("theta", [0.03, -0.03])
def test_positive_tilt_lies_at_negative_stored_k(theta):
    # Conventions section 2 and SEP 62 section 4.5: a positive tilt puts the content
    # at physical q_x > 0, stored k^(s)_x < 0; its centroid at n_a (omega / c) sin.
    space = LineGrid(200e-6, 256)
    member = CrystalLaunch.external(
        SpatialPulse(_pulse(), 30e-6),
        angle=(theta, 0.0),
        polarisation="s",
        outside=AIR,
        model="reflectionless",
    ).members[0]
    b = outside_amplitudes(member, GRID, space, outside_index(AIR, GRID))
    carrier = int(np.argmin(np.abs(np.asarray(GRID.omega) - 2 * math.pi * C / 800e-9)))
    weight = np.sum(np.abs(b[:, :, carrier]) ** 2, axis=1)
    stored = float(np.sum(weight * np.asarray(space.k_x)) / np.sum(weight))
    q_x, _ = crystal_columns(space)
    physical = float(np.sum(weight * q_x) / np.sum(weight))
    assert math.copysign(1.0, stored) == -math.copysign(1.0, theta)
    expected = GRID.omega[carrier] / C * math.sin(theta)
    assert physical == pytest.approx(expected, rel=1e-3)


def _exact_line_field(x, wavenumber, waist, theta):
    """The optics-convention field on z = 0 of a 2-D Gaussian beam at angle theta.

    The beam's own angular spectrum exp(-kappa^2 w^2 / 4) integrated over its plane
    waves in its own frame, exp(i (kappa x' + k'_z z')), at the face points (x, 0),
    whose beam coordinates are x' = x cos(theta), z' = x sin(theta). Trapezoidal
    rule over +-12 / w in kappa, where the integrand is below exp(-36).
    """
    kappa = np.linspace(-12.0 / waist, 12.0 / waist, 6001)
    k_z = np.sqrt(wavenumber**2 - kappa**2)
    spectrum = np.exp(-(kappa**2) * waist**2 / 4.0)
    phase = np.exp(
        1j * (np.outer(x * math.cos(theta), kappa) + np.outer(x * math.sin(theta), k_z))
    )
    return np.trapezoid(spectrum * phase, kappa, axis=1)


def _shape_error(reference: np.ndarray, trial: np.ndarray) -> float:
    """Relative L2 residual after the best complex scale: the shape's error."""
    scale = np.vdot(trial, reference) / np.vdot(trial, trial)
    return float(np.linalg.norm(reference - scale * trial) / np.linalg.norm(reference))


@pytest.mark.parametrize("theta", [math.radians(3.0), math.atan(1.66)])
def test_frame_model_matches_the_exact_tilted_beam(theta):
    # V21: an s-polarised 2-D Gaussian (a scalar E_y) at 3 deg and at Brewster's
    # angle of BBO's ordinary index, built in its own frame, against the exact
    # angular spectrum on the face line, transformed onto the stored columns. The
    # frame model is exact per plane wave: the residual is the quadrature's and
    # the window's (measured 1e-12 and below when written).
    waist = 10e-6
    space = LineGrid(120e-6 / math.cos(theta), 4096)
    index = outside_index(AIR, GRID)
    carrier = int(np.argmin(np.abs(np.asarray(GRID.omega) - 2 * math.pi * C / 800e-9)))
    wavenumber = float(GRID.omega[carrier] / C)
    member = CrystalLaunch.external(
        SpatialPulse(_pulse(), waist),
        angle=(theta, 0.0),
        polarisation="s",
        outside=AIR,
        model="reflectionless",
    ).members[0]
    trial = sp_to_transverse(
        outside_amplitudes(member, GRID, space, index), index, GRID, space
    )
    exact = fourier.to_internal(
        _exact_line_field(np.asarray(space.x), wavenumber, waist, theta)
    )
    reference = np.fft.fft(exact)
    assert _shape_error(reference, trial[:, 1, carrier]) < 1e-9
    assert np.max(np.abs(trial[:, 0, carrier])) == 0.0


@pytest.mark.parametrize("model", ["reflectionless", "fresnel"])
def test_exit_accounts_for_every_column(model):
    # V7 and section 4.6: an exit transmits nothing on columns evanescent outside
    # and reports their energy; the rest is transmitted (reflectionless: all of
    # it, to rounding) or transmitted and reflected (Fresnel: |a|^2 - |b|^2 >= 0).
    # Total reflection into air needs internal angles beyond asin(1 / n), 39 deg
    # here: the cone of 58 deg the sign gauge admits, and an optic axis along y,
    # outside it (BBO's at 40 deg from z would lie inside).
    from builders import uniaxial_medium  # noqa: PLC0415 - the route's own builders

    space = LineGrid(30e-6, 256)
    _, tables = crystal_launch_state(
        CrystalLaunch.slow(SpatialPulse(_pulse(), 8e-6)),
        GRID,
        space,
        uniaxial_medium(1.6, 1.5),
        CrystalOrientation(np.array([[0.0, 1, 0], [0, 0, 1], [1, 0, 0]])),
        frame=CrystalFrame.branch("slow", wavelength=800e-9),
        thresholds=dataclasses.replace(THRESHOLDS, cutoff_fraction=0.85),
    )
    rng = np.random.default_rng(7)
    state = rng.normal(size=tables.k_z.shape) + 1j * rng.normal(size=tables.k_z.shape)
    state = np.where(tables.admitted[:, None, :], state, 0.0)
    maps = crystal_face_maps(AIR, tables, GRID, space, model)
    q_x, _ = crystal_columns(space)
    beyond = np.abs(q_x)[:, None] >= np.asarray(GRID.omega)[None, :] / C
    assert np.any(beyond & tables.admitted)  # the grid holds totally reflected columns
    out, report = apply_exit(maps, state, GRID, space)
    assert not np.any(out[np.broadcast_to(beyond[:, None, :], out.shape)])
    dropped = equal_flux_energy(np.where(beyond[:, None, :], state, 0.0), GRID, space)
    np.testing.assert_allclose(report.totally_reflected, dropped, rtol=1e-12)
    total = report.transmitted + report.totally_reflected + report.reflected
    np.testing.assert_allclose(total, report.inside, rtol=1e-12)
    if model == "reflectionless":
        assert np.max(np.abs(report.reflected)) <= 1e-12 * np.max(report.inside)
    else:
        assert np.all(report.reflected >= -1e-12 * np.max(report.inside))
        assert np.sum(report.reflected) > 0.01 * np.sum(report.inside)


def _second_harmonic(theta: float, polarisation: Literal["s", "p"]) -> float:
    """Run SEP 8's route on numpy_ref and return the second harmonic's energy, J/m.

    A crystal of constant indices (1.6, 1.5), optic axis along the laboratory y, its
    only tensor element d_zzz = 1 pm/V (principal d_11 with principal axis 1 along
    the laboratory z); a 50 fs, 1 mJ/m pulse of waist 10 um enters from air at
    `theta` through a reflectionless face, over 20 um in 4 fixed steps.
    """
    from builders import uniaxial_medium  # noqa: PLC0415 - the route's own builders
    from solprop.driver import Simulation, SimulationSettings  # noqa: PLC0415
    from solprop.stepper import PIController  # noqa: PLC0415
    from solprop.stepper.schedule import FixedSchedule  # noqa: PLC0415

    length, steps = 20e-6, 4
    tensor = np.zeros((3, 6))
    tensor[0, 0] = 1e-12
    medium = uniaxial_medium(1.6, 1.5, tensor)
    orientation = CrystalOrientation(np.array([[0.0, 1, 0], [0, 0, 1], [1, 0, 0]]))
    grid = FieldGrid.from_limits(length, 800e-9, (330e-9, 1.3e-6), 300e-15)
    space = LineGrid(40e-6, 512)
    launch = CrystalLaunch.external(
        SpatialPulse(GaussianPulse(wavelength=800e-9, fwhm=50e-15, energy=1e-3), 10e-6),
        angle=(theta, 0.0),
        polarisation=polarisation,
        outside=AIR,
        model="reflectionless",
    )
    settings = SimulationSettings(
        backend="numpy_ref",
        controller=PIController(rtol=1e-6, atol=0.0),
        n_save=2,
        schedule=FixedSchedule.uniform(0.0, length, length / steps),
        dz_init=length / steps,
        dz_max=length / steps,
    )
    simulation = Simulation.from_crystal(
        grid,
        space,
        medium,
        orientation,
        launch,
        # Test values: a cone of 58 deg inside, which SEP 8's sign gauge admits.
        thresholds=dataclasses.replace(THRESHOLDS, cutoff_fraction=0.85),
        settings=settings,
        mask_warning=None,
        frame=CrystalFrame.branch("ordinary", wavelength=800e-9),
        absorber=False,
        spatial_absorber=False,
        launch_budget=1e-6,
    )
    output = cast("MemoryOutput", simulation.run(progress="none"))
    field = np.asarray(output.planes()[-1].field)
    harmonic = np.asarray(grid.omega) > 3.0 * math.pi * C / 800e-9
    per_bin = equal_flux_energy(field, grid, space)
    return float(np.sum(per_bin[harmonic]))


@pytest.mark.medium
def test_second_harmonic_driven_through_e_z_alone():
    # V6: a p wave in the x-z plane is ordinary at every angle when the optic axis
    # is along y, and only E_z drives d_zzz. Undepleted, with Delta k = 0 (constant
    # index, q_2 = 2 q_1): U_2 = (2 / (eps0 c)) kappa^2 L^2 U_1^2 R_x R_t, with
    # kappa = (omega_2 / 2c) d |e_z|^3, |e_z| = sin(t) / sqrt(n cos(t)) at the
    # internal angle t, R_x = cos(theta) / (w sqrt(pi)) of the footprint and
    # R_t = sqrt(2 ln 2 / pi) / fwhm of the pulse. Measured when written: 0.87 %
    # and 0.11 % above it at 0.3 and 0.6 rad, falling fourfold with a doubled waist
    # (0.22 %, 0.03 %): the beam's angular spread, (1 / (k w t))^2.
    omega = 2.0 * math.pi * C / 800e-9
    for theta, tolerance in ((0.3, 0.015), (0.6, 0.004)):
        internal = math.asin(math.sin(theta) / 1.6)
        e_z = math.sin(internal) / math.sqrt(1.6 * math.cos(internal))
        kappa = omega / C * 1e-12 * e_z**3
        r_x = math.cos(theta) / (10e-6 * math.sqrt(math.pi))
        r_t = math.sqrt(2.0 * math.log(2.0) / math.pi) / 50e-15
        expected = (
            2.0 / (8.8541878128e-12 * C) * kappa**2 * (20e-6) ** 2 * 1e-6 * r_x * r_t
        )
        assert _second_harmonic(theta, "p") == pytest.approx(expected, rel=tolerance)
    # s is along y, the optic axis: no E_z, and no second harmonic beyond the
    # fundamental's spectral tail in the band (1e-23 J/m when written).
    assert _second_harmonic(0.6, "s") < 1e-20


@pytest.mark.parametrize(
    ("theta", "measured"), [(math.radians(3.0), 4.4e-4), (math.atan(1.66), 1.4e-2)]
)
def test_screen_model_error_against_the_exact_tilted_beam(theta, measured):
    # V21, option B: the paraxial screen on the footprint, longer by 1 / cos(theta),
    # against the same exact field. Its error is first order in the tilt, about
    # 0.7 theta / (k w) at small angles (1.5e-4 at 1 deg, 4.4e-4 at 3 deg, 1.4e-2
    # at Brewster's angle for w = 10 um when written; a third of that at 30 um).
    # Asserted within 10 % of the measured value, so a change in either model shows.
    waist = 10e-6
    space = LineGrid(120e-6 / math.cos(theta), 8192)
    index = outside_index(AIR, GRID)
    carrier = int(np.argmin(np.abs(np.asarray(GRID.omega) - 2 * math.pi * C / 800e-9)))
    member = CrystalLaunch.external(
        SpatialPulse(_pulse(), waist),
        angle=(theta, 0.0),
        polarisation="s",
        outside=AIR,
        model="reflectionless",
        tilt_model="screen",
    ).members[0]
    trial = sp_to_transverse(
        outside_amplitudes(member, GRID, space, index), index, GRID, space
    )
    wavenumber = float(GRID.omega[carrier] / C)
    exact = fourier.to_internal(
        _exact_line_field(np.asarray(space.x), wavenumber, waist, theta)
    )
    error = _shape_error(np.fft.fft(exact), trial[:, 1, carrier])
    assert error == pytest.approx(measured, rel=0.1)


def test_two_tilts_on_a_cartesian_grid_keep_their_polarisation():
    # The beam's own axes for two tilts (the least rotation from z): an "s" beam at
    # (0.02, 0.015) rad is polarised along its central ray's s in the laboratory, to
    # second order in the tilt and the angular spread (measured 2.5e-8 of its energy
    # across when written), and its centroid lies at the tilts' q. The column-wise
    # s/p split is not the beam's: each column's s turns with the azimuth of its q,
    # and near q = 0 a beam of angular spread comparable to its tilt has a large
    # share in the column-wise p (7 % here), which the face handles column by column.
    space = FreeGrid(80e-6, 64, 80e-6, 64)
    angle = (0.02, 0.015)
    member = CrystalLaunch.external(
        SpatialPulse(_pulse(), 20e-6),
        angle=angle,
        polarisation="s",
        outside=AIR,
        model="reflectionless",
    ).members[0]
    index = outside_index(AIR, GRID)
    b = outside_amplitudes(member, GRID, space, index)
    carrier = int(np.argmin(np.abs(np.asarray(GRID.omega) - 2 * math.pi * C / 800e-9)))
    field = sp_to_transverse(b, index, GRID, space)[:, :, carrier]
    assert member.external is not None
    _, s_central, _ = central_polarisation(member.external)
    along = s_central[:2] / np.linalg.norm(s_central[:2])
    across = np.array([-along[1], along[0]])
    assert np.sum(np.abs(field @ across) ** 2) < 1e-6 * np.sum(
        np.abs(field @ along) ** 2
    )
    q_x, q_y = crystal_columns(space)
    weight = np.sum(np.abs(b[:, :, carrier]) ** 2, axis=1)
    wavenumber = float(GRID.omega[carrier] / C)
    for q, tilt in ((q_x, angle[0]), (q_y, angle[1])):
        centroid = float(np.sum(weight * q) / np.sum(weight))
        assert centroid == pytest.approx(wavenumber * math.sin(tilt), rel=1e-3)


def _screen_member(m, waist, theta, polarisation, *, tilt_model="screen"):
    return CrystalLaunch.external(
        SpatialPulse(_pulse(), waist, m=m),
        angle=(theta, 0.0),
        polarisation=polarisation,
        outside=AIR,
        model="reflectionless",
        tilt_model=tilt_model,
    ).members[0]


def _exact_super_gaussian(space, m, waist, theta, polarisation, wavenumber):
    """Equal-flux (b_s, b_p) of a tilted super-Gaussian by direct quadrature.

    Its angular spectrum in its own frame by the trapezoidal rule on the profile, at the
    rotated wave vector of each column, with the Jacobian k'_z / k_z.
    """
    q_x, q_y = crystal_columns(space)
    k_z = np.sqrt(np.maximum(wavenumber**2 - q_x**2 - q_y**2, 1.0))
    across = q_x * math.cos(theta) - k_z * math.sin(theta)
    along = q_x * math.sin(theta) + k_z * math.cos(theta)
    x = np.linspace(-3 * waist, 3 * waist, 601)
    step = x[1] - x[0]
    if isinstance(space, LineGrid):
        profile = np.exp(-((np.abs(x) / waist) ** (2 * m)))
        shape = np.cos(np.outer(across, x)) @ profile * step
    else:
        radius = np.linspace(0, 3 * waist, 1201)
        profile = np.exp(-((radius / waist) ** (2 * m))) * radius
        kappa = np.hypot(across, q_y)
        step = radius[1] - radius[0]
        # The trapezoidal rule's end correction at r = 0, where the integrand is r.
        shape = j0(np.outer(kappa, radius)) @ profile * step + step**2 / 12
    amplitude = shape * along / k_z
    if polarisation == "s":
        lab = np.stack([0 * across, 1 + 0 * across, -q_y / along], axis=0)
    else:
        lab = np.stack([1 + 0 * across, 0 * across, -across / along], axis=0)
    e_x = lab[0] * math.cos(theta) + lab[2] * math.sin(theta)
    e_z = -lab[0] * math.sin(theta) + lab[2] * math.cos(theta)
    field = np.stack([e_x, lab[1], e_z]) * amplitude * np.sqrt(k_z)
    return np.where(wavenumber**2 > q_x**2 + q_y**2, field, 0.0)


@pytest.mark.parametrize("m", [2, 4])
@pytest.mark.parametrize("polarisation", ["s", "p"])
@pytest.mark.parametrize("kind", ["line", "cartesian"])
def test_the_screen_error_is_its_distance_from_the_exact_beam(m, polarisation, kind):
    # V21, option B for the super-Gaussian members it is admitted for.
    theta, waist = 0.1, 30e-6
    space = (
        LineGrid(150e-6, 1024) if kind == "line" else FreeGrid(75e-6, 160, 75e-6, 160)
    )
    index = outside_index(AIR, GRID)
    omega = np.asarray(GRID.omega)
    carrier = int(np.argmin(np.abs(omega - 2 * math.pi * C / 800e-9)))
    member = _screen_member(m, waist, theta, polarisation)
    b = outside_amplitudes(member, GRID, space, index)[:, :, carrier]
    trial = sp_to_transverse(
        outside_amplitudes(member, GRID, space, index), index, GRID, space
    )[:, :, carrier]
    k = float(omega[carrier] / C)
    q_x, q_y = crystal_columns(space)
    k_z = np.sqrt(np.maximum(k**2 - q_x**2 - q_y**2, 1.0))
    e_z = -(q_x * trial[:, 0] + q_y * trial[:, 1]) / k_z
    got = np.stack([trial[:, 0], trial[:, 1], e_z]) * np.sqrt(k_z)
    # The stored spectrum's phase origin is the first node, and it is a conjugate.
    x_0 = float(np.asarray(space.x)[0])
    y_0 = 0.0 if kind == "line" else float(np.asarray(space.y)[0])
    exact = _exact_super_gaussian(space, m, waist, theta, polarisation, k) * np.exp(
        -1j * (q_x * x_0 + q_y * y_0)
    )
    assert np.linalg.norm(b) > 0
    got, exact = got / np.linalg.norm(got), exact / np.linalg.norm(exact)
    overlap = abs(np.vdot(got, exact))
    measured = math.sqrt(max(2.0 - 2.0 * overlap, 0.0))
    # The estimate at the carrier: it is quoted at the longest occupied wavelength.
    power = np.abs(outside_amplitudes(member, GRID, space, index)) ** 2
    bins = np.sum(power, axis=(0, 1))
    longest = np.min(omega[(bins > 1e-6 * bins.max()) & (omega > 0)])
    estimate = screen_error(member, GRID, space, index) * longest / omega[carrier]
    assert measured == pytest.approx(estimate, rel=0.01)


@pytest.mark.parametrize("angle", [(0.3, 0.0), (0.0, 0.3), (0.2, -0.25)])
def test_the_screen_stretches_the_footprint_in_the_plane_of_incidence_only(angle):
    # A beam round about its own axis: on the face its rms width is longer by
    # 1 / cos(theta) along the plane of incidence, and its own across it.
    waist = 20e-6
    space = FreeGrid(80e-6, 192, 80e-6, 192)
    member = CrystalLaunch.external(
        SpatialPulse(_pulse(), waist, m=2),
        angle=angle,
        polarisation="s",
        outside=AIR,
        model="reflectionless",
        tilt_model="screen",
    ).members[0]
    index = outside_index(AIR, GRID)
    b = outside_amplitudes(member, GRID, space, index)
    carrier = int(np.argmin(np.abs(np.asarray(GRID.omega) - 2 * math.pi * C / 800e-9)))
    field = sp_to_transverse(b, index, GRID, space)[:, :, carrier]
    nodes = np.fft.ifft2(field.reshape(192, 192, 2), axes=(0, 1))
    power = np.sum(np.abs(nodes) ** 2, axis=2)
    x, y = np.meshgrid(np.asarray(space.x), np.asarray(space.y))
    sines = np.sin(angle)
    size = float(np.hypot(*sines))
    along = (x * sines[0] + y * sines[1]) / size
    across = (x * sines[1] - y * sines[0]) / size
    widths = [math.sqrt(np.sum(power * u**2) / np.sum(power)) for u in (along, across)]
    assert widths[0] / widths[1] == pytest.approx(1 / math.sqrt(1 - size**2), rel=1e-3)
    radius = np.linspace(0, 2 * waist, 4001)
    weight = np.exp(-2 * (radius / waist) ** 4) * radius
    own = math.sqrt(np.sum(weight * radius**2) / np.sum(weight) / 2)
    assert widths[1] == pytest.approx(own, rel=1e-3)


def test_the_screen_is_refused_above_the_launch_budget():
    space = LineGrid(150e-6, 1024)
    member = _screen_member(2, 30e-6, 0.05, "s")
    launch = CrystalLaunch((member,))
    error = screen_error(member, GRID, space, outside_index(AIR, GRID))

    def realise(budget, what=launch):
        return crystal_launch_state(
            what,
            GRID,
            space,
            BBO,
            ORIENTATION,
            frame=FRAME,
            thresholds=CONE,
            launch_budget=budget,
        )

    with pytest.raises(TranslationError, match="paraxial tilt screen has a relative"):
        realise(0.99 * error)
    realise(1.01 * error)
    # A Gaussian has the exact form, whatever the budget.
    gaussian = CrystalLaunch((_screen_member(1, 30e-6, 0.05, "s"),))
    with pytest.raises(TranslationError, match="tilt_model='frame'"):
        realise(0.5, gaussian)


def _outside(waist, angle, **beam):
    return CrystalLaunch.external(
        SpatialPulse(_pulse(), waist, **beam),
        angle=(angle, 0.0),
        polarisation="s",
        outside=AIR,
        model="reflectionless",
    )


def test_a_beam_that_would_wrap_is_refused():
    # In time: the front of a beam at theta arrives x sin(theta) / c late across its
    # footprint; at 0.2 rad and 200 um off the axis, 133 fs. In space: a displaced beam
    # at the edge, one a whole period away, which returns to the centre, and a wide one
    # on the axis. Each is written in closed form on periodic axes, so nothing cut from
    # the field would show it.
    fine = LineGrid(1e-3, 2700)
    with pytest.raises(TranslationError, match="delays the pulse front"):
        _realise(_outside(300e-6, 0.2), fine)
    coarse = LineGrid(1e-3, 256)
    for beam in ({"displacement": (0.9e-3, 0.0)}, {"displacement": (2e-3, 0.0)}):
        with pytest.raises(TranslationError, match="reaches the window's edge"):
            _realise(_outside(100e-6, 0.0, **beam), coarse)
    with pytest.raises(TranslationError, match="reaches the window's edge"):
        _realise(_outside(600e-6, 0.0), coarse)
    # The same beams inside the window are launched whole.
    realised, _ = _realise(_outside(100e-6, 0.0, displacement=(0.6e-3, 0.0)), coarse)
    assert realised.external[0].before == pytest.approx(ENERGY, rel=1e-12)


@pytest.mark.parametrize("angle", [0.0, 0.12])
@pytest.mark.parametrize("propz", [-1.5e-3, 1.5e-3])
def test_a_beam_past_its_waist_is_the_waist_beam_carried_along_its_axis(angle, propz):
    # Going propz along the axis u is propz cos(theta) along z and propz sin(theta)
    # along x: the beam at its waist, carried by exp(-i k_z propz cos(theta)) and moved
    # back by -propz sin(theta), less the vacuum delay propz / c of the axis.
    space = LineGrid(200e-6, 512)
    index = outside_index(AIR, GRID)
    waist, carried = (
        outside_amplitudes(
            _outside(20e-6, angle, propz=z).members[0], GRID, space, index
        )
        for z in (0.0, propz)
    )
    omega = np.asarray(GRID.omega)
    stored = np.asarray(space.k_x)[:, None]
    k_z = np.sqrt(np.maximum((omega / C) ** 2 - stored**2, 0.0))
    phase = (
        k_z * propz * math.cos(angle)
        - stored * propz * math.sin(angle)
        - omega * propz / C
    )
    expected = waist * np.exp(-1j * phase)[:, None, :]
    size = np.max(np.abs(waist))
    # The delay's numerical derivative rounds at 1e-14 relative, on a phase of 1e4 rad.
    assert np.max(np.abs(carried - expected)) < 1e-9 * size
    assert np.max(np.abs(carried - waist)) > 0.1 * size
