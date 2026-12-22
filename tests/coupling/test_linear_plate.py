# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The linear plate against closed forms (SEP 62 section 4.7: V8, V9, V22, V23, V24).

The plate is face to face with no air in it: ``J`` carries the full phase ``K_zj d``
and the output plane lies ``d cos(alpha)`` downstream of the input. Everything is in
the optics convention with the physical ``kappa``; on stored arrays
the column ``c`` holds ``kappa = -k^(s)``. Calcite and crystalline quartz have no index
model in optmat: the Sellmeier fits below are illustrative (G. Ghosh, Opt. Commun.
163, 95 (1999), transcribed from memory, not checked against the paper) and serve
only as plausible dispersion for the tests. MgF2 is optmat's Dodge (1984) model.
"""

import dataclasses
import math

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from builders import biaxial_medium, uniaxial_medium
from solprop.constants import C
from solprop.coupling import (
    FieldPlane,
    FreeSpace,
    LinearPlate,
    PlaneGeometry,
    RadialPlateWarning,
    transport,
)
from solprop.coupling.plate import _ring_jones
from solprop.crystal import CrystalMedium, CrystalOrientation
from solprop.crystal.gauge import optic_axes
from solprop.crystal.plate import plate_transfer, tilt_rotation
from solprop.exceptions import (
    CouplingError,
    CrystalError,
    WindowDelayWarning,
    WindowShiftWarning,
)
from solprop.fourier import spectrum_to_internal
from solprop.grid import EnvelopeGrid, FreeGrid, RadialGrid
from solprop.physdata import SellmeierGlass, magnesium_fluoride
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium

LAMBDA = 800e-9
OMEGA = 2 * math.pi * C / LAMBDA
K0 = OMEGA / C
AIR = SpatialMedium(material=1.0 + 0j)


def _sellmeier(poles: tuple[tuple[float, float], ...], name: str) -> SellmeierGlass:
    """A test-only index; a pole at zero wavelength is a constant term."""
    return SellmeierGlass(
        name=name,
        source="illustrative",
        wavelength_range=(2e-7, 5e-6),
        citation="Ghosh 1999 form, transcribed from memory; illustrative only",
        poles=poles,
    )


CALCITE_O = _sellmeier(
    (
        (0.73358749, 0.0),
        (0.96464345, math.sqrt(1.94325203e-2)),
        (1.82831454, math.sqrt(120.0)),
    ),
    "calcite o (illustrative)",
)
CALCITE_E = _sellmeier(
    (
        (0.35859695, 0.0),
        (0.82427830, math.sqrt(1.06689543e-2)),
        (0.14429128, math.sqrt(120.0)),
    ),
    "calcite e (illustrative)",
)
QUARTZ_O = _sellmeier(
    ((0.28604141, 0.0), (1.07044083, math.sqrt(1.00585997e-2)), (1.10202242, 10.0)),
    "quartz o (illustrative)",
)
QUARTZ_E = _sellmeier(
    ((0.28851804, 0.0), (1.09509924, math.sqrt(1.02101864e-2)), (1.15662475, 10.0)),
    "quartz e (illustrative)",
)
BK7 = _sellmeier(
    (
        (1.03961212, math.sqrt(0.00600069867)),
        (0.231792344, math.sqrt(0.0200179144)),
        (1.01046945, math.sqrt(103.560653)),
    ),
    "BK7 (illustrative)",
)


def _uniaxial(ordinary, extraordinary) -> CrystalMedium:
    return CrystalMedium.uniaxial(
        ordinary=ordinary,
        extraordinary=extraordinary,
        chi2=np.zeros((3, 6)),
        form="d",
        source="no tensor: a linear plate",
        symmetry_tolerance=0.0,
    )


CRYSTALS = {
    "calcite": _uniaxial(CALCITE_O, CALCITE_E),
    "quartz": _uniaxial(QUARTZ_O, QUARTZ_E),
    "MgF2": _uniaxial(magnesium_fluoride(axis="o"), magnesium_fluoride(axis="e")),
}


def _axis_orientation(axis: np.ndarray) -> CrystalOrientation:
    """The orientation with the optic axis (principal 3) along `axis`, plate frame."""
    third = np.asarray(axis, float) / np.linalg.norm(axis)
    helper = np.array([0.0, 0.0, 1.0]) if abs(third[2]) < 0.9 else np.array([1.0, 0, 0])
    first = np.cross(helper, third)
    first /= np.linalg.norm(first)
    second = np.cross(third, first)
    return CrystalOrientation(np.stack([first, second, third], axis=-1))


def _in_face(psi: float) -> CrystalOrientation:
    """Optic axis in the plate's face at `psi` from the beam's x."""
    return _axis_orientation(np.array([math.cos(psi), math.sin(psi), 0.0]))


def _index(model, omega):
    return float(np.real(model.index(np.array([omega])))[0])


def _group_index(model, omega):
    values = np.array([omega])
    return float(np.real(model.index(values) + omega * model.dindex_domega(values))[0])


def _plane(
    space,
    *,
    waist=100e-6,
    polarisation=None,
    fwhm=30e-15,
    span=(700e-9, 920e-9),
    trange=400e-15,
):
    grid = EnvelopeGrid.from_limits(0.1, LAMBDA, span, trange)
    pulse = GaussianPulse(wavelength=LAMBDA, fwhm=fwhm, energy=1e-6)
    beam = (
        SpatialPulse(pulse, waist)
        if polarisation is None
        else SpatialPulse(pulse, waist, jones=polarisation)
    )
    return FieldPlane.from_pulse(
        beam, grid, PlaneGeometry(0.0), space=space, medium=AIR
    )


def _centroid(plane: FieldPlane, space: FreeGrid, component: int = 0):
    """Intensity centroid ``(x, y)`` of one stored component, m."""
    internal = spectrum_to_internal(plane.samples, kind=plane.grid.kind)
    shape = (space.n_y, space.n_x, -1)
    field = np.fft.ifft2(internal[:, component, :].reshape(shape), axes=(0, 1))
    intensity = np.sum(np.abs(field) ** 2, axis=-1)
    total = intensity.sum()
    return (
        float(np.sum(intensity.sum(0) * space.x) / total),
        float(np.sum(intensity.sum(1) * space.y) / total),
    )


# ------------------------------------------------------------------------- V8


@pytest.mark.parametrize("alpha", [0.0, 0.2, 0.5])
@pytest.mark.parametrize("n", [1.5, 2.2])
def test_isotropic_plate_is_the_effective_thickness_phase(alpha, n):
    """V8/V9: reflectionless isotropic J per plane wave against the closed form."""
    rng = np.random.default_rng(8)
    kx = rng.uniform(-0.2, 0.2, 40) * K0
    ky = rng.uniform(-0.2, 0.2, 40) * K0
    rotation = tilt_rotation((0.3, 1.0), alpha)
    d = 1e-3
    transfer = plate_transfer(
        np.full(40, OMEGA),
        kx,
        ky,
        outside_index=1.0,
        thickness=d,
        rotation=rotation,
        model="reflectionless",
        inside_index=np.full(40, n),
    )
    k_z = np.sqrt(K0**2 - kx**2 - ky**2)
    cos_t = (np.stack([kx, ky, k_z], -1) @ rotation[:, 2]) / K0
    # Face to face: the full phase K_z d, with no outside medium subtracted.
    expected = np.exp(1j * K0 * d * np.sqrt(n**2 - (1 - cos_t**2)))
    # Phase K d ~ 1e4 rad: rounding of the phase is ~1e-12 absolute.
    assert np.max(np.abs(transfer.jones - expected[:, None, None] * np.eye(2))) < 1e-11


def test_isotropic_plate_delay_and_gdd_from_the_index_model():
    """V8: untilted BK7 2 mm, the absolute delay d n_g / c (no air subtracted), the
    GDD d dn_g/domega / c, and the plane advanced by d."""
    space = FreeGrid(400e-6, 16, 400e-6, 16)
    plane = _plane(space)
    glass = SpatialMedium(material=BK7)
    d = 2e-3
    out, report = transport(plane, [LinearPlate(glass, d, AIR, "reflectionless")])
    diagnostics = report.elements[0].diagnostics
    expected = d * _group_index(BK7, OMEGA) / C
    assert diagnostics["delay_removed"] == pytest.approx(expected, rel=1e-8)
    assert diagnostics["group_delay_slow"] == pytest.approx(expected, rel=1e-8)
    assert diagnostics["round_trip_delay_slow"] == pytest.approx(2 * expected, rel=1e-8)
    assert out.reference.delay == pytest.approx(expected, rel=1e-8)
    assert out.geometry.z == pytest.approx(d, rel=1e-15)
    assert diagnostics["axial_advance"] == d
    # GDD: the residual spectral phase at the central column, against d/c dn_g/domega.
    column = 0  # kappa = 0
    ratio = out.samples[column, 0] / np.where(
        plane.samples[column, 0] != 0, plane.samples[column, 0], 1
    )
    omega = plane.grid.omega
    near = np.abs(omega - OMEGA) < 0.02 * OMEGA
    phase = np.unwrap(np.angle(ratio[near]))
    gdd = np.polyfit(omega[near] - OMEGA, phase, 4)[-3] * 2
    h = 1e-4 * OMEGA
    dng = (_group_index(BK7, OMEGA + h) - _group_index(BK7, OMEGA - h)) / (2 * h)
    assert gdd == pytest.approx(d * dng / C, rel=1e-4)
    assert abs(report.elements[0].approximation_error) < 1e-12 * report.energy_in


# ------------------------------------------------------------------------- V9


def _ray_trace(alpha: float, n: float, d: float) -> tuple[float, float]:
    """The isotropic plate's ray on the output plane, tilt about +y, air outside.

    The ray enters at the origin along z, refracts to ``beta`` (Snell), runs to the exit
    face ``r . n_hat = d`` and continues along z (forwards or back) to the output plane
    ``z = d cos(alpha)``; its x there, and the output plane's z.
    """
    beta = math.asin(math.sin(alpha) / n)
    inside = np.array([math.sin(alpha - beta), math.cos(alpha - beta)])  # (x, z)
    normal = np.array([math.sin(alpha), math.cos(alpha)])
    exit_point = inside * d / float(inside @ normal)
    return float(exit_point[0]), d * math.cos(alpha)


@pytest.mark.parametrize("alpha", [0.3, 0.5236])
def test_tilted_plate_displacement(alpha):
    """V9 and Q3: the window-mode centroid on the output plane against a ray trace,
    the reported displacement d sin(alpha - beta) / cos(beta), the translation
    d n_hat_perp and advance d cos(alpha), and the origin mode holding exactly the
    displacement in the plane's held shift, its path origin unmoved."""
    space = FreeGrid(600e-6, 64, 600e-6, 32)
    plane = _plane(space)  # w = 100 um: z_R = 39 mm >> d, no diffraction to speak of
    glass = SpatialMedium(material=BK7)
    d = 1e-3
    n = _index(BK7, OMEGA)
    beta = math.asin(math.sin(alpha) / n)
    expected = d * math.sin(alpha - beta) / math.cos(beta)
    ray_x, ray_z = _ray_trace(alpha, n, d)
    assert ray_x == pytest.approx(expected, rel=1e-13)
    window, report = transport(
        plane,
        [
            LinearPlate(
                glass,
                d,
                AIR,
                "reflectionless",
                tilt=("y", alpha),
                displacement="window",
            )
        ],
    )
    diag = report.elements[0].diagnostics
    assert diag["displacement_slow_x"] == pytest.approx(expected, rel=1e-8)
    assert diag["translation_x"] == pytest.approx(d * math.sin(alpha), rel=1e-15)
    assert diag["axial_advance"] == pytest.approx(ray_z, rel=1e-15)
    x, y = _centroid(window, space)
    # The centroid carries the pulse's lateral colour (the shift's dispersion).
    assert x == pytest.approx(ray_x, rel=2e-3)
    assert abs(y) < 1e-9
    assert window.geometry.origin == pytest.approx((0.0, 0.0, ray_z), abs=1e-18)
    assert window.geometry.z == pytest.approx(ray_z, rel=1e-15)
    held, held_report = transport(
        plane,
        [
            LinearPlate(
                glass,
                d,
                AIR,
                "reflectionless",
                tilt=("y", alpha),
                displacement="origin",
            )
        ],
    )
    shift = held_report.elements[0].diagnostics["held_shift_x"]
    assert shift == diag["displacement_slow_x"]
    # The shift is held beside the path, which the storage does not move.
    assert held.geometry.held == (shift, 0.0)
    assert held.geometry.origin == window.geometry.origin
    held_x = _centroid(held, space)[0]
    assert abs(held_x) < 2e-3 * expected
    # Moving the shift into the origin moves the field by exactly that shift.
    assert held_x + shift == pytest.approx(x, abs=1e-12)


@pytest.mark.parametrize("alpha", [0.0, 0.3, 0.5236, 0.9])
def test_tilted_plate_group_delay(alpha):
    """The delay between the two planes of an isotropic plate at incidence alpha:
    tau = d [n n_g - n_a n_ga sin^2 alpha] / (c n cos beta), from d/domega of
    K_z d = d (omega / c) sqrt(n^2 - n_a^2 sin^2 alpha) at fixed alpha; the reported
    delay and the phase slope of the field's central column."""
    space = FreeGrid(1.5e-3, 64, 600e-6, 16)
    plane = _plane(space, span=(780e-9, 820e-9), fwhm=80e-15)
    glass = SpatialMedium(material=BK7)
    d = 1e-3
    n, n_g = _index(BK7, OMEGA), _group_index(BK7, OMEGA)
    beta = math.asin(math.sin(alpha) / n)
    expected = d * (n * n_g - math.sin(alpha) ** 2) / (C * n * math.cos(beta))
    out, report = transport(
        plane,
        [LinearPlate(glass, d, AIR, "reflectionless", tilt=("y", alpha))],
    )
    diag = report.elements[0].diagnostics
    assert diag["group_delay_slow"] == pytest.approx(expected, rel=1e-8)
    # The central column (kappa = 0): on FieldPlane.samples (optics convention) the
    # ratio is J exp(-i (phi + omega tau)); its phase slope plus the removed delay.
    omega = plane.grid.omega
    near = (np.abs(omega - OMEGA) < 0.02 * OMEGA) & (plane.samples[0, 0] != 0)
    ratio = out.samples[0, 0, near] / plane.samples[0, 0, near]
    order = np.argsort(omega[near])
    slope = np.polyfit(
        omega[near][order] - OMEGA, np.unwrap(np.angle(ratio[order])), 4
    )[-2]
    assert slope + diag["delay_removed"] == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("space_kind", ["cartesian", "radial"])
def test_untilted_plate_is_the_excess_over_air_then_free_space(space_kind):
    """Untilted, the face-to-face plate equals the excess over air,
    exp(i (K_z - k_z^a) d) per column (closed form, isotropic), followed by
    FreeSpace(d), to rounding."""
    space = (
        FreeGrid(600e-6, 32, 600e-6, 32)
        if space_kind == "cartesian"
        else RadialGrid(600e-6, 48)
    )
    plane = _plane(space)
    glass = SpatialMedium(material=BK7)
    d = 2e-3
    out, report = transport(plane, [LinearPlate(glass, d, AIR, "reflectionless")])
    omega = plane.grid.omega
    band = np.abs(plane.samples).sum(axis=(0, 1)) > 0
    if isinstance(space, FreeGrid):
        kappa_sq = np.asarray(space.kperp_sq)
    else:
        kappa_sq = np.asarray(space.k_r) ** 2
    n_w = np.where(band, np.real(BK7.index(np.where(band, omega, OMEGA))), 1.0)
    k_glass = np.sqrt((n_w * omega / C) ** 2 - kappa_sq[:, None] + 0j)
    k_air = np.sqrt((omega / C) ** 2 - kappa_sq[:, None] + 0j)
    # FieldPlane.samples carry the optics convention: the factor itself.
    excess = np.where(band, np.exp(1j * (k_glass - k_air) * d), 0.0)
    step = dataclasses.replace(plane, samples=plane.samples * excess[:, None, :])
    reference, free_report = transport(step, [FreeSpace(d, AIR)])
    diag, free = report.elements[0].diagnostics, free_report.elements[0].diagnostics

    def restored(field, phase, delay):
        return field * np.exp(1j * (phase + omega * delay))[None, None, :]

    plate_field = restored(out.samples, diag["phase_removed"], diag["delay_removed"])
    free_field = restored(
        reference.samples, free["phase_removed"], free["delay_removed"]
    )
    # The plate returns both polarisations; the second stays zero to rounding.
    scale = np.max(np.abs(plate_field))
    assert np.max(np.abs(plate_field[:, 1])) < 1e-14 * scale
    error = np.max(np.abs(plate_field[:, :1] - free_field)) / scale
    # Phases ~ K d ~ 2.4e4 rad: rounding ~ 1e-11.
    assert error < 1e-10
    assert out.geometry.z == reference.geometry.z == pytest.approx(d, rel=1e-15)


def test_birefringent_group_delays_and_walk_off():
    """V9: untilted calcite. Axis in the face: each eigenpolarisation's delay is
    d n_g / c of its index model. Axis at 45 deg in x-z: the e branch walks off
    by -d tan(rho) along x,
    tan(rho) = (n_o^2 - n_e^2) sin cos / (n_e^2 cos^2 + n_o^2 sin^2)."""
    space = FreeGrid(400e-6, 32, 400e-6, 32)
    # A window that holds the branches' 0.6 ps differential delay unwrapped.
    plane = _plane(space, polarisation=(1.0, 1.0), trange=1.6e-12)
    medium = CRYSTALS["calcite"]
    d = 1e-3
    _, report = transport(
        plane,
        [LinearPlate(medium, d, AIR, "reflectionless", orientation=_in_face(0.0))],
    )
    diag = report.elements[0].diagnostics
    # calcite is negative: the slow branch is o.
    assert diag["group_delay_slow"] == pytest.approx(
        d * _group_index(CALCITE_O, OMEGA) / C, rel=1e-8
    )
    assert diag["group_delay_fast"] == pytest.approx(
        d * _group_index(CALCITE_E, OMEGA) / C, rel=1e-8
    )
    theta = math.pi / 4
    oblique = _axis_orientation(np.array([math.sin(theta), 0.0, math.cos(theta)]))
    out, report = transport(
        plane, [LinearPlate(medium, d, AIR, "reflectionless", orientation=oblique)]
    )
    diag = report.elements[0].diagnostics
    n_o, n_e = _index(CALCITE_O, OMEGA), _index(CALCITE_E, OMEGA)
    s, c = math.sin(theta), math.cos(theta)
    tan_rho = (n_o**2 - n_e**2) * s * c / (n_e**2 * c**2 + n_o**2 * s**2)
    assert diag["displacement_fast_x"] == pytest.approx(-d * tan_rho, rel=1e-7)
    assert abs(diag["displacement_slow_x"]) < 1e-12
    # e is polarised along x here, o along y: the centroids of the two components.
    assert _centroid(out, space, 0)[0] == pytest.approx(-d * tan_rho, rel=2e-3)
    assert abs(_centroid(out, space, 1)[0]) < 1e-3 * d * tan_rho


# ------------------------------------------------------------------------- V23


def _rotation2(psi):
    return np.array([[math.cos(psi), -math.sin(psi)], [math.sin(psi), math.cos(psi)]])


@pytest.mark.parametrize("order", [0, 7])
@pytest.mark.parametrize("fraction", [0.5, 0.25])
def test_waveplate_rotation_against_closed_form(order, fraction):
    """V23 rotation: MgF2 half- and quarter-wave plates, zero- and multi-order, the
    axis at 0 to 90 deg; J against R diag(e^{i phi_e}, e^{i phi_o}) R^T per bin."""
    medium = CRYSTALS["MgF2"]
    n_o, n_e = (
        _index(magnesium_fluoride(axis="o"), OMEGA),
        _index(magnesium_fluoride(axis="e"), OMEGA),
    )
    d = (order + fraction) * LAMBDA / (n_e - n_o)
    omega = OMEGA * np.linspace(0.9, 1.1, 21)
    n_o_w = np.real(medium.permittivity[0].index(omega))
    n_e_w = np.real(medium.permittivity[2].index(omega))
    for psi in np.radians(np.arange(0, 91, 15)):
        eps = medium.permittivity_lab(omega, _in_face(psi))
        transfer = plate_transfer(
            omega,
            np.zeros_like(omega),
            np.zeros_like(omega),
            outside_index=1.0,
            thickness=d,
            rotation=np.eye(3),
            model="reflectionless",
            permittivity=eps,
        )
        rot = _rotation2(psi)
        phases = np.stack([n_e_w, n_o_w], -1) * (omega / C * d)[:, None]
        expected = rot @ (np.exp(1j * phases)[..., None] * rot.T)
        assert np.max(np.abs(transfer.jones - expected)) < 1e-11
        # Crossed analyser and the half-wave rotation at the design wavelength.
        centre = transfer.jones[10]
        through = abs((centre @ np.array([1.0, 0.0]))[1]) ** 2
        gamma = 2 * math.pi * fraction
        assert through == pytest.approx(
            math.sin(2 * psi) ** 2 * math.sin(gamma / 2) ** 2, abs=1e-10
        )
        if fraction == 0.5:
            out = centre @ np.array([1.0, 0.0])
            out = out * np.exp(-1j * np.angle(out[np.argmax(np.abs(out))]))
            assert np.allclose(
                np.real(out) * np.sign(np.real(out[0]) or 1),
                np.array([math.cos(2 * psi), math.sin(2 * psi)])
                * np.sign(math.cos(2 * psi) or 1),
                atol=1e-10,
            )


@pytest.mark.parametrize("model", ["reflectionless", "fresnel"])
@pytest.mark.parametrize("about", ["normal to the axis", "the axis"])
def test_tilted_waveplate_retardance_and_transmission(model, about):
    """V23 incidence: axis along x, tilt about y (plane of incidence holds the axis) or
    about x (the axis itself), 0 to 40 deg; retardance against the uniaxial closed
    forms; Fresnel moduli against the equal-flux transmittance of each face."""
    medium = CRYSTALS["MgF2"]
    n_o, n_e = (_index(medium.permittivity[i], OMEGA) for i in (0, 2))
    d = 7.5 * LAMBDA / (n_e - n_o)
    eps = medium.permittivity_lab(np.array([OMEGA]), _in_face(0.0))[0]
    for alpha in np.radians([0.0, 10.0, 20.0, 30.0, 40.0]):
        axis = (0.0, 1.0) if about == "normal to the axis" else (1.0, 0.0)
        transfer = plate_transfer(
            np.array([OMEGA]),
            np.zeros(1),
            np.zeros(1),
            outside_index=1.0,
            thickness=d,
            rotation=tilt_rotation(axis, alpha),
            model=model,
            permittivity=eps,
        )
        jones = transfer.jones[0]
        s2 = math.sin(alpha) ** 2
        kz_o = K0 * math.sqrt(n_o**2 - s2)
        if about == "normal to the axis":
            kz_e = (n_e / n_o) * kz_o
            e_index, o_index = 0, 1  # e is p (beam x), o is s (beam y)
        else:
            kz_e = K0 * math.sqrt(n_e**2 - s2)
            e_index, o_index = 0, 1  # e along the axis = beam x (s); o is p (beam y)
        gamma = (kz_e - kz_o) * d
        assert abs(jones[0, 1]) < 1e-12 and abs(jones[1, 0]) < 1e-12
        measured = np.angle(jones[e_index, e_index] * np.conj(jones[o_index, o_index]))
        assert abs(np.angle(np.exp(1j * (measured - gamma)))) < 1e-10
        if model == "reflectionless":
            assert np.allclose(np.abs(np.diag(jones)), 1.0, atol=1e-12)
            continue
        kz_a = K0 * math.cos(alpha)

        def through(y_a, y_c):
            return 4 * y_a * y_c / (y_a + y_c) ** 2

        # s admittance K_z / k0; p admittance eps_t k0 / K_z (eps_t tangential to the
        # plane of incidence). Both exact here.
        if about == "normal to the axis":
            t_e = through(1.0 / (kz_a / K0), n_e**2 / (kz_e / K0))  # p, eps_xx = n_e^2
            t_o = through(kz_a / K0, kz_o / K0)  # s
        else:
            t_e = through(kz_a / K0, kz_e / K0)  # s, along the axis
            t_o = through(1.0 / (kz_a / K0), n_o**2 / (kz_o / K0))  # p, isotropic n_o
        assert abs(jones[e_index, e_index]) == pytest.approx(t_e, rel=1e-12)
        assert abs(jones[o_index, o_index]) == pytest.approx(t_o, rel=1e-12)


def test_waveplate_on_a_cartesian_plane_at_the_central_column():
    """V23 on a grid: a Cartesian plane's central column carries the closed form."""
    space = FreeGrid(400e-6, 16, 400e-6, 16)
    plane = _plane(space)
    medium = CRYSTALS["MgF2"]
    n_o, n_e = (_index(medium.permittivity[i], OMEGA) for i in (0, 2))
    d = 0.5 * LAMBDA / (n_e - n_o)
    psi = math.radians(22.5)
    plate = LinearPlate(medium, d, AIR, "reflectionless", orientation=_in_face(psi))
    out, report = transport(plane, [plate])
    omega = plane.grid.omega
    band = plane.samples[0, 0] != 0
    n_o_w = np.real(medium.permittivity[0].index(omega[band]))
    n_e_w = np.real(medium.permittivity[2].index(omega[band]))
    rot = _rotation2(psi)
    phases = np.stack([n_e_w, n_o_w], -1) * (omega[band] / C * d)[:, None]
    jones = rot @ (np.exp(1j * phases)[..., None] * rot.T)
    diag = report.elements[0].diagnostics
    affine = np.exp(-1j * (diag["phase_removed"] + omega[band] * diag["delay_removed"]))
    expected = jones[:, :, 0] * (plane.samples[0, 0, band] * affine)[:, None]
    assert np.allclose(
        out.samples[0, :, band], expected, rtol=0, atol=1e-10 * np.max(np.abs(expected))
    )


# ------------------------------------------------------------------------- V24


def test_translating_wedge_interferometer():
    """V24: plate A (axis y), plate B (axis x, d_B scanned), plate C (axis along the
    beam, d_C = D - d_B); input at 45 deg. The x-y replica delay against
    (d_A - d_B) delta_eo, its phase against omega0 (delta_gpo - delta_gpe) Delta d_B,
    and the constant arrival of the y replica (o in B and C)."""
    medium = CRYSTALS["quartz"]
    n_o, n_e = _index(QUARTZ_O, OMEGA), _index(QUARTZ_E, OMEGA)
    g_o, g_e = _group_index(QUARTZ_O, OMEGA), _group_index(QUARTZ_E, OMEGA)
    d_a, total = 2e-3, 4e-3
    h = 1e-5 * OMEGA
    omega = OMEGA + np.array([-h, 0.0, h])
    zeros = np.zeros(3)

    def jones(orientation, d):
        eps = medium.permittivity_lab(omega, orientation)
        return plate_transfer(
            omega,
            zeros,
            zeros,
            outside_index=1.0,
            thickness=d,
            rotation=np.eye(3),
            model="reflectionless",
            permittivity=eps,
        ).jones

    along_y, along_x = _in_face(math.pi / 2), _in_face(0.0)
    along_z = _axis_orientation(np.array([0.0, 0.0, 1.0]))
    delays, phases, arrival = [], [], []
    scan = np.linspace(1.5e-3, 2.5e-3, 5)
    for d_b in scan:
        system = jones(along_z, total - d_b) @ jones(along_x, d_b) @ jones(along_y, d_a)
        e_x = system[:, 0, 0]  # x in, x out (diagonal plates)
        e_y = system[:, 1, 1]
        relative = np.unwrap(np.angle(e_y * np.conj(e_x)))
        delays.append((relative[2] - relative[0]) / (2 * h))
        phases.append(relative[1])
        arrival.append(np.diff(np.unwrap(np.angle(e_y)))[0] / h)
    delays, phases = np.array(delays), np.array(phases)
    delta_eo = (g_e - g_o) / C
    # y is e in A and o in B; x is o in A and e in B:
    # tau_y - tau_x = (d_A - d_B) delta_eo.
    assert np.allclose(delays, (d_a - scan) * delta_eo, rtol=1e-6, atol=1e-21)
    # The fringe phase relative to the carrier-times-delay, per unit d_B.
    residual = np.unwrap(phases - OMEGA * delays)
    delta_gpo, delta_gpe = (g_o - n_o) / C, (g_e - n_e) / C
    slope = np.polyfit(scan, residual, 1)[0]
    # The spec's delay is y relative to x and its phase x relative to y: here both
    # are y relative to x, so the phase slope carries the opposite sign.
    assert slope == pytest.approx(-OMEGA * (delta_gpo - delta_gpe), rel=1e-6)
    assert np.ptp(arrival) < 1e-9 * abs(arrival[0])


# ------------------------------------------------------------------------- V22


def _interpolated_ratio(radial_space, radial_out, radial_in, kappa):
    """The radial plate's effective J a per ring, interpolated to Cartesian |kappa|."""
    k_r = np.asarray(radial_space.k_r)
    reference = radial_in[:, 0, :]
    keep = np.abs(reference) > 1e-9 * np.max(np.abs(reference))
    safe = np.where(keep, reference, 1.0)
    ratio = np.where(keep[:, None, :], radial_out / safe[:, None, :], 0.0)
    spline = CubicSpline(k_r, ratio, axis=0)
    return np.where(kappa[:, None, None] <= k_r[-1], spline(kappa), 0.0)


# 3 mm of calcite delays its branches 1.8 ps apart: the time window that holds them
# unwrapped makes these two cases a medium-tier run.
_LONG = pytest.mark.medium
CASES = [
    pytest.param("calcite", 3e-3, 1e-3, "in-face", 0.0, marks=_LONG),
    pytest.param("calcite", 3e-3, 1e-3, "in-face", math.pi / 4, marks=_LONG),
    ("MgF2", 3e-3, 1e-3, "in-face", math.pi / 4),
    ("quartz", 3e-3, 1e-3, "in-face", math.pi / 8),
    ("quartz", 0.2e-3, 1e-3, "oblique", 0.0),
    ("calcite", 0.2e-3, 1e-3, "oblique", 0.0),
]


@pytest.mark.parametrize(("name", "d", "waist", "cut", "psi"), CASES)
def test_radial_approximation_against_the_cartesian_plate(name, d, waist, cut, psi):
    """V22: the radial approximation's field against the exact plate on a Cartesian
    grid; the reported estimate tracks the measured error; the warning above 1e-3."""
    medium = CRYSTALS[name]
    if cut == "in-face":
        orientation = _in_face(psi)
    else:
        orientation = _axis_orientation(np.array([1.0, 0.0, 1.0]))
    span = (780e-9, 820e-9)
    cart = FreeGrid(5 * waist, 64, 5 * waist, 64)
    radial = RadialGrid(5 * waist, 96)
    # The content floor leaves unsolved the samples a window long enough for the
    # differential delay adds, below 1e-20 of the largest: a field error near 1e-10.
    plate = LinearPlate(
        medium,
        d,
        AIR,
        "reflectionless",
        orientation=orientation,
        displacement="window",
        content_floor=1e-20,
    )
    # A window that holds the branches' differential delay unwrapped, from the
    # ordinary and extraordinary group indices (an upper bound for an oblique cut).
    split = abs(
        _group_index(medium.permittivity[0], OMEGA)
        - _group_index(medium.permittivity[2], OMEGA)
    )
    trange = 2 * d * split / C + 400e-15
    plane_c = _plane(cart, waist=waist, fwhm=60e-15, span=span, trange=trange)
    plane_r = _plane(radial, waist=waist, fwhm=60e-15, span=span, trange=trange)
    exact, _ = transport(plane_c, [plate])
    with pytest.warns(RadialPlateWarning) if cut == "oblique" else _no_warning():
        approx, report = transport(plane_r, [plate])
    estimate = report.elements[0].diagnostics["radial_error_estimate"]
    kappa = np.hypot(*_kappa(cart))
    effective = _interpolated_ratio(radial, approx.samples, plane_r.samples, kappa)
    predicted = effective * plane_c.samples[:, :1, :]
    weights = np.abs(plane_c.samples[:, :1, :]) ** 2
    measured = math.sqrt(
        np.sum(np.abs(exact.samples - predicted) ** 2) / np.sum(weights)
    )
    # The estimate is the exact spectral L2 error of the approximation; the
    # measured value adds the Cartesian discretisation and the spline (~1e-7).
    assert measured == pytest.approx(estimate, rel=0.1, abs=2e-7)


def _kappa(space: FreeGrid):
    return (0.0 - np.tile(space.k_x, space.n_y), 0.0 - np.repeat(space.k_y, space.n_x))


class _no_warning:  # noqa: N801 - used as a context manager like pytest.warns
    def __enter__(self):
        import warnings  # noqa: PLC0415

        self._catch = warnings.catch_warnings()
        self._catch.__enter__()
        warnings.simplefilter("error", RadialPlateWarning)
        return self

    def __exit__(self, *args):
        return self._catch.__exit__(*args)


def test_tilted_plate_refused_on_a_radial_plane():
    plane = _plane(RadialGrid(500e-6, 32))
    plate = LinearPlate(
        SpatialMedium(material=BK7), 1e-3, AIR, "reflectionless", tilt=("y", 0.1)
    )
    from solprop.exceptions import CouplingError  # noqa: PLC0415

    with pytest.raises(CouplingError, match="radial"):
        transport(plane, [plate])


def test_fresnel_plate_reports_its_loss():
    """The Fresnel plate's specified loss is the faces' reflection: 1 - T^2 at normal
    incidence, T = 4 n / (1 + n)^2, closing the ledger."""
    space = FreeGrid(400e-6, 16, 400e-6, 16)
    plane = _plane(space)
    glass = SpatialMedium(material=BK7)
    _, report = transport(plane, [LinearPlate(glass, 1e-3, AIR, "fresnel")])
    element = report.elements[0]
    n = _index(BK7, OMEGA)
    t = 4 * n / (1 + n) ** 2
    assert element.energy_out / element.energy_in == pytest.approx(t**2, rel=2e-3)
    assert abs(element.approximation_error) < 1e-4 * element.energy_in


# ------------------------------------------------------------------- the wrap test
#
# The time and space windows are periodic: a branch moved by one period wraps onto
# itself, where the output's edge share sees nothing. The plate warns when more than
# 1e-6 of the energy is delayed by over half the time window, and refuses when the
# displacement it leaves in the field carries the input, unwrapped, out of the space
# window.

PERIOD = _plane(FreeGrid(200e-6, 16, 200e-6, 16)).grid
"""The default plane's envelope grid: a period of 0.51 ps, a window of +-0.2 ps."""
WIDE = (700e-9, 920e-9)


def _period() -> float:
    return float(PERIOD.dt * PERIOD.n_t)


def _wide_plane(space, *, trange=400e-15, polarisation=(1.0, 1.0), waist=40e-6):
    grid = EnvelopeGrid.from_limits(0.1, LAMBDA, WIDE, trange)
    pulse = GaussianPulse(wavelength=LAMBDA, fwhm=30e-15, energy=1e-6)
    beam = SpatialPulse(pulse, waist, jones=polarisation)
    return FieldPlane.from_pulse(
        beam, grid, PlaneGeometry(0.0), space=space, medium=AIR
    )


def _time_centroid(plane: FieldPlane, component: int) -> float:
    """Power centroid in time of one stored component, s, in the plane's frame."""
    internal = spectrum_to_internal(plane.samples, kind=plane.grid.kind)
    field = np.fft.ifft(internal[:, component, :], axis=-1)
    power = np.sum(np.abs(field) ** 2, axis=0)
    return float(power @ np.asarray(plane.grid.t) / power.sum())


def _calcite_period_thickness() -> float:
    """The thickness whose differential delay ``d (n_g,o - n_g,e) / c`` is a period."""
    split = _group_index(CALCITE_O, OMEGA) - _group_index(CALCITE_E, OMEGA)
    return C * _period() / split


def test_a_one_period_differential_delay_warns():
    # Calcite, the axis in the face along x, the input at 45 deg: both branches
    # carry half the energy. The fast (e, x) branch is one period ahead of the slow
    # (o, y) reference, so it wraps onto itself; the output's edge share is zero.
    space = FreeGrid(200e-6, 16, 200e-6, 16)
    d = _calcite_period_thickness()
    plate = LinearPlate(
        CRYSTALS["calcite"], d, AIR, "reflectionless", orientation=_in_face(0.0)
    )
    with pytest.warns(WindowDelayWarning, match="the fast branch"):
        transport(_wide_plane(space), [plate])
    # Linear along x: the e branch alone moves with the removed delay (fast as the
    # reference), and nothing warns (warnings are errors here).
    alone = dataclasses.replace(plate, reference="fast")
    with pytest.warns(WindowDelayWarning, match="the slow branch"):
        transport(_wide_plane(space), [alone])
    transport(_wide_plane(space, polarisation=(1.0, 0.0)), [alone])
    # In a window three periods long the two branches separate by the closed form.
    out, report = transport(_wide_plane(space, trange=3 * _period()), [plate])
    separation = _time_centroid(out, 0) - _time_centroid(out, 1)
    expected = d * (_group_index(CALCITE_E, OMEGA) - _group_index(CALCITE_O, OMEGA)) / C
    # The centroid is the spectrum-weighted group delay: the third-order dispersion
    # over the 30 fs pulse's band moves it from the carrier's (measured 4.2e-5).
    assert separation == pytest.approx(expected, rel=2e-4)
    assert report.elements[0].diagnostics["late_share"] == 0.0


def _delayed_x(plane: FieldPlane, delay: float) -> FieldPlane:
    """Return the plane with its x component delayed by `delay` s."""
    samples = np.array(plane.samples)
    samples[:, 0, :] *= np.exp(1j * np.asarray(plane.grid.omega) * delay)
    return dataclasses.replace(plane, samples=samples)


def test_an_over_correcting_plate_is_applied():
    # Section 4.7: an x pulse left late by an earlier stage, +130 fs in a window of
    # +-200 fs, is moved by calcite's fast (e, x) branch 230 fs ahead of the slow
    # (o, y) reference, past the y pulse to -100 fs. The delay is over half the window,
    # so the plate warns, but it is applied, and lands at the closed form.
    space = FreeGrid(200e-6, 16, 200e-6, 16)
    split = _group_index(CALCITE_O, OMEGA) - _group_index(CALCITE_E, OMEGA)
    d = C * 230e-15 / split
    plate = LinearPlate(
        CRYSTALS["calcite"], d, AIR, "reflectionless", orientation=_in_face(0.0)
    )
    late = _delayed_x(_wide_plane(space), 130e-15)
    assert _time_centroid(late, 0) == pytest.approx(130e-15, rel=1e-9)
    with pytest.warns(WindowDelayWarning, match="the fast branch"):
        out, _ = transport(late, [plate])
    expected = 130e-15 - d * split / C
    # The centroid is the spectrum-weighted group delay (see the one-period case).
    assert _time_centroid(out, 0) - _time_centroid(out, 1) == pytest.approx(
        expected, rel=2e-4
    )
    assert _time_centroid(out, 0) < _time_centroid(out, 1)


def _two_colours(energy: float) -> FieldPlane:
    """An 800 nm pulse of 1 uJ and a 400 nm one of `energy`, both at t = 0."""
    grid = EnvelopeGrid.from_limits(0.1, 800e-9, (350e-9, 1100e-9), 400e-15)
    planes = [
        FieldPlane.from_pulse(
            SpatialPulse(GaussianPulse(wavelength=lam, fwhm=30e-15, energy=e), 40e-6),
            grid,
            PlaneGeometry(0.0),
            space=FreeGrid(200e-6, 8, 200e-6, 8),
            medium=AIR,
        )
        for lam, e in ((800e-9, 1e-6), (400e-9, energy))
    ]
    return dataclasses.replace(
        planes[0], samples=np.asarray(planes[0].samples) + planes[1].samples
    )


@pytest.mark.parametrize("energy", [1e-6, 1e-11])
def test_a_second_colour_delayed_by_a_period_warns(energy):
    # The 400 nm pulse, as strong as the 800 nm one or 1e-5 of it, moves one period
    # (508 fs) in BK7 and wraps back onto it; at the carrier nothing moves.
    plane = _two_colours(energy)
    period = plane.grid.n_t * plane.grid.dt
    apart = (_group_index(BK7, 2 * OMEGA) - _group_index(BK7, OMEGA)) / C
    glass = SpatialMedium(material=BK7)
    plate = LinearPlate(glass, period / apart, AIR, "reflectionless")
    with pytest.warns(WindowDelayWarning, match=r"at 400\.\d nm"):
        transport(plane, [plate])
    # A fifth of it stays inside, and nothing warns.
    thin = dataclasses.replace(plate, thickness=0.2 * plate.thickness)
    _, report = transport(plane, [thin])
    assert report.elements[0].diagnostics["late_share"] < 1e-12


def test_the_delay_is_taken_at_the_beams_own_angle():
    # A 100 fs beam at 0.2 rad inside a nondispersive n = 1.5 plate, referenced to its
    # own delay d n / (c cos 0.2), stays at t = 0; the axis's delay is 1 ps less, a
    # whole 1 ps window. It does not warn (warnings are errors here), nor refuse for
    # its shift d tan(0.2) = 2.0 mm, inside the window's 3 mm.
    index, beta, d = 1.5, 0.2, 9.8334e-3
    space = FreeGrid(3e-3, 6144, 400e-6, 8)
    grid = EnvelopeGrid.from_limits(0.1, LAMBDA, (770e-9, 830e-9), 1e-12)
    pulse = GaussianPulse(wavelength=LAMBDA, fwhm=100e-15, energy=1e-6)
    plane = FieldPlane.from_pulse(
        SpatialPulse(pulse, 100e-6), grid, PlaneGeometry(0.0), space=space, medium=AIR
    )
    # The nearest column to kappa = n k0 sin(0.2), the same for every frequency.
    step = float(np.asarray(space.k_x)[1])
    columns = round(index * K0 * math.sin(beta) / step)
    samples = np.asarray(plane.samples).reshape(8, 6144, -1, grid.n_omega)
    samples = np.roll(samples, -columns, axis=1).reshape(plane.samples.shape)
    beam = dataclasses.replace(plane, samples=samples)
    inside = math.asin(columns * step / (index * K0))
    plate = LinearPlate(
        SpatialMedium(material=index + 0j),
        d,
        AIR,
        "reflectionless",
        reference=d * index / (C * math.cos(inside)),
    )
    _, report = transport(beam, [plate])
    assert report.elements[0].diagnostics["late_share"] < 1e-6
    with pytest.warns(WindowDelayWarning, match="time window"):
        transport(beam, [dataclasses.replace(plate, reference=d * index / C)])


def test_a_weak_background_does_not_warn():
    # A flat background of 1e-8 of the spectral peak on every bin: 3 mm of glass
    # delays its blue end by several windows, but too little energy to warn of.
    plane = _two_colours(1e-30)
    samples = np.array(plane.samples)
    band = np.asarray(plane.grid.active_mask)
    samples[..., band] += 1e-4 * np.max(np.abs(samples), axis=(1, 2), keepdims=True)
    plane = dataclasses.replace(plane, samples=samples)
    # The background fills the window's edge band too: 1.2e-4 of the energy.
    plate = LinearPlate(
        SpatialMedium(material=BK7), 3e-3, AIR, "reflectionless", edge_tolerance=1e-3
    )
    _, report = transport(plane, [plate])
    assert 1e-9 < report.elements[0].diagnostics["late_share"] < 1e-6


def test_a_stated_delay_a_period_from_the_plate_warns():
    # An isotropic plate whose stated reference delay is one period short of its own:
    # the pulse moves one period later and wraps onto itself.
    space = FreeGrid(200e-6, 16, 200e-6, 16)
    glass = SpatialMedium(material=BK7)
    d = 1e-3
    tau = d * _group_index(BK7, OMEGA) / C
    plate = LinearPlate(glass, d, AIR, "reflectionless", reference=tau - _period())
    with pytest.warns(WindowDelayWarning, match="time window"):
        transport(_wide_plane(space, polarisation=(1.0, 0.0)), [plate])
    # Twice the pulse's move and more, so nothing warns.
    wide = _wide_plane(space, trange=3 * _period(), polarisation=(1.0, 0.0))
    out, _ = transport(wide, [plate])
    moved = _time_centroid(out, 0) - _time_centroid(wide, 0)
    # The carrier delay against the spectrum-weighted one, as above (measured
    # 9.3e-5).
    assert moved == pytest.approx(_period(), rel=2e-4)


def _bk7_shift_per_thickness(alpha: float) -> float:
    n = _index(BK7, OMEGA)
    beta = math.asin(math.sin(alpha) / n)
    return math.sin(alpha - beta) / math.cos(beta)


def test_a_one_window_shift_left_in_the_field_is_refused():
    # A tilted BK7 plate under displacement="window" whose lateral displacement
    # d sin(alpha - beta) / cos(beta) is one window period (0.3 mm): the beam
    # wraps onto itself. Held as a shift ("origin") nothing moves in the field.
    alpha = 0.5
    space = FreeGrid(150e-6, 32, 150e-6, 32)
    d = 2 * 150e-6 / _bk7_shift_per_thickness(alpha)
    glass = SpatialMedium(material=BK7)
    plate = LinearPlate(
        glass, d, AIR, "reflectionless", tilt=("y", alpha), displacement="window"
    )
    plane = _wide_plane(space, polarisation=(1.0, 0.0), waist=30e-6)
    with pytest.raises(CouplingError, match=r"moves 1\.000e\+00 of the"):
        transport(plane, [plate])
    held = dataclasses.replace(plate, displacement="origin")
    _, report = transport(plane, [held])
    assert report.elements[0].diagnostics["wrap_share_space"] < 1e-12
    # In a window four times wider the beam's centroid moves by the closed form.
    wide_space = FreeGrid(600e-6, 128, 150e-6, 32)
    wide = _wide_plane(wide_space, polarisation=(1.0, 0.0), waist=30e-6)
    out, _ = transport(wide, [plate])
    shift = _centroid(out, wide_space)[0] - _centroid(wide, wide_space)[0]
    # The lateral colour over the band moves the centroid from the carrier's
    # displacement (measured 3.9e-5).
    assert shift == pytest.approx(d * _bk7_shift_per_thickness(alpha), rel=1e-4)


@pytest.mark.parametrize("kind", ["isotropic", "uniaxial", "biaxial"])
def test_each_waves_motion_is_the_derivative_of_its_phase(kind):
    # The delay d phi / d omega and displacement -d phi / d kappa that the plate takes
    # from each plane wave's group velocity, against central differences of the phase
    # itself, for a tilted dispersive plate at random angles.
    rng = np.random.default_rng(4)
    omega = OMEGA * rng.uniform(0.9, 1.2, 40)
    kx, ky = (omega / C) * rng.uniform(-0.3, 0.3, (2, 40))
    turn = _on_axis(np.array([0.3, 0.5, 0.8]))
    medium, orientation = {
        "isotropic": (SpatialMedium(material=BK7), None),
        "uniaxial": (CRYSTALS["calcite"], turn),
        "biaxial": (BIAXIAL, turn),
    }[kind]
    plate = LinearPlate(
        medium, 1e-3, AIR, "reflectionless", tilt=("y", 0.4), orientation=orientation
    )
    rotation = plate._rotation()

    def solve(w, x, y, group=None):
        n_a = np.real(AIR.index(w))
        return plate._transfer(w, x, y, n_a, plate._inside(w), rotation, group)

    def phase(w, x, y):
        lateral = (x * rotation[0, 2] + y * rotation[1, 2]) * plate.thickness
        return solve(w, x, y).phase - lateral[:, None]

    own = solve(omega, kx, ky, plate._group(omega))
    assert np.all(own.live)
    h, k = 1e-5, OMEGA / C
    delay = (phase(omega * (1 + h), kx, ky) - phase(omega * (1 - h), kx, ky)) / (
        2 * h * omega[:, None]
    )
    # The index models are differenced to one side at the first and last frequency
    # (measured 2.6e-7 there, under 1e-8 elsewhere).
    np.testing.assert_allclose(own.delay, delay, rtol=1e-6)
    for axis, (dx, dy) in enumerate(((h * k, 0.0), (0.0, h * k))):
        ends = phase(omega, kx + dx, ky + dy) - phase(omega, kx - dx, ky - dy)
        np.testing.assert_allclose(
            own.shift[..., axis], -ends / (2 * h * k), atol=1e-7 * plate.thickness
        )


def _crossed(space: FreeGrid, angle: float, trange: float = 400e-15) -> FieldPlane:
    """Two equal beams of 13 um waist crossing at the origin at +-`angle` in air."""
    grid = EnvelopeGrid.from_limits(0.1, LAMBDA, (770e-9, 830e-9), trange)
    pulse = GaussianPulse(wavelength=LAMBDA, fwhm=60e-15, energy=1e-6)
    beam = SpatialPulse(pulse, 13e-6)
    plane = FieldPlane.from_pulse(
        beam, grid, PlaneGeometry(0.0), space=space, medium=AIR
    )
    samples = np.asarray(plane.samples)
    columns = round(K0 * math.sin(angle) / float(np.asarray(space.k_x)[1]))
    cube = samples.reshape(space.n_y, space.n_x, -1, grid.n_omega)
    both = np.roll(cube, columns, axis=1) + np.roll(cube, -columns, axis=1)
    return dataclasses.replace(plane, samples=both.reshape(samples.shape))


def test_crossed_beams_that_wrap_the_window_warn():
    # Two beams at +-0.1526 rad leave an untilted n = 1.5 plate 0.98 mm thick one
    # window period (100 um) either side: each wraps onto the other. Their mean
    # direction is the axis, where nothing moves, and the output's edge is dark.
    plate = LinearPlate(
        SpatialMedium(material=1.5 + 0j), 0.981762e-3, AIR, "reflectionless"
    )
    narrow = FreeGrid(50e-6, 128, 80e-6, 16)
    with pytest.warns(WindowShiftWarning, match="of the energy sideways"):
        _, report = transport(_crossed(narrow, 0.152591), [plate])
    notes = report.elements[0].diagnostics
    assert notes["wrap_share_space"] < 1e-4
    assert notes["edge_share"] < 1e-4
    # In a window four times wider they stay inside, and nothing warns.
    wide = FreeGrid(200e-6, 512, 80e-6, 16)
    _, report = transport(_crossed(wide, 0.152591), [plate])
    assert report.elements[0].diagnostics["far_share"] < 1e-12


def test_crossed_beams_are_each_delayed_at_their_own_angle():
    # The same two beams in a thicker plate, referenced to the axis: each is d n
    # (1 / cos(beta) - 1) / c later, more than half the window, where their mean
    # direction shows no delay at all. In a wider time window nothing warns.
    space = FreeGrid(800e-6, 2048, 200e-6, 32)
    beta = math.asin(math.sin(0.152591) / 1.5)
    d = 3.5e-3
    plate = LinearPlate(SpatialMedium(material=1.5 + 0j), d, AIR, "reflectionless")
    extra = d * 1.5 * (1 / math.cos(beta) - 1) / C  # 91 fs
    with pytest.warns(WindowDelayWarning, match="time window"):
        transport(_crossed(space, 0.152591, 1.6 * extra), [plate])
    _, report = transport(_crossed(space, 0.152591, 6 * extra), [plate])
    assert report.elements[0].diagnostics["late_share"] < 1e-6


# --------------------------------------------------------------- a branch degeneracy
#
# At an optic axis the speed-ordered branches cross. A biaxial plate's conical point,
# K = K_0 + a q +- b |q|, gives each root the centred slope a at any step, though
# neither has a derivative there; the one-sided slopes a +- b reveal it. A uniaxial
# plate on its axis splits quadratically, smoothly.


def _on_axis(axis: np.ndarray, off: float = 0.0) -> CrystalOrientation:
    """The orientation with the principal-frame direction `axis` along the plate
    normal, turned by `off` rad about a perpendicular, so the normal lies `off`
    from it."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.eye(3)[1]
    first = np.cross(helper, axis)
    first /= np.linalg.norm(first)
    turned = math.cos(off) * axis + math.sin(off) * np.cross(axis, first)
    # Rows: the plate axes in the principal frame, so R maps `turned` to z.
    return CrystalOrientation(np.stack([first, np.cross(turned, first), turned]))


BIAXIAL = biaxial_medium(1.5, 1.6, 1.7)


def _biaxial_axis() -> np.ndarray:
    return optic_axes(BIAXIAL.principal_permittivity(np.asarray(OMEGA)))[0]


@pytest.mark.parametrize(
    ("reference", "displacement"),
    [("slow", "origin"), ("fast", "window"), (5e-12, "origin"), (5e-12, "recentre")],
)
def test_a_branch_reference_at_a_conical_point_is_refused(reference, displacement):
    space = FreeGrid(200e-6, 16, 200e-6, 16)
    plate = LinearPlate(
        BIAXIAL,
        1e-3,
        AIR,
        "reflectionless",
        orientation=_on_axis(_biaxial_axis()),
        reference=reference,
        displacement=displacement,
    )
    with pytest.raises(CouplingError, match="branch degeneracy"):
        transport(_wide_plane(space), [plate])


def test_a_stated_delay_in_the_window_is_admitted_at_a_conical_point():
    # No branch is named: the Jones transfer applies as it is. The constant indices
    # put both roots at 1.6 omega / c on the axis, a delay 1.6 d / c. The window
    # holds the internal conical refraction's ring, about 0.125 d / 2 in radius.
    space = FreeGrid(400e-6, 32, 400e-6, 32)
    plate = LinearPlate(
        BIAXIAL,
        1e-3,
        AIR,
        "reflectionless",
        orientation=_on_axis(_biaxial_axis()),
        reference=1.6e-3 / C,
        displacement="window",
    )
    _, report = transport(_wide_plane(space), [plate])
    diag = report.elements[0].diagnostics
    # The cone's half-angle sets the kink: measured 0.125 rad against 1e-3.
    assert diag["branch_kink_shift"] > 0.1
    # No branch has a delay or a displacement there, and the report says so.
    for name in ("group_delay", "round_trip_delay"):
        assert math.isnan(diag[f"{name}_slow"])
    assert math.isnan(diag["displacement_fast_x"])


@pytest.mark.parametrize("off", [1e-3, 1e-2])
def test_a_plate_just_off_a_conical_point_is_admitted(off):
    # 1 mrad off the axis the branches are already smooth on the step's scale: the
    # one-sided slopes differ by h b / off (measured 4.0e-4 rad), under 1e-3.
    space = FreeGrid(200e-6, 16, 200e-6, 16)
    plate = LinearPlate(
        BIAXIAL,
        1e-3,
        AIR,
        "reflectionless",
        orientation=_on_axis(_biaxial_axis(), off),
        displacement="window",
    )
    # x-polarised: whatever its share on each branch, the internal conical
    # refraction (a ring of radius about 0.125 d / 2) stays inside the window.
    _, report = transport(_wide_plane(space, polarisation=(1.0, 0.0)), [plate])
    diag = report.elements[0].diagnostics
    assert diag["branch_kink_shift"] < 1e-3
    assert diag["branch_kink_delay"] < 1e-3


def test_a_uniaxial_plate_on_its_axis_is_admitted_with_no_displacement():
    # A c-cut plate on its optic axis: the branches split quadratically in kappa, so
    # each is smooth and has zero displacement; the one-sided slopes differ by the
    # step's truncation, h d / n (measured 7.1e-6 d).
    space = FreeGrid(200e-6, 16, 200e-6, 16)
    medium = uniaxial_medium(1.6, 1.5)
    plate = LinearPlate(
        medium, 1e-3, AIR, "reflectionless", orientation=_on_axis(np.eye(3)[2])
    )
    _, report = transport(_wide_plane(space, polarisation=(1.0, 0.0)), [plate])
    diag = report.elements[0].diagnostics
    assert diag["branch_kink_shift"] < 1e-4
    for name in ("slow", "fast"):
        for axis in "xy":
            # The centred difference of a symmetric phase: rounding of K d (1e4
            # rad, 1e-12) over the step h k, below 1e-15 m.
            assert abs(diag[f"displacement_{name}_{axis}"]) < 1e-12


# ------------------------------------------------- the solve: threads, range, floor


def _biaxial_plate(**options) -> LinearPlate:
    return LinearPlate(
        biaxial_medium(1.5, 1.6, 1.7),
        1e-4,
        AIR,
        "fresnel",
        orientation=_axis_orientation(np.array([0.3, 0.2, 1.0])),
        **options,
    )


@pytest.mark.parametrize("crystal", ["uniaxial", "biaxial", "radial"])
def test_the_thread_count_does_not_change_the_result(crystal, monkeypatch):
    # The blocks are the same whatever the budget: bit for bit, energies included.
    monkeypatch.setattr("solprop._process.PARALLEL_BYTES", 0)
    monkeypatch.setattr("solprop.coupling.plate._BLOCK", 512)
    space = FreeGrid(200e-6, 16, 200e-6, 16)
    plate = _biaxial_plate()
    if crystal != "biaxial":
        plate = dataclasses.replace(
            plate, medium=CRYSTALS["MgF2"], orientation=_in_face(0.4)
        )
    if crystal == "radial":
        space = RadialGrid(200e-6, 16)
    plane = _plane(space, waist=40e-6)
    results = []
    for threads in ("1", "4"):
        monkeypatch.setenv("SOLPROP_THREADS", threads)
        results.append(transport(plane, [plate]))
    (one, first), (four, second) = results
    np.testing.assert_array_equal(one.samples, four.samples)
    assert first.elements[0].diagnostics == second.elements[0].diagnostics
    assert first.elements[0].energy_out == second.elements[0].energy_out


@pytest.mark.parametrize(
    "space", [FreeGrid(200e-6, 16, 200e-6, 16), RadialGrid(200e-6, 16)]
)
def test_content_outside_the_index_range(space):
    """Section 6.8: dropped and reported below 1e-12 of the peak, refused above."""
    plane = _plane(space, waist=40e-6)
    wavelength = 2 * np.pi * C / np.asarray(plane.grid.omega)
    power = np.sum(np.abs(plane.samples) ** 2, axis=(0, 1))
    edge = wavelength[np.argmax(power)] * 1.02

    def short(model):
        return dataclasses.replace(model, wavelength_range=(2e-7, float(edge)))

    plate = LinearPlate(
        _uniaxial(short(CALCITE_O), short(CALCITE_E)),
        1e-5,
        AIR,
        "reflectionless",
        orientation=_in_face(0.0),
    )
    beyond = wavelength > edge
    assert np.any(beyond & (power > 0))
    samples = np.array(plane.samples)
    peak = np.max(np.abs(samples))
    samples[:, :, beyond] *= 1e-8 * peak / np.max(np.abs(samples[:, :, beyond]))
    weak = dataclasses.replace(plane, samples=samples)
    out, report = transport(weak, [plate])
    assert not np.any(out.samples[:, :, beyond])
    assert report.elements[0].diagnostics["out_of_range_energy"] > 0.0
    full = dataclasses.replace(plate, medium=CRYSTALS["calcite"])
    whole, _ = transport(weak, [full])
    np.testing.assert_array_equal(
        out.samples[:, :, ~beyond], whole.samples[:, :, ~beyond]
    )
    samples[:, :, beyond] *= 1e4
    with pytest.raises(CrystalError, match="outside its model's range"):
        transport(dataclasses.replace(plane, samples=samples), [plate])


def test_a_weak_seed_survives_by_default():
    # A y-polarised copy at 1e-14 of the energy: kept by default, lost to a floor.
    plane = _plane(
        FreeGrid(200e-6, 16, 200e-6, 16), polarisation=(1.0, 1e-7), waist=40e-6
    )
    samples = np.array(plane.samples)
    samples[:, 0, ::2] = 0.0  # the weak seed alone holds every other bin
    plane = dataclasses.replace(plane, samples=samples)
    plate = LinearPlate(
        CRYSTALS["MgF2"], 1e-4, AIR, "reflectionless", orientation=_in_face(0.0)
    )
    kept, _ = transport(plane, [plate])
    before = np.sum(np.abs(samples[:, 1, ::2]) ** 2)
    assert np.sum(np.abs(kept.samples[:, 1, ::2]) ** 2) == pytest.approx(
        before, rel=1e-9
    )
    lost, _ = transport(plane, [dataclasses.replace(plate, content_floor=1e-12)])
    assert not np.any(lost.samples[:, 1, ::2])


# ------------------------------------------------- one matrix per ring (V22)


def _ring(retardance, *, turn=0.0, model="reflectionless", azimuths=128, axis=None):
    """A plate of indices 1.5 and 1.7 solved round one ring, sin(theta) = 0.3.

    The optic axis lies along the beam unless given; `turn` starts the azimuths off x.
    """
    phis = turn + 2 * np.pi * np.arange(azimuths) / azimuths
    common = {
        "uniaxial": np.array([1.5**2, 1.7**2]),
        "optic_axis": np.array([0.0, 0.0, 1.0]) if axis is None else axis,
        "outside_index": 1.0,
        "rotation": np.eye(3),
        "model": model,
    }
    kappa = (0.3 * K0 * np.cos(phis)[:, None], 0.3 * K0 * np.sin(phis)[:, None])
    unit = plate_transfer(np.array([OMEGA]), *kappa, thickness=1e-6, **common)
    split = float(unit.phase[0, 0, 0] - unit.phase[0, 0, 1])
    transfer = plate_transfer(
        np.array([OMEGA]), *kappa, thickness=1e-6 * retardance / split, **common
    )
    arrays = {
        f.name: None if (v := getattr(transfer, f.name)) is None else v[None]
        for f in dataclasses.fields(transfer)
    }
    return dataclasses.replace(transfer, **arrays)


@pytest.mark.parametrize("retardance", [0.05, 1.0, 3.0, math.pi, 4.0])
@pytest.mark.parametrize("azimuths", [16, 128])
def test_a_ring_keeps_its_energy_whatever_the_retardance(retardance, azimuths):
    # The optic axis along the beam: eigenpolarisations radial and azimuthal, so no
    # fixed pair of axes diagonalises the ring. A mean of the diagonal's magnitudes
    # kept 0.405 of the energy at pi.
    ring = _ring(retardance, azimuths=azimuths)
    matrix = _ring_jones(ring)[0, 0]
    np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(2), atol=1e-12)


def test_a_ring_with_the_optic_axis_along_the_beam_has_no_preferred_axis():
    # By symmetry the matrix is a multiple of the identity, wherever the azimuths start;
    # its error is the retardance's own, sin(delta / 2) rms.
    for turn in (0.0, 0.1):
        ring = _ring(0.3, turn=turn)
        matrix = _ring_jones(ring)[0, 0]
        np.testing.assert_allclose(matrix, matrix[0, 0] * np.eye(2), atol=1e-12)


@pytest.mark.parametrize("face", ["reflectionless", "fresnel"])
@pytest.mark.parametrize(
    "space", [FreeGrid(60e-6, 32, 60e-6, 32), RadialGrid(60e-6, 32)]
)
def test_an_oblique_plate_closes_its_account_in_the_vector_flux(face, space):
    # A 12 um beam, 21 mrad, and on the Cartesian grid a plate tilted by 0.5 rad: the
    # energy that leaves is what enters less the faces' reflection, to rounding.
    tilt = None if isinstance(space, RadialGrid) else ("y", 0.5)
    plate = LinearPlate(SpatialMedium(material=1.5 + 0j), 20e-6, AIR, face, tilt=tilt)
    _, report = transport(_plane(space, waist=12e-6), [plate])
    element = report.elements[0]
    assert abs(element.approximation_error) < 1e-12 * element.energy_in
    if face == "fresnel":
        assert element.specified_loss > 0.05 * element.energy_in
    else:
        assert abs(element.specified_loss) < 1e-12 * element.energy_in


def test_a_fresnel_ring_transmits_the_azimuthal_mean_energy():
    axis = np.array([1.0, 0.0, 1.0]) / math.sqrt(2)
    ring = _ring(1.0, model="fresnel", axis=axis)
    matrix = _ring_jones(ring)[0, 0]
    rng = np.random.default_rng(3)
    for _ in range(5):
        field = rng.normal(size=2) + 1j * rng.normal(size=2)
        sent = ring.middle[0, :, 0] @ ring.forward[0, :, 0] @ field
        came = ring.forward[0, :, 0] @ field
        exact = np.sum(np.abs(sent) ** 2) / np.sum(np.abs(came) ** 2)
        kept = np.sum(np.abs(matrix @ field) ** 2) / np.sum(np.abs(field) ** 2)
        assert exact < 0.95
        assert kept == pytest.approx(exact, rel=1e-12)


# ---------------------------------------- the satellite's delay, the other face


@pytest.mark.parametrize(
    ("axis", "expected"),
    [
        # Roots 1.449044 and -1.573558 at Q = 0.5 k (the dispersion equation).
        ((1.0, 0.0, 1.0), 3.022603),
        # An axis in the face: the roots are opposite, twice the forward delay.
        ((1.0, 0.0, 0.0), None),
    ],
)
def test_the_round_trip_uses_the_backward_root(axis, expected):
    d = 0.1e-3
    plate = LinearPlate(
        uniaxial_medium(1.5, 1.7),
        d,
        AIR,
        "reflectionless",
        orientation=_axis_orientation(np.array(axis)),
        tilt=("y", math.asin(0.5)),
    )
    _, report = transport(_plane(FreeGrid(1e-3, 32, 1e-3, 32)), [plate])
    diag = report.elements[0].diagnostics
    # The extraordinary wave, of the larger index, is the slow one.
    forward, there = diag["group_delay_slow"], diag["round_trip_delay_slow"]
    if expected is None:
        assert there == pytest.approx(2 * forward, rel=1e-9)
    else:
        assert there * C / d == pytest.approx(expected, rel=1e-6)
        assert abs(there / (2 * forward) - 1) > 0.03
    assert diag["round_trip_delay_fast"] == pytest.approx(
        2 * diag["group_delay_fast"], rel=1e-9
    )


def _with_steep_wave(space: FreeGrid, angle: float, share: float) -> FieldPlane:
    """A beam along the axis and a copy at `angle` in x-z with `share` of its energy."""
    plane = _plane(space, waist=20e-6)
    samples = np.asarray(plane.samples)
    columns = round(K0 * math.sin(angle) / float(np.asarray(space.k_x)[1]))
    cube = samples.reshape(space.n_y, space.n_x, -1, plane.grid.n_omega)
    both = cube + math.sqrt(share) * np.roll(cube, columns, axis=1)
    return dataclasses.replace(plane, samples=both.reshape(samples.shape))


def test_light_that_meets_the_other_face_is_told_from_evanescent_light():
    # A plate of index 1 turned by 60 deg, so nothing refracts and every root is real.
    # A wave at 40 deg to the axis, on the side away from the normal, has cos(100 deg)
    # along the normal: it travels away from the entrance face.
    space = FreeGrid(100e-6, 512, 100e-6, 16)
    options = {"tilt": ("y", math.radians(60)), "displacement": "origin"}
    plate = LinearPlate(
        SpatialMedium(material=1.0 + 0j), 5e-6, AIR, "reflectionless", **options
    )
    shares = {}
    for sign in (1, -1):
        plane = _with_steep_wave(space, sign * math.radians(40), 1e-6)
        _, report = transport(plane, [plate])
        shares[sign] = report.elements[0].diagnostics["back_facing_share"]
    away = max(shares, key=shares.__getitem__)
    # The oblique copy is p-polarised: its vector flux carries 1 / cos(theta).
    assert shares[away] == pytest.approx(1e-6 / math.cos(math.radians(40)), rel=0.02)
    assert shares[-away] < 1e-12
    with pytest.raises(CouplingError, match="would meet its other face"):
        transport(_with_steep_wave(space, away * math.radians(40), 0.01), [plate])
