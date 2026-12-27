# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Test reflection frames, interfaces, spectral optics, thin screens and refusals."""

import math
from collections.abc import Callable

import numpy as np
import pytest
from optmat.solid.models.registry import default_model
from tests.coupling.sequence_cases import apply_sequence

from solprop.constants import C
from solprop.coupling import FieldPlane, PlaneGeometry, transport
from solprop.coupling.elements import (
    Alignment,
    Aperture,
    FreeSpace,
    Mirror,
    PlanarInterface,
    PolarisationTransform,
    Recentre,
    ScreenCertificate,
    SpatialState,
    SpectralCalibration,
    SpectralTransfer,
    ThinLens,
    TransmissionMask,
    _apply_screen,
    _beam_offset,
    _centroid,
    _delay_crossing,
    _flux,
    _flux_content,
    _inner_bounds,
    _sample_energy,
    _spatial_crossing,
)
from solprop.exceptions import CouplingError
from solprop.grid import EnvelopeGrid, FieldGrid, FreeGrid, LineGrid, RadialGrid
from solprop.optics import (
    Chain,
    ChirpedMirror,
    GratingPair,
    Material,
    TaylorPhase,
    littrow_angle,
)
from solprop.output.records import SavedPlane
from solprop.output.serialisation import serialise
from solprop.physdata import OptmatGlass
from solprop.profiles import Linear
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialFlux, SpatialMedium
from solprop.stats import ApertureSet, StatsSpec, collect

BeamFactory = Callable[..., SpatialState]
EPS = np.finfo(float).eps


def _lab_field(state: SpatialState, column: int, bin_index: int) -> np.ndarray:
    """Return a column's optics-convention field vector in laboratory axes."""
    stored = state.spectrum[column, :, bin_index]
    jones = np.conj(stored)
    if jones.size == 1:
        jones = np.array([jones[0], 0.0])
    return jones[0] * state.frame[0] + jones[1] * state.frame[1]


def _reflection(incident: np.ndarray, outgoing: np.ndarray) -> np.ndarray:
    """Return the improper reflection taking one direction into the other."""
    normal = outgoing - incident
    normal = normal / np.linalg.norm(normal)
    return np.eye(3) - 2 * np.outer(normal, normal)


CONDUCTOR = {"reflectivity_p": 1.0 + 0j, "reflectivity_s": -1.0 + 0j}


@pytest.mark.parametrize("s_sign", [1.0, -1.0])
def test_perfect_mirror_reverses_the_tangential_field_at_normal_incidence(
    beam: BeamFactory, centre: int, s_sign
):
    space = RadialGrid(1e-3, 32)
    state = beam(space, 0.3e-3, jones=(1.0, 0.4 + 0.3j))
    mirror = Mirror(
        **CONDUCTOR, incident=(0, 0, 1), outgoing=(0, 0, -1), s_axis=(0, s_sign, 0)
    )
    result = mirror.apply(state)
    # A perfect conductor cancels the tangential field: E_out = -E_in in the lab.
    np.testing.assert_allclose(
        _lab_field(result.state, 3, centre),
        -_lab_field(state, 3, centre),
        rtol=0,
        atol=8 * EPS * np.max(np.abs(state.spectrum)),
    )
    np.testing.assert_allclose(result.state.frame[2], [0, 0, -1])
    assert np.linalg.det(result.state.frame) == pytest.approx(1.0)
    back = Mirror(
        **CONDUCTOR, incident=(0, 0, -1), outgoing=(0, 0, 1), s_axis=(0, 1, 0)
    )
    twice = back.apply(result.state)
    np.testing.assert_allclose(twice.state.frame, np.eye(3), atol=1e-15)
    np.testing.assert_allclose(
        twice.state.spectrum,
        state.spectrum,
        rtol=0,
        atol=8 * EPS * np.max(np.abs(state.spectrum)),
    )
    assert result.report.specified_loss == pytest.approx(0.0, abs=1e-15 * 1e-6)


def test_dielectric_mirror_reflects_isotropically_at_normal_incidence(
    beam: BeamFactory, centre: int
):
    space = RadialGrid(1e-3, 32)
    state = beam(space, 0.3e-3, jones=(0.6, 0.8j))
    r_s = (1 - 1.5) / (1 + 1.5)
    # With p = s x k on both beams, normal incidence has r_p = -r_s.
    mirror = Mirror(
        -r_s, r_s, incident=(0, 0, 1), outgoing=(0, 0, -1), s_axis=(1, 0, 0)
    )
    result = mirror.apply(state)
    np.testing.assert_allclose(
        _lab_field(result.state, 0, centre),
        r_s * _lab_field(state, 0, centre),
        rtol=1e-14,
    )
    assert result.report.specified_loss == pytest.approx(
        (1 - r_s**2) * result.report.energy_in, rel=1e-12
    )


def test_fold_mirrors_follow_the_physical_reflection(beam: BeamFactory, centre: int):
    space = RadialGrid(1e-3, 32)
    state = beam(space, 0.3e-3, jones=(0.6, 0.8j))
    z, x, y = np.eye(3)[2], np.eye(3)[0], np.eye(3)[1]
    first = Mirror(**CONDUCTOR, incident=z, outgoing=x, s_axis=y).apply(state)
    # A perfect conductor's reflected field is -M E for the reflection M.
    np.testing.assert_allclose(
        _lab_field(first.state, 0, centre),
        -_reflection(z, x) @ _lab_field(state, 0, centre),
        atol=1e-12 * np.max(np.abs(state.spectrum)),
    )
    np.testing.assert_allclose(first.state.frame[2], x, atol=1e-15)
    second = Mirror(**CONDUCTOR, incident=x, outgoing=z, s_axis=y).apply(first.state)
    np.testing.assert_allclose(second.state.frame, np.eye(3), atol=1e-15)
    np.testing.assert_allclose(
        _lab_field(second.state, 0, centre),
        _reflection(x, z) @ _reflection(z, x) @ _lab_field(state, 0, centre),
        atol=1e-12 * np.max(np.abs(state.spectrum)),
    )


def test_mirror_images_a_displaced_cartesian_beam(beam: BeamFactory, centre: int):
    space = FreeGrid(1.5e-3, 32, 1.5e-3, 32)
    shift = 0.2e-3
    state = Alignment(displacement=(shift, 0.0)).apply(beam(space, 0.3e-3)).state
    result = Mirror(
        **CONDUCTOR, incident=(0, 0, 1), outgoing=(0, 0, -1), s_axis=(0, 1, 0)
    ).apply(state)
    samples = np.fft.ifft2(
        result.state.spectrum[:, 0, centre].reshape(space.n_y, space.n_x)
    ).ravel()
    intensity = np.abs(samples) ** 2
    local = np.sum(np.tile(space.x, space.n_y) * intensity) / np.sum(intensity)
    # The outgoing x axis is the lab -x, so the beam sits at -d locally and at the
    # same lab position.
    assert local == pytest.approx(-shift, rel=1e-9)
    np.testing.assert_allclose(result.state.frame[0], [-1, 0, 0], atol=1e-15)


def test_mirror_and_jones_refusals(beam: BeamFactory):
    space = RadialGrid(1e-3, 32)
    state = beam(space, 0.3e-3)
    with pytest.raises(CouplingError, match="perpendicular"):
        Mirror(**CONDUCTOR, incident=(0, 0, 1), outgoing=(0, 0, -1), s_axis=(0, 1, 1))
    with pytest.raises(CouplingError, match="three-vector"):
        Mirror(**CONDUCTOR, incident=(0, 0, 0), outgoing=(0, 0, -1), s_axis=(0, 1, 0))
    with pytest.raises(CouplingError, match="incident direction"):
        Mirror(
            **CONDUCTOR, incident=(1, 0, 0), outgoing=(0, 0, 1), s_axis=(0, 1, 0)
        ).apply(state)
    with pytest.raises(CouplingError, match="changes the propagation"):
        Mirror(
            **CONDUCTOR, incident=(0, 0, 1), outgoing=(0, 0, 1), s_axis=(0, 1, 0)
        ).apply(state)
    with pytest.raises(CouplingError, match="singular values"):
        Mirror(
            1.2, 1.0, incident=(0, 0, 1), outgoing=(0, 0, -1), s_axis=(0, 1, 0)
        ).apply(state)
    with pytest.raises(CouplingError, match="singular values"):
        PolarisationTransform(np.array([[1.0, 1.0], [0.0, 1.0]])).apply(state)
    with pytest.raises(CouplingError, match="2x2"):
        PolarisationTransform(np.eye(3)).apply(state)
    cartesian = FreeGrid(1e-3, 16, 1e-3, 16)
    with pytest.raises(CouplingError, match="oblique"):
        Mirror(
            **CONDUCTOR,
            incident=(0, 0, 1),
            outgoing=(0, 0, -1),
            s_axis=(1, 1, 0),
        ).apply(beam(cartesian, 0.3e-3))
    odd = FreeGrid(1e-3, 15, 1e-3, 16)
    with pytest.raises(CouplingError, match="odd sample count"):
        Mirror(
            **CONDUCTOR, incident=(0, 0, 1), outgoing=(0, 0, -1), s_axis=(0, 1, 0)
        ).apply(beam(odd, 0.3e-3))


def test_polarisation_transform_promotes_a_scalar_state_and_keeps_energy(
    beam: BeamFactory, centre: int
):
    space = RadialGrid(1e-3, 32)
    state = beam(space, 0.3e-3)
    quarter = np.array([[1.0, 0.0], [0.0, 1j]])
    kept = PolarisationTransform(quarter).apply(state)
    assert kept.state.n_pol == 1
    rotation = np.array(
        [[math.cos(0.3), -math.sin(0.3)], [math.sin(0.3), math.cos(0.3)]]
    )
    rotated = PolarisationTransform(rotation).apply(state)
    assert rotated.state.n_pol == 2
    field = _lab_field(rotated.state, 0, centre)
    original = _lab_field(state, 0, centre)
    np.testing.assert_allclose(field[:2], rotation @ original[:2], rtol=1e-14)
    report = rotated.report
    assert abs(report.specified_loss) <= 1e-14 * report.energy_in
    assert abs(report.approximation_error) <= 1e-14 * report.energy_in
    polariser = PolarisationTransform(np.diag([math.sqrt(0.3), 0.0])).apply(state)
    assert polariser.report.energy_out == pytest.approx(
        0.3 * polariser.report.energy_in, rel=1e-12
    )


def test_fresnel_interface_conserves_energy_and_tracks_the_medium(
    beam: BeamFactory, grid: EnvelopeGrid, air: SpatialMedium
):
    glass = SpatialMedium(1.5)
    space = RadialGrid(4e-3, 64)
    state = beam(space, 1e-3)
    interface = PlanarInterface(air, glass)
    result = interface.apply(state)
    report = result.report
    reflectance, transmittance = 0.04, 1.5 * (2 / 2.5) ** 2
    assert reflectance + transmittance == pytest.approx(1.0, abs=4 * EPS)
    assert report.diagnostics["fresnel_defect"] <= 4 * EPS
    assert report.specified_loss == pytest.approx(
        reflectance * report.energy_in, rel=1e-12
    )
    # A 1 mm beam's obliquity theta^2 ~ 6e-8 is all that departs from R + T = 1.
    assert report.energy_out == pytest.approx(
        transmittance * report.energy_in, rel=1e-7
    )
    assert abs(report.approximation_error) <= 1e-7 * report.energy_in
    assert result.state.medium is glass
    with pytest.raises(CouplingError, match="applied once"):
        interface.apply(result.state)
    with pytest.raises(CouplingError, match="PlanarInterface"):
        FreeSpace(0.1, air).apply(result.state)
    FreeSpace(0.1, glass).apply(result.state)
    with pytest.raises(CouplingError, match="real indices"):
        PlanarInterface(air, SpatialMedium(1.5 + 0.01j)).apply(state)
    assert grid.n_omega > 0


def test_the_interface_takes_a_glass_that_absorbs_only_where_there_is_no_light():
    # optmat's fused silica has Im n / Re n up to 4e-4 at the edges of this band, and
    # nothing at the pulse: the face is that of its real index.
    glass = SpatialMedium(OptmatGlass.from_model(default_model("SiO2")))
    grid = EnvelopeGrid.from_limits(1e-3, 800e-9, (500e-9, 1.4e-6), 2e-13)
    index = glass.index(grid.omega[grid.active_mask & (grid.omega > 0)])
    assert 1e-4 < np.max(np.abs(index.imag) / index.real) < 1e-3
    beam = SpatialPulse(
        GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6), 2e-4
    )
    plane = FieldPlane.from_pulse(
        beam, grid, PlaneGeometry(0.0), space=RadialGrid(1.2e-3, 64), medium=glass
    )
    out, _ = transport(plane, [PlanarInterface(glass, SpatialMedium())])
    n = float(glass.index(np.array([2 * np.pi * C / 800e-9]))[0].real)
    # The index changes by about 1e-3 across the pulse's band.
    assert out.energy() == pytest.approx(
        4 * n / (1 + n) ** 2 * plane.energy(), rel=1e-4
    )


def test_spectral_transfer_attenuates_by_its_squared_modulus(
    beam: BeamFactory, grid: EnvelopeGrid
):
    space = RadialGrid(1e-3, 32)
    state = beam(space, 0.3e-3)
    lossy = Material("SiO2", 0.02, 800e-9, loss=True)
    result = SpectralTransfer(lossy).apply(state)
    band = grid.active_mask & (grid.omega > 0)
    factor = np.abs(lossy(grid.omega[band])) ** 2
    report = result.report
    np.testing.assert_allclose(
        report.spectrum_out[band], factor * report.spectrum_in[band], rtol=1e-12
    )
    # Silica absorbs too little over 2 cm at 800 nm for the energies to differ by more
    # than their rounding, so the loss is held at the rounding of energy_in.
    assert report.specified_loss == pytest.approx(
        report.energy_in - report.energy_out,
        rel=1e-12,
        abs=16 * EPS * report.energy_in,
    )
    assert report.calibration[0].removes_delay is True
    assert report.calibration[0].removes_phase is False


def test_phase_only_transfer_is_invariant_and_efficiency_is_per_frequency(
    beam: BeamFactory, grid: EnvelopeGrid
):
    space = RadialGrid(1e-3, 32)
    gdd = TaylorPhase((0.0, 0.0, 500e-30), 800e-9)
    narrow = beam(space, 0.3e-3, fwhm=60e-15)
    broad = beam(space, 0.3e-3, fwhm=15e-15, wavelength=790e-9)
    invariant = SpectralTransfer(gdd).apply(narrow).report
    assert invariant.energy_out == pytest.approx(invariant.energy_in, rel=1e-14)
    assert invariant.specified_loss == pytest.approx(0.0, abs=1e-14 * 1e-6)

    def efficiency(omega: np.ndarray) -> np.ndarray:
        return 0.5 + 0.4 * np.tanh((omega - 2.355e15) / 5e13)

    band = grid.active_mask & (grid.omega > 0)
    ratios = []
    for plane in (narrow, broad):
        report = (
            SpectralTransfer(gdd, efficiency=efficiency, predict_loss=True)
            .apply(plane)
            .report
        )
        np.testing.assert_allclose(
            report.spectrum_out[band],
            efficiency(grid.omega[band]) * report.spectrum_in[band],
            rtol=1e-12,
        )
        ratios.append(report.energy_out / report.energy_in)
    # The broadband efficiency depends on the spectrum it is applied to.
    assert abs(ratios[0] - ratios[1]) > 1e-2


def test_spectral_transfer_refusals_and_records(beam: BeamFactory, grid: EnvelopeGrid):
    space = RadialGrid(1e-3, 32)
    state = beam(space, 0.3e-3)
    gdd = TaylorPhase((0.0, 0.0, 500e-30), 800e-9)
    with pytest.raises(CouplingError, match="explicit efficiency"):
        SpectralTransfer(gdd, predict_loss=True).apply(state)
    with pytest.raises(CouplingError, match="twice"):
        SpectralTransfer(Material("SiO2", 1e-3, loss=True), efficiency=0.9).apply(state)
    with pytest.raises(CouplingError, match=r"\[0, 1\]"):
        SpectralTransfer(gdd, efficiency=1.2).apply(state)
    with pytest.raises(CouplingError, match="calibration"):
        apply_sequence(state, [lambda omega: np.ones_like(omega, dtype=complex)])
    record = SpectralCalibration(True, True, 800e-9, "measured compressor")
    custom = SpectralTransfer(
        lambda omega: np.exp(1j * 1e-30 * (omega - 2.35e15) ** 2), calibration=record
    ).apply(state)
    assert custom.report.calibration == (record,)
    inverse = SpectralTransfer(ChirpedMirror.lookup("PC70").bounces(-2)).apply(state)
    assert inverse.report.reconstruction
    assert inverse.report.calibration[0].removes_phase is True
    negative = SpectralTransfer(Material("SiO2", -1e-3, 800e-9)).apply(state)
    assert negative.report.reconstruction
    chained = SpectralTransfer(Chain((gdd, Material("SiO2", -1e-3)))).apply(state)
    assert chained.report.reconstruction
    assert chained.report.calibration[1].removes_delay is False
    grating = GratingPair(
        600e3,
        0.01,
        littrow_angle(600e3, 800e-9),
        800e-9,
        band=(790e-9, 810e-9),
    )
    selected = SpectralTransfer(grating).apply(state).report
    band = grid.active_mask & (grid.omega > 0)
    wavelength = 2 * math.pi * C / grid.omega[band]
    outside = (wavelength < 790e-9) | (wavelength > 810e-9)
    assert selected.removed == pytest.approx(
        float(np.sum(selected.spectrum_in[band][outside])), rel=1e-12
    )
    assert selected.calibration[0].removes_phase is True
    assert abs(selected.approximation_error) <= 1e-14 * selected.energy_in


def test_thin_screens_stay_inside_their_certificates(beam: BeamFactory):
    space = RadialGrid(4e-3, 256)
    state = beam(space, 1e-3)
    lens = ThinLens(0.5, model_error=1e-3).apply(state)
    certificate = lens.report.certificate
    assert certificate is not None
    # A phase screen keeps U_0; its axial-energy change stays inside the defects.
    assert lens.report.specified_loss == 0.0
    assert abs(lens.report.approximation_error) <= (
        certificate.defect_in + certificate.defect_out
    )
    aperture = Aperture(1e-3, model_error=1e-2, edge=0.1e-3, kind="tanh").apply(state)
    certificate = aperture.report.certificate
    assert certificate is not None
    assert aperture.report.specified_loss > 0
    # L0 minus the axial decrement is bounded by the same defects (SEP 31 4.6).
    assert abs(aperture.report.approximation_error) <= (
        certificate.defect_in + certificate.defect_out
    )
    chromatic = ThinLens(lambda omega: 0.5 * (omega / 2.35e15) ** 2, model_error=1e-3)
    assert chromatic.apply(state).report.element == "ThinLens(chromatic f)"


def test_thin_screen_refusals(beam: BeamFactory, grid: EnvelopeGrid):
    space = RadialGrid(4e-3, 256)
    state = beam(space, 1e-3)
    with pytest.raises(CouplingError, match="model_error"):
        ThinLens(0.5, model_error=1e-7).apply(state)
    with pytest.raises(CouplingError, match=r"\(0, 1\)"):
        ThinLens(0.5, model_error=0.0).apply(state)
    with pytest.raises(CouplingError, match="Nyquist"):
        ThinLens(5e-3, model_error=0.5).apply(state)
    with pytest.raises(CouplingError, match="nonzero focal"):
        ThinLens(0.0, model_error=1e-3).apply(state)
    with pytest.raises(CouplingError, match="passive"):
        TransmissionMask(np.full(space.n_r, 1.1), model_error=1e-3).apply(state)
    with pytest.raises(CouplingError, match="unit modulus"):
        TransmissionMask(
            np.full(space.n_r, 0.5), model_error=1e-3, phase_only=True
        ).apply(state)
    with pytest.raises(CouplingError, match="n_nodes"):
        TransmissionMask(np.ones(3), model_error=1e-3).apply(state)
    with pytest.raises(CouplingError, match="broadcast"):
        TransmissionMask(lambda x, y, omega: np.ones(3), model_error=1e-3).apply(
            state.with_spectrum(state.spectrum, space=space)
        )


def test_radial_grids_refuse_symmetry_breaking(beam: BeamFactory):
    space = RadialGrid(4e-3, 64)
    state = beam(space, 1e-3)
    with pytest.raises(CouplingError, match="azimuth"):
        TransmissionMask(
            lambda x, y, omega: np.exp(-((x / 2e-3) ** 2))[:, None] + 0 * omega,
            model_error=1e-2,
        ).apply(state)
    symmetric = TransmissionMask(
        lambda x, y, omega: np.exp(-((x**2 + y**2) / 4e-6))[:, None] + 0 * omega,
        model_error=1e-2,
    ).apply(state)
    assert symmetric.report.specified_loss > 0
    with pytest.raises(CouplingError, match="off-axis"):
        Aperture(1e-3, model_error=1e-2, centre=(1e-4, 0.0)).apply(state)
    with pytest.raises(CouplingError, match="cylindrical symmetry"):
        Alignment(displacement=(1e-4, 0.0)).apply(state)
    with pytest.raises(CouplingError, match="cylindrical symmetry"):
        Alignment(tilt=(1e-3, 0.0), model_error=1e-3).apply(state)
    assert Alignment().apply(state).report.element == "Alignment(none)"


def test_cartesian_masks_and_alignment_refusals(beam: BeamFactory):
    space = FreeGrid(1.5e-3, 32, 1.5e-3, 32)
    state = beam(space, 0.3e-3)
    offset = Aperture(
        0.3e-3, model_error=0.05, edge=50e-6, kind="rcos", centre=(0.1e-3, 0.0)
    ).apply(state)
    assert offset.report.specified_loss > 0
    phase = TransmissionMask(
        lambda x, y, omega: np.exp(1j * 1e3 * x)[:, None] + 0 * omega,
        model_error=1e-3,
        phase_only=True,
    ).apply(state)
    assert phase.report.specified_loss == 0.0
    with pytest.raises(CouplingError, match="tilt"):
        Alignment(tilt=(1e-3, 0.0)).apply(state)
    with pytest.raises(CouplingError, match="finite"):
        Alignment(tilt=(2.0, 0.0), model_error=1e-3).apply(state)


def test_state_validation(grid: EnvelopeGrid, air: SpatialMedium, beam: BeamFactory):
    space = RadialGrid(1e-3, 16)
    zero = np.zeros((16, 1, grid.n_omega), complex)
    # A line is a field plane per metre of y (SEP 62 line-grid transport).
    line = SpatialState(grid, LineGrid(1e-3, 16), zero, air).space
    assert isinstance(line, LineGrid) and line.n_y == 1
    with pytest.raises(CouplingError, match="shape"):
        SpatialState(grid, space, np.zeros((15, 1, grid.n_omega), complex), air)
    outside = zero.copy()
    outside[0, 0, np.flatnonzero(~grid.active_mask)[0]] = 1.0
    with pytest.raises(CouplingError, match="outside the active band"):
        SpatialState(grid, space, outside, air)
    taper = SpatialMedium("Ar", Linear(1.0, 2.0, 0.1))
    with pytest.raises(CouplingError, match="homogeneous"):
        SpatialState(grid, space, zero, taper)
    with pytest.raises(CouplingError, match="right-handed"):
        SpatialState(grid, space, zero, air, np.diag([1.0, 1.0, -1.0]))
    state = beam(space, 0.3e-3)
    assert not state.spectrum.flags.writeable
    assert not state.frame.flags.writeable
    with pytest.raises(CouplingError, match="neither"):
        apply_sequence(state, [3])


def test_nonfinite_and_out_of_range_inputs_are_refused(
    beam: BeamFactory, grid: EnvelopeGrid, air: SpatialMedium
):
    space = RadialGrid(1e-3, 32)
    state = beam(space, 0.3e-3)
    with pytest.raises(CouplingError, match="finite on every band"):
        ThinLens(lambda omega: np.full(omega.shape, np.nan), model_error=1e-3).apply(
            state
        )
    with pytest.raises(CouplingError, match="transmission must be finite"):
        TransmissionMask(np.full(space.n_r, np.nan), model_error=1e-3).apply(state)
    with pytest.raises(CouplingError, match="finite"):
        PolarisationTransform(np.full((2, 2), np.inf)).apply(state)
    record = SpectralCalibration(None, None, None)
    with pytest.raises(CouplingError, match=r"\|H\| <= 1"):
        SpectralTransfer(
            lambda omega: np.full(omega.shape, 2.0 + 0j), calibration=(record,)
        ).apply(state)
    unknown_member = Chain((lambda omega: np.ones(omega.shape, complex),))
    declared = SpectralTransfer(unknown_member, calibration=record).apply(state)
    assert declared.report.energy_out == pytest.approx(
        declared.report.energy_in, rel=1e-14
    )
    with pytest.raises(CouplingError, match="known optics element"):
        SpectralTransfer(Chain((lambda omega: np.ones(omega.shape, complex),))).apply(
            state
        )
    with pytest.raises(CouplingError, match="finite"):
        FreeSpace(math.inf, air).apply(state)
    unknown = FreeSpace(0.1, air)
    object.__setattr__(unknown, "output_method", "spherical")
    with pytest.raises(CouplingError, match="output_method"):
        unknown.apply(state)
    with pytest.raises(CouplingError, match="frame_phase must be finite"):
        FreeSpace(0.1, air, frame_phase=math.nan).apply(state)
    with pytest.raises(CouplingError, match="frame_delay must be finite"):
        FreeSpace(0.1, air, frame_delay=math.inf).apply(state)
    unknown = FreeSpace(0.1, air)
    object.__setattr__(unknown, "beyond_window", "clip")
    with pytest.raises(CouplingError, match="beyond_window"):
        unknown.apply(state)
    samples = np.ones((space.n_r, int(np.sum(grid.active_mask & (grid.omega > 0)))))
    sampled = TransmissionMask(0.5 * samples, model_error=1e-3).apply(state)
    assert sampled.report.energy_out == pytest.approx(
        0.25 * sampled.report.energy_in, rel=1e-10
    )


def test_a_field_with_no_forward_flux_cannot_be_certified(
    grid: EnvelopeGrid, air: SpatialMedium
):
    space = RadialGrid(10e-6, 64)
    band = grid.active_mask & (grid.omega > 0)
    spectrum = np.zeros((space.n_r, 1, grid.n_omega), complex)
    # Every column beyond the largest band wave number is nonpropagating.
    beyond = space.k_r > 1.1 * np.max(grid.omega[band]) / C
    spectrum[beyond, 0, :] = band
    state = SpatialState(grid, space, spectrum, air)
    with pytest.raises(CouplingError, match="no forward flux"):
        ThinLens(1.0, model_error=1e-3).apply(state)


MASK_NODES = 64
"""Nodes per axis of the mask plane in the offline comparison."""

MASK_SPACING = 40e-6
"""The node spacing of that plane, m."""

MASK_WAIST = 3e-4
"""The 1/e^2 intensity radius of its Gaussian, m."""

MASK_DISTANCE = 0.25
"""The distance the statistic's map uses, m."""


def _statistic_share(apertures, grid, centre):
    """Return an aperture's share of a far-field statistic's beam at one bin.

    A spectrum on the columns whose images land on the mask plane's nodes at that bin,
    with the amplitude the mask-plane Gaussian has there; the bin stands alone, since
    the map is chromatic.
    """
    scale = MASK_DISTANCE * C / grid.omega[centre]
    half_span = np.pi * scale / MASK_SPACING
    columns = FreeGrid(
        half_span, MASK_NODES, half_span, MASK_NODES, collar_fraction=0.0
    )
    kappa_x = -np.tile(columns.k_x, columns.n_y)
    kappa_y = -np.repeat(columns.k_y, columns.n_x)
    field = np.zeros((columns.n_columns, 1, grid.n_omega), dtype=complex)
    field[:, 0, centre] = np.exp(
        -(((scale * kappa_x) ** 2 + (scale * kappa_y) ** 2) / MASK_WAIST**2)
    )
    spec = StatsSpec(names=("aperture_spectrum", "beam_spectrum"), apertures=apertures)
    flux = SpatialFlux.resolve(grid, columns, SpatialMedium())
    values = collect(spec, grid, SavedPlane(z=0.0, field=field), flux=flux)
    return values["aperture_spectrum"][0, centre] / values["beam_spectrum"][centre]


@pytest.mark.parametrize(
    "case",
    [
        ("half_plane_x_ge", None, (1.1e-4, 0.0), {}),
        ("half_plane_x_lt", None, (1.1e-4, 0.0), {}),
        ("half_plane_y_ge", None, (0.0, -9e-5), {}),
        ("half_plane_y_lt", None, (0.0, -9e-5), {}),
        ("half_plane_x_ge", None, (1.1e-4, 0.0), {"edge": 6e-5, "kind": "tanh"}),
        ("rectangle", (5.1e-4, 3.1e-4), (5e-5, 0.0), {}),
        ("rectangle", (5.1e-4, 3.1e-4), (5e-5, 0.0), {"edge": 6e-5, "kind": "rcos"}),
        (
            "rectangle",
            (5.1e-4, 3.1e-4),
            (5e-5, 0.0),
            {"edge": 2e-5, "kind": "tanh", "weighting": "quadrature"},
        ),
        ("ellipse", (5.1e-4, 3.1e-4), (5e-5, 0.0), {}),
        ("ellipse", (5.1e-4, 3.1e-4), (5e-5, 0.0), {"edge": 6e-5, "kind": "rcos"}),
    ],
)
def test_the_offline_aperture_agrees_with_the_statistic(
    beam: BeamFactory, grid: EnvelopeGrid, centre: int, case
):
    # An offline mask in the plane, and the far-field statistic of the columns whose
    # images land on that plane's nodes. Both sum W^p over one lattice with Gaussian
    # weights. Their assumptions meet where the obliquity is one: each measure's axial
    # flux departs from the plain sum by at most theta^2 / 2, with theta = pi c /
    # (omega dx) on the mask's grid: 4.9e-5 here. The edges sit between the nodes, so
    # the two lattices' rounding cannot move a hard decision.
    shape, extent, at, options = case
    half_span = MASK_NODES * MASK_SPACING / 2
    space = FreeGrid(half_span, MASK_NODES, half_span, MASK_NODES, collar_fraction=0.0)
    state = beam(space, MASK_WAIST)
    report = (
        Aperture(0.0, model_error=0.9, centre=at, shape=shape, extent=extent, **options)
        .apply(state)
        .report
    )
    offline = report.spectrum_out[centre] / report.spectrum_in[centre]
    edge = options.get("edge")
    statistic = _statistic_share(
        ApertureSet(
            centres=[list(at)],
            diameters=[0.0],
            distances=[MASK_DISTANCE],
            shapes=(shape,),
            extents=None if extent is None else [list(extent)],
            edges=None if edge is None else [edge],
            profile=options.get("kind", "hard"),
            weighting=options.get("weighting", "amplitude"),
        ),
        grid,
        centre,
    )
    assert 0.0 < statistic < 1.0
    assert offline == pytest.approx(statistic, abs=1e-4)


@pytest.mark.parametrize(
    ("space", "options", "message"),
    [
        (RadialGrid(4e-3, 64), {"shape": "half_plane_x_ge"}, "cylindrical symmetry"),
        (
            RadialGrid(4e-3, 64),
            {"shape": "rectangle", "extent": (1e-3, 1e-3)},
            "cylindrical symmetry",
        ),
        (
            FreeGrid(4e-3, 32, 4e-3, 32),
            {"radius": 1e-3, "shape": "half_plane_x_ge"},
            "radius",
        ),
        (FreeGrid(4e-3, 32, 4e-3, 32), {"shape": "rectangle"}, "positive full widths"),
        (
            FreeGrid(4e-3, 32, 4e-3, 32),
            {"shape": "ellipse", "extent": (1e-3, 0.0)},
            "positive full widths",
        ),
        (
            FreeGrid(4e-3, 32, 4e-3, 32),
            {"shape": "half_plane_x_ge", "extent": (1e-3, 1e-3)},
            "needs no extent",
        ),
        (
            FreeGrid(4e-3, 32, 4e-3, 32),
            {"shape": "half_plane_x_lt", "centre": (0.0, 1e-3)},
            "other centre must be zero",
        ),
        (
            FreeGrid(4e-3, 32, 4e-3, 32),
            {"radius": 1e-3, "extent": (1e-3, 1e-3)},
            "a circle has a radius",
        ),
        (
            FreeGrid(4e-3, 32, 4e-3, 32),
            {"shape": "half_plane_x_lt", "centre": (float("nan"), 0.0)},
            "centre must be finite",
        ),
        (
            FreeGrid(4e-3, 32, 4e-3, 32),
            {"radius": 1e-3, "centre": (float("inf"), 0.0)},
            "centre must be finite",
        ),
        (
            FreeGrid(4e-3, 32, 4e-3, 32),
            {"shape": "ellipse", "extent": (float("nan"), 1e-3)},
            "positive full widths",
        ),
    ],
)
def test_a_shaped_aperture_refuses_by_name(beam: BeamFactory, space, options, message):
    state = beam(space, 5e-4)
    arguments = {"radius": 0.0, "model_error": 0.9, **options}
    with pytest.raises(CouplingError, match=message):
        Aperture(**arguments).apply(state)


def test_a_half_plane_refuses_a_supergauss_edge_offline(beam: BeamFactory):
    state = beam(FreeGrid(4e-3, 32, 4e-3, 32), 5e-4)
    with pytest.raises(CouplingError, match="a half-plane has none"):
        Aperture(
            0.0, model_error=0.9, edge=4.0, kind="supergauss", shape="half_plane_x_ge"
        ).apply(state)


def test_naming_the_default_circle_records_nothing_new():
    named = Aperture(1e-3, model_error=0.1, shape="circle")
    assert named.shape is None
    assert serialise(named) == serialise(Aperture(1e-3, model_error=0.1))


def test_a_translation_counts_content_across_a_corner_once():
    # One node near the +x, +y corner of the window less its edge band, moved past
    # both boundaries at once: its content counts once, not twice. A second node
    # moved past x alone, and a third that stays inside, complete the account.
    space = FreeGrid(radius_x=1e-3, n_x=32, radius_y=1e-3, n_y=32)
    (low_x, high_x), (low_y, high_y) = _inner_bounds(space)
    x, y = np.tile(space.x, space.n_y), np.repeat(space.y, space.n_x)
    corner = np.argmin(np.hypot(x - high_x, y - high_y))
    side = np.argmin(np.hypot(x - high_x, y))
    centre = np.argmin(np.hypot(x, y))
    content = np.zeros(space.n_x * space.n_y)
    content[[corner, side, centre]] = (1.0, 2.0, 5.0)
    move = (0.3 * (high_x - low_x), 0.3 * (high_y - low_y))
    crossing, before, _ = _spatial_crossing(content[None], space, [move])
    # Exact: a sum of three of the eight units, divided by the total.
    assert crossing == pytest.approx(3.0 / 8.0, rel=1e-15)
    assert before == 0.0
    # Two parts moved apart: only the part moved out counts.
    parts = np.stack([content, content])
    crossing, _, _ = _spatial_crossing(parts, space, [move, (0.0, 0.0)])
    assert crossing == pytest.approx(3.0 / 16.0, rel=1e-15)


def _shares_at(axis, positions, shares):
    """Put each share of the energy on the axis node nearest its position."""
    content = np.zeros(np.size(axis))
    for at, share in zip(positions, shares, strict=True):
        content[np.argmin(np.abs(np.asarray(axis) - at))] += share
    return content


@pytest.mark.parametrize("right", [0.01, 5e-5, 0.0])
def test_light_leaving_the_edge_band_does_not_hide_light_that_wraps(right):
    # On a period of 2.4 mm, a move of +0.48 mm takes 2 % out of the left edge band and
    # `right` from +0.94 mm past the edge at +1.2 mm, to -0.98 mm. The share outside the
    # usable window falls, so only the share past the edge itself shows the wrap.
    space = LineGrid(1.2e-3, 240)
    content = _shares_at(space.x, (-1.14e-3, 0.0, 0.94e-3), (0.02, 0.98 - right, right))
    crossing, before, wrapped = _spatial_crossing(
        content[None], space, [(0.48e-3, 0.0)]
    )
    assert before == pytest.approx(0.02, rel=1e-12)
    assert crossing == pytest.approx(right, rel=1e-12, abs=1e-15)
    assert wrapped == pytest.approx(right, rel=1e-12, abs=1e-15)


def test_a_delay_counts_what_passes_the_period_apart_from_the_collar():
    grid = FieldGrid.from_limits(1e-3, 800e-9, (650e-9, 1.0e-6), 0.9e-12)
    t = np.asarray(grid.t)
    first, last = float(t[0]), float(t[-1])
    span = last - first
    power = _shares_at(
        t, (first + 0.02 * span, 0.0, last - 0.1 * span), (0.02, 0.97, 0.01)
    )
    crossing, before, wrapped = _delay_crossing(power[None], grid, [0.2 * span])
    assert before >= 0.02
    assert crossing == pytest.approx(0.01, rel=1e-12)
    assert wrapped == pytest.approx(0.01, rel=1e-12)
    # Nothing moved, nothing wraps, whatever the edge holds.
    assert _delay_crossing(power[None], grid, [0.0])[2] == 0.0


# --------------------------------------- SEP 62 section 4.2: V27 and V28


def _one_bin(space, grid, field, medium=None) -> SpatialState:
    """Return a state with `field`, (n_columns, 2), on the carrier's bin."""
    spectrum = np.zeros((space.n_columns, 2, grid.n_omega), complex)
    spectrum[:, :, int(np.argmin(np.abs(grid.omega - grid.omega0)))] = field
    medium = SpatialMedium() if medium is None else medium
    return SpatialState(grid, space, spectrum, medium)


def _wave_number(grid) -> float:
    return float(grid.omega[int(np.argmin(np.abs(grid.omega - grid.omega0)))]) / C


def _grating_case(grid, polarisation, *, depth=0.02, cosine=0.05, width=600e-6):
    """A beam on a line and a phase grating that scatters it to `cosine`."""
    space = LineGrid(1.2e-3, 2**13)
    k = _wave_number(grid)
    beam = np.exp(-((np.asarray(space.x) / width) ** 2))
    state = _one_bin(space, grid, np.fft.fft(beam)[:, None] * np.asarray(polarisation))

    band = int(np.count_nonzero(grid.active_mask & (grid.omega > 0)))
    phase = depth * np.cos(math.sqrt(1 - cosine**2) * k * np.asarray(space.x))
    return state, np.exp(1j * phase)[:, None] * np.ones(band)


def _screened(state, screen, model_error):
    """Apply a phase screen; `TransmissionMask` takes no line plane."""
    return _apply_screen(
        state, screen, element="grating", model_error=model_error, phase_only=True
    )


def test_a_grating_that_scatters_p_light_to_grazing_is_refused(grid: EnvelopeGrid):
    # V27: 2e-4 of the beam at cos(theta) = 0.05. An s wave there loses nearly all its
    # flux, 2e-4 of the beam's; a p wave's grows by 1 / 0.05, 3.8e-3 of the beam's.
    state, screen = _grating_case(grid, (0.0, 1.0), width=200e-6)
    admitted = _screened(state, screen, 1e-3)
    change = admitted.report.energy_out / admitted.report.energy_in - 1
    assert change == pytest.approx(-1.9e-4, rel=0.03)
    state, screen = _grating_case(grid, (1.0, 0.0), width=200e-6)
    with pytest.raises(CouplingError, match=r"thin-screen defect is 3\.\d+e-03"):
        _screened(state, screen, 1e-3)
    loose = _screened(state, screen, 1e-2)
    change = loose.report.energy_out / loose.report.energy_in - 1
    assert change == pytest.approx(3.8e-3, rel=0.03)


def _within(
    certificate: ScreenCertificate | None, change: float, energy: float
) -> None:
    assert certificate is not None
    bound = certificate.defect_in + certificate.defect_out
    assert abs(change) <= bound + 1e-12 * energy


def test_no_grating_changes_the_flux_by_more_than_its_certificate(grid: EnvelopeGrid):
    rng = np.random.default_rng(5)
    closest = 0.0
    for _ in range(40):
        angle, phase = rng.uniform(0, 2 * np.pi, 2)
        jones = (np.cos(angle), np.sin(angle) * np.exp(1j * phase))
        state, screen = _grating_case(
            grid,
            jones,
            depth=10 ** rng.uniform(-3, -0.5),
            cosine=rng.uniform(0.05, 1.0),
            width=rng.uniform(50e-6, 250e-6),
        )
        result = _screened(state, screen, 0.9).report
        change = result.energy_out - result.energy_in
        _within(result.certificate, change, result.energy_in)
        certificate = result.certificate
        assert certificate is not None
        bound = certificate.defect_in + certificate.defect_out
        closest = max(closest, abs(change) / bound)
    assert closest > 0.5  # The bound is not idle.


def test_the_certificate_is_the_same_on_a_radial_and_a_cartesian_grid(
    beam: BeamFactory,
):
    # The s and the p defects have opposite signs: added before the magnitude they
    # would cancel on a ring, and certify the lens at the fourth order in the angle.
    defects = []
    for space, jones in (
        (RadialGrid(120e-6, 128), (1.0,)),
        (FreeGrid(120e-6, 96, 120e-6, 96), (1.0,)),
        (FreeGrid(120e-6, 96, 120e-6, 96), (1 / math.sqrt(2), 1j / math.sqrt(2))),
    ):
        result = ThinLens(1e-3, model_error=0.05).apply(beam(space, 20e-6, jones=jones))
        certificate = result.report.certificate
        assert certificate is not None
        defects.append(certificate.defect_out / result.report.energy_in)
    # <theta^2> / 2 of the converging beam, w / (sqrt(2) f) and its diffraction.
    expected = 0.5 * ((20e-6 / 1e-3) ** 2 / 2 + 2 / (2 * np.pi / 800e-9 * 20e-6) ** 2)
    assert defects == pytest.approx([expected] * 3, rel=0.02)


def _random_columns(space, grid, rng, reach=0.9) -> SpatialState:
    """Random two-component content on the columns within `reach` of grazing."""
    size = np.sqrt(np.asarray(space.kperp_sq)) / _wave_number(grid)
    noise = rng.normal(size=(space.n_columns, 4)) @ np.array(
        [[1, 0], [1j, 0], [0, 1], [0, 1j]]
    )
    return _one_bin(space, grid, noise * (size < reach)[:, None])


V28_SPACES = [LineGrid(16e-6, 64), FreeGrid(16e-6, 64, 16e-6, 64)]


@pytest.mark.parametrize("space", V28_SPACES)
def test_a_unitary_map_keeps_the_vector_flux_of_every_wave(space, grid: EnvelopeGrid):
    rng = np.random.default_rng(1)
    state = _random_columns(space, grid, rng)
    for _ in range(4):
        raw = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        unitary = np.linalg.qr(raw)[0]
        report = PolarisationTransform(unitary).apply(state).report
        assert report.energy_out == pytest.approx(report.energy_in, rel=1e-13)
        passive = unitary @ np.diag([1.0, 0.3]) @ unitary.conj().T
        report = PolarisationTransform(passive).apply(state).report
        assert 0.0 < report.specified_loss < 0.91 * report.energy_in
    same = PolarisationTransform(0.8j * np.eye(2)).apply(state)
    band = grid.active_mask & (grid.omega > 0)
    np.testing.assert_allclose(
        same.state.spectrum[..., band],
        np.conj(0.8j) * state.spectrum[..., band],
        rtol=1e-15,
    )


@pytest.mark.parametrize("space", V28_SPACES)
def test_a_half_wave_map_turns_an_oblique_s_wave_into_p_without_gain(
    space, grid: EnvelopeGrid
):
    # One wave near 30 deg in the x-z plane. On (E_x, E_y) the map would raise the
    # flux by 1 / cos^2(theta), 4/3 at 30 deg.
    column = round(math.sin(math.pi / 6) * _wave_number(grid) / float(space.k_x[1]))
    field = np.zeros((space.n_columns, 2), complex)
    field[column] = (0.0, 1.0)
    state = _one_bin(space, grid, field)
    turn = PolarisationTransform(np.array([[0.0, 1.0], [1.0, 0.0]]))
    turned = turn.apply(state)
    assert turned.report.energy_out == pytest.approx(turned.report.energy_in, rel=1e-14)
    carrier = int(np.argmin(np.abs(grid.omega - grid.omega0)))
    cosine = math.sqrt(1 - (float(space.k_x[column]) / _wave_number(grid)) ** 2)
    # The p wave's transverse part is cos(theta) of its field.
    assert abs(turned.state.spectrum[column, 0, carrier]) == pytest.approx(cosine)
    back = turn.apply(turned.state)
    np.testing.assert_allclose(back.state.spectrum, state.spectrum, atol=1e-15)


@pytest.mark.parametrize("space", V28_SPACES)
@pytest.mark.parametrize("s_axis", [(0, 1, 0), (1, 0, 0)])
def test_a_lossless_mirror_keeps_the_vector_flux(space, s_axis, grid: EnvelopeGrid):
    state = _random_columns(space, grid, np.random.default_rng(2))
    outgoing = np.cross(s_axis, (0, 0, 1))
    for r_p, r_s in ((1.0, 1j), (1.0, 1.0), (1.0, -1.0)):
        report = Mirror(r_p, r_s, (0, 0, 1), outgoing, s_axis).apply(state).report
        assert report.energy_out == pytest.approx(report.energy_in, rel=1e-13)


def _poynting(space, grid, field, index) -> np.ndarray:
    """Return Re(E x H*)_z of each column's plane wave, from k and k x E, unscaled."""
    k = _wave_number(grid)
    q_x, q_y = np.tile(space.k_x, space.n_y), np.repeat(space.k_y, space.n_x)
    # The stored spectrum is a conjugate on k = -q: its samples are the optics ones.
    q_x, q_y, e = -q_x, -q_y, np.conj(field)
    k_z = np.sqrt((index * k) ** 2 - q_x**2 - q_y**2 + 0j)
    e_z = -(q_x * e[:, 0] + q_y * e[:, 1]) / k_z
    h_x, h_y = q_y * e_z - k_z * e[:, 1], k_z * e[:, 0] - q_x * e_z
    return np.real(e[:, 0] * np.conj(h_y) - e[:, 1] * np.conj(h_x)) / k


@pytest.mark.parametrize("space", V28_SPACES)
def test_the_vector_flux_in_an_absorbing_medium(space, grid: EnvelopeGrid):
    # k_z is complex: the p weight is Re(k_z) (1 + q^2 / |k_z|^2), and S has no
    # reciprocal cosines. With them a swap at q = k_0 in n = 1.5 + 0.5i gains 12 %.
    index = 1.5 + 0.5j
    medium = SpatialMedium(material=index)
    rng = np.random.default_rng(4)
    vacuum = _random_columns(space, grid, rng, reach=2.0)
    carrier = int(np.argmin(np.abs(grid.omega - grid.omega0)))
    state = _one_bin(space, grid, vacuum.spectrum[:, :, carrier], medium)

    def energies(plane):
        return _sample_energy(plane, _flux(plane))[:, carrier]

    direct = _poynting(space, grid, state.spectrum[:, :, carrier], index)
    got = energies(state)
    np.testing.assert_allclose(
        got / np.sum(got), direct / np.sum(direct), rtol=1e-10, atol=1e-18
    )
    turn = PolarisationTransform(np.array([[0.0, 1.0], [1.0, 0.0]]))
    np.testing.assert_allclose(energies(turn.apply(state).state), got, rtol=1e-12)
    raw = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    unitary = PolarisationTransform(np.linalg.qr(raw)[0]).apply(state)
    np.testing.assert_allclose(energies(unitary.state), got, rtol=1e-12)
    mirror = Mirror(1.0, 1j, (0, 0, 1), (1, 0, 0), (0, 1, 0)).apply(state).report
    assert mirror.energy_out == pytest.approx(mirror.energy_in, rel=1e-13)


def test_a_perfect_conductor_acts_as_before_but_on_the_nyquist_column(
    grid: EnvelopeGrid,
):
    # On a 32-node axis of 0.7 um steps the Nyquist column is at 35 deg. The image
    # x -> -x maps it to itself, so the reflected direction is not on the grid.
    space = FreeGrid(11.2e-6, 32, 11.2e-6, 32)
    state = _random_columns(space, grid, np.random.default_rng(3), reach=2.0)
    result = Mirror(
        **CONDUCTOR, incident=(0, 0, 1), outgoing=(1, 0, 0), s_axis=(0, 1, 0)
    )
    after = result.apply(state)
    carrier = int(np.argmin(np.abs(grid.omega - grid.omega0)))

    def cube(plane):
        return plane.spectrum[:, :, carrier].reshape(32, 32, 2)

    plain = cube(state)[:, (-np.arange(32)) % 32] * np.array([1.0, -1.0])
    ordinary = np.arange(32) != 16
    np.testing.assert_allclose(
        cube(after.state)[:, ordinary], plain[:, ordinary], atol=1e-12
    )
    assert np.max(np.abs(cube(after.state)[:, 16] - plain[:, 16])) > 0.1
    # Its flux is kept, by itself: every other column cleared.
    only = np.zeros_like(state.spectrum)
    index = np.arange(32) * 32 + 16
    only[index] = state.spectrum[index]
    report = result.apply(state.with_spectrum(only)).report
    assert report.energy_out == pytest.approx(report.energy_in, rel=1e-13)
    assert report.energy_in > 0


def test_a_scalar_plane_stays_scalar_through_a_perfect_conductor(beam: BeamFactory):
    space = FreeGrid(60e-6, 32, 60e-6, 32)
    fold = Mirror(**CONDUCTOR, incident=(0, 0, 1), outgoing=(1, 0, 0), s_axis=(0, 1, 0))
    assert fold.apply(beam(space, 20e-6)).state.n_pol == 1


# ------------------------------------------- SEP 62 section 4.8: deliberate moves


def _node_poynting(space, grid, field, index) -> np.ndarray:
    """Return Re(E x H*)_z at each node, from the plane waves' k and k x E, unscaled."""
    k = _wave_number(grid)
    q_x, q_y = np.tile(space.k_x, space.n_y), np.repeat(space.k_y, space.n_x)
    # As in _poynting; the wave of column q is exp(i q r), from the stored conjugate.
    q_x, q_y, e = -q_x, -q_y, np.conj(field)
    k_z = np.sqrt((index * k) ** 2 - q_x**2 - q_y**2 + 0j)
    e_z = -(q_x * e[:, 0] + q_y * e[:, 1]) / k_z
    h_x, h_y = q_y * e_z - k_z * e[:, 1], k_z * e[:, 0] - q_x * e_z

    def nodes(spectrum):
        grid_shape = np.conj(spectrum).reshape(space.n_y, space.n_x)
        return np.conj(np.fft.ifft2(grid_shape)).ravel()

    e_x, e_y, h_x, h_y = (nodes(one) for one in (e[:, 0], e[:, 1], h_x, h_y))
    return np.real(e_x * np.conj(h_y) - e_y * np.conj(h_x))


@pytest.mark.parametrize("index", [1.0, 1.5 + 0.5j])
@pytest.mark.parametrize("space", V28_SPACES)
def test_the_centroid_is_the_poynting_vectors(space, index, grid: EnvelopeGrid):
    medium = SpatialMedium(material=index)
    state = _random_columns(space, grid, np.random.default_rng(5))
    carrier = int(np.argmin(np.abs(grid.omega - grid.omega0)))
    state = _one_bin(space, grid, state.spectrum[:, :, carrier], medium)
    expected = _node_poynting(space, grid, state.spectrum[:, :, carrier], index)
    got = _flux_content(state)
    size = float(np.sum(np.abs(expected)))
    np.testing.assert_allclose(
        got / np.sum(got),
        expected / np.sum(expected),
        rtol=1e-9,
        atol=1e-12 * size / float(np.sum(expected)),
    )


def test_recentre_weighs_oblique_p_and_s_packets_by_their_flux(grid: EnvelopeGrid):
    # Two packets at 30 deg and +-a with equal |E_perp|^2, one p and one s: their fluxes
    # are as 1 / cos^2(theta) = 4/3: the energy centroid lies a / 7 towards the p one.
    space = LineGrid(200e-6, 1024)
    x, a = np.asarray(space.x), 80e-6
    k = _wave_number(grid)
    column = int(np.argmin(np.abs(np.asarray(space.k_x) - 0.5 * k)))
    wave = float(np.asarray(space.k_x)[column])
    ratio = 1.0 / (1.0 - (wave / k) ** 2)
    packets = [
        np.fft.fft(np.exp(-(((x - at) / 20e-6) ** 2) + 1j * wave * x)) for at in (a, -a)
    ]
    state = _one_bin(space, grid, np.stack(packets, axis=1))
    expected = a * (ratio - 1.0) / (ratio + 1.0)
    assert ratio == pytest.approx(4 / 3, rel=1e-2)
    assert _centroid(state)[0] == pytest.approx(expected, rel=2e-3)
    assert _beam_offset(state)[0] == pytest.approx(expected, rel=2e-3)
    result = Recentre().apply(state)
    assert result.report.diagnostics["recentred_x"] == pytest.approx(
        -expected, rel=2e-3
    )
    assert abs(_centroid(result.state)[0]) < 1e-12


def _lobes(grid, *parts) -> SpatialState:
    """Lobes of 40 um, (energy, centre) each, on a line of period 2.4 mm."""
    space = LineGrid(1.2e-3, 512)
    x = np.asarray(space.x)
    field = sum(np.sqrt(u) * np.exp(-(((x - at) / 40e-6) ** 2)) for u, at in parts)
    return _one_bin(space, grid, np.fft.fft(field)[:, None] * np.array([1.0, 0.0]))


def test_the_beams_radius_is_real_where_the_flux_runs_backwards(grid: EnvelopeGrid):
    # Every column propagates forward, but the flux at some nodes is negative, and so
    # is its variance about the centroid: the radius takes the field's own measure.
    step = 0.5 * 2 * np.pi / (0.9 * _wave_number(grid))
    space = LineGrid(32 * step, 64)
    field = np.zeros((64, 2), complex)
    at = int(np.argmin(np.abs(np.asarray(space.x))))
    field[at : at + 2, 0] = 1.0, 0.071048
    state = _one_bin(space, grid, np.fft.fft(field, axis=0))
    content, x = _flux_content(state), np.asarray(space.x)
    centroid = _centroid(state)[0]
    assert np.sum(content) > 0
    assert np.sum(content * (x - centroid) ** 2) < 0
    # Two samples: |E|^2 is 1 and 0.071048^2 at x[at] and one step on.
    share = 0.071048**2 / (1 + 0.071048**2)
    expected = (1 - share) * (x[at] - centroid) ** 2
    expected += share * (x[at + 1] - centroid) ** 2
    assert _beam_offset(state)[2] == pytest.approx(math.sqrt(expected), rel=1e-9)


def test_recentre_refuses_to_wrap_an_outer_lobe(grid: EnvelopeGrid):
    # The centroid, -0.54 mm, moved to 0 takes the second lobe to 1.44 mm, which is
    # -0.96 mm in the window: nothing in the edge band, and the centroid at -0.48 mm.
    with pytest.raises(CouplingError, match=r"Recentre moves .* carries 2\.000e-01"):
        Recentre().apply(_lobes(grid, (0.8, -0.9e-3), (0.2, 0.9e-3)))
    # The same lobes nearer each other: the outer one stays inside.
    near = Recentre().apply(_lobes(grid, (0.8, -0.6e-3), (0.2, 0.6e-3)))
    assert _centroid(near.state)[0] == pytest.approx(0.0, abs=1e-15)
    assert near.report.diagnostics["wrapped_share"] < 1e-12
    # A satellite below the budget is moved, and its share reported.
    weak = Recentre().apply(_lobes(grid, (1.0, -0.9e-3), (5e-5, 0.9e-3)))
    assert weak.report.diagnostics["wrapped_share"] == pytest.approx(5e-5, rel=1e-3)


def test_a_displacement_refuses_to_wrap(grid: EnvelopeGrid):
    state = _lobes(grid, (0.8, -0.9e-3), (0.2, 0.9e-3))
    for tilt in ({}, {"tilt": (1e-3, 0.0), "model_error": 1e-2}):
        with pytest.raises(CouplingError, match=r"Alignment moves .* past the window"):
            Alignment(displacement=(0.54e-3, 0.0), **tilt).apply(state)
        inward = Alignment(displacement=(0.1e-3, 0.0), **tilt).apply(state)
        assert inward.report.diagnostics["wrapped_share"] < 1e-4
    # Light that only reaches the edge band has not wrapped.
    single = _lobes(grid, (1.0, 0.0))
    moved = Alignment(displacement=(-1.0e-3, 0.0)).apply(single)
    assert _centroid(moved.state)[0] == pytest.approx(-1.0e-3, rel=1e-6)
