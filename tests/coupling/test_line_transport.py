# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Line planes in transport: each element against a Cartesian plane uniform in y.

A Cartesian plane whose samples are the same in every row holds the line's spectrum,
times ``n_y``, in its ``k_y = 0`` row and zero elsewhere, so every element that
treats the line as x-only free space must give the same field, row for row, and the
same energy per metre of y (the Cartesian energy over the window's y width), to
rounding.
"""

import dataclasses
import math

import numpy as np
import pytest

from legacy_geometry import bare_absorber
from solprop.constants import C
from solprop.coupling import FieldPlane, PlaneGeometry, couple, transport
from solprop.coupling.elements import (
    Alignment,
    Aperture,
    FreeSpace,
    Mirror,
    PlanarInterface,
    PolarisationTransform,
    SpatialState,
    SpectralTransfer,
    ThinLens,
    TransmissionMask,
)
from solprop.coupling.models import CouplingModel
from solprop.coupling.plate import LinearPlate
from solprop.driver import Simulation, SimulationSettings
from solprop.exceptions import CouplingError
from solprop.grid import EnvelopeGrid, FreeGrid, LineGrid
from solprop.optics import TaylorPhase
from solprop.processing import field_plane
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stepper import PIController

HALF_X, N_X = 1.5e-3, 64
# Even, for the mirror image in y; the outer tenth of the y window holds one row of
# twenty, which the screens' certificate counts as edge content (twice, 0.1).
N_Y = 20
BUDGET = 0.3  # covers that edge count of the uniform Cartesian copy
WAIST = 0.3e-3
GLASS = SpatialMedium(1.45)


def _pair(beam, *, jones=(1.0 + 0.0j,)):
    """Return a line state and the Cartesian state uniform in y that copies it."""
    line = beam(LineGrid(HALF_X, N_X), WAIST, jones=jones)
    space = FreeGrid(HALF_X, N_X, HALF_X, N_Y)
    spectrum = np.zeros((space.n_columns, *line.spectrum.shape[1:]), complex)
    spectrum[:N_X] = N_Y * line.spectrum  # the k_y = 0 row of the 2-D DFT
    return line, SpatialState(line.grid, space, spectrum, line.medium)


def _width(space: FreeGrid) -> float:
    """Return the y width of a Cartesian window, m."""
    return space.n_y * float(space.y[1] - space.y[0])


def _assert_same(line_result, flat_result):
    """Check field, frame, medium and energies per metre of y against each other."""
    line, flat = line_result.state, flat_result.state
    rows = flat.spectrum.reshape(
        flat.space.n_y, flat.space.n_x, *flat.spectrum.shape[1:]
    )
    scale = np.max(np.abs(line.spectrum))
    # The k_y = 0 row is the line, the others stay zero, to the rounding of the
    # transforms (measured <= 1e-15 of the peak; 1e-13 leaves margin).
    assert np.max(np.abs(rows[0] / N_Y - line.spectrum)) <= 1e-13 * scale
    assert np.max(np.abs(rows[1:])) <= 1e-13 * N_Y * scale
    np.testing.assert_array_equal(line.frame, flat.frame)
    width = _width(flat.space)
    for name in ("energy_in", "energy_out", "removed", "specified_loss"):
        a = getattr(line_result.report, name)
        b = getattr(flat_result.report, name) / width
        assert a == pytest.approx(
            b, rel=1e-12, abs=1e-14 * line_result.report.energy_in
        )


ELEMENTS = {
    "free space": lambda air: FreeSpace(0.05, air),
    "free space, angular output": lambda air: FreeSpace(
        0.05, air, output=LineGrid(HALF_X, 48)
    ),
    "cylindrical lens": lambda air: ThinLens(5.0, model_error=BUDGET),
    "slit": lambda air: Aperture(
        0.0, model_error=0.9, shape="rectangle", extent=(0.8e-3, 1.0)
    ),
    "half-plane": lambda air: Aperture(
        0.0, model_error=0.9, shape="half_plane_x_ge", centre=(1e-4, 0.0)
    ),
    "x tilt and displacement": lambda air: Alignment(
        (2e-4, 3e-4), (1e-3, 0.0), model_error=BUDGET
    ),
    "polariser": lambda air: PolarisationTransform(
        np.array([[0.5, 0.5j], [-0.5j, 0.5]])
    ),
    "mirror, s along y": lambda air: Mirror(0.9, -0.9, (0, 0, 1), (1, 0, 0), (0, 1, 0)),
    "mirror, s along x": lambda air: Mirror(0.9, -0.9, (0, 0, 1), (0, 1, 0), (1, 0, 0)),
    "interface": lambda air: PlanarInterface(air, GLASS),
    # Tilted about y, its normal in the x-z plane: k_y stays zero.
    "plate tilted about y": lambda air: LinearPlate(
        GLASS, 1e-3, air, "fresnel", tilt=("y", 0.2), displacement="origin"
    ),
    "spectral transfer": lambda air: SpectralTransfer(
        TaylorPhase((0.0, 0.0, 200e-30), 800e-9)
    ),
}


@pytest.mark.parametrize("name", ELEMENTS)
def test_an_element_on_a_line_is_the_cartesian_element_per_metre_of_y(beam, air, name):
    line, flat = _pair(beam, jones=(1.0 + 0.0j, 0.3j))
    element = ELEMENTS[name](air)
    if isinstance(element, FreeSpace) and element.output is not None:
        output = element.output
        assert isinstance(output, LineGrid)
        wide = FreeGrid(output.radius_x, output.n_x, HALF_X, N_Y)
        flat_element = FreeSpace(0.05, air, output=wide, sampling_tolerance=0.2)
    elif isinstance(element, FreeSpace):
        flat_element = FreeSpace(0.05, air, edge_tolerance=0.2)
    elif isinstance(element, ThinLens):
        # On a Cartesian plane ThinLens is spherical; the line's lens is cylindrical,
        # so its Cartesian counterpart is the x-only phase screen.
        def cylinder(x, y, omega):
            return np.exp(-1j * np.outer(x**2, omega / C) / (2 * 5.0))

        flat_element = TransmissionMask(cylinder, model_error=BUDGET, phase_only=True)
    elif isinstance(element, LinearPlate):
        # The flat copy is uniform in y and fills its y edge band by construction.
        flat_element = dataclasses.replace(element, edge_tolerance=0.2)
    elif isinstance(element, Alignment):
        # A line ignores the move in y, which is refused on the flat copy: uniform in
        # y, it would carry light past the window's edge.
        shift = (element.displacement[0], 0.0)
        flat_element = dataclasses.replace(element, displacement=shift)
    else:
        flat_element = element
    _assert_same(element.apply(line), flat_element.apply(flat))


def test_the_fresnel_output_on_a_line_is_the_one_dimensional_kernel(beam, air):
    """The paraxial Fresnel route against the exact angular route on the same nodes.

    The beam's z_R is about 0.35 m and the plane 0.3 m away, so the paraxial phase
    bound is 1.2e-3 rad. The two-dimensional kernel on the line would be wrong by
    a factor of order sqrt(k L / 2 pi) ~ 600, with the wrong units.
    """
    line = beam(LineGrid(HALF_X, 512), WAIST)
    output = LineGrid(1.2e-3, 40)
    exact = FreeSpace(0.3, air, output=output).apply(line)
    fresnel = FreeSpace(0.3, air, output=output, output_method="fresnel").apply(line)
    bound = fresnel.report.diagnostics["fresnel_phase_bound"]
    scale = np.max(np.abs(exact.state.spectrum))
    error = np.max(np.abs(fresnel.state.spectrum - exact.state.spectrum)) / scale
    # Measured 8e-8 against a phase bound of 1.2e-3 rad; energy to 1.4e-15.
    assert error <= min(bound, 1e-6)
    assert fresnel.report.energy_out == pytest.approx(
        exact.report.energy_out, rel=1e-12
    )


def test_a_cylindrical_lens_focuses_a_line_to_its_one_dimensional_waist(beam, air):
    """A line's lens focuses to the Gaussian-beam waist ``lambda f / (pi w)``."""
    line = beam(LineGrid(2e-3, 256), 0.5e-3)
    focus = 0.5
    state = ThinLens(focus, model_error=1e-3).apply(line).state
    state = FreeSpace(focus, air).apply(state).state
    centre = int(np.argmin(np.abs(line.grid.omega - line.grid.omega0)))
    field = np.fft.ifft(state.spectrum[:, 0, centre])
    x = line.space.x
    intensity = np.abs(field) ** 2
    second = float(np.sum(x**2 * intensity) / np.sum(intensity))
    # 1/e^2 intensity radius w = 2 sigma; the far-field waist of a 1/e field radius
    # w0 at the focus is lambda f / (pi w0) (one transverse axis, exactly Gaussian).
    wavelength = 2 * math.pi * C / line.grid.omega[centre]
    expected = wavelength * focus / (math.pi * 0.5e-3)
    assert 2 * math.sqrt(second) == pytest.approx(expected, rel=2e-3)


def test_transport_carries_a_line_field_plane_in_joules_per_metre(grid, air):
    pulse = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6)
    plane = FieldPlane.from_pulse(
        SpatialPulse(pulse, WAIST),
        grid,
        PlaneGeometry(0.0),
        space=LineGrid(HALF_X, N_X),
        medium=air,
    )
    assert plane.energy() == pytest.approx(1e-6, rel=1e-12)  # J/m
    moved, report = transport(
        plane,
        [
            ThinLens(1.0, model_error=1e-3),
            FreeSpace(0.1, air),
            PlanarInterface(air, GLASS),
        ],
    )
    assert isinstance(moved.basis.space, LineGrid)
    component = report.elements[-1].diagnostics["per_component_out"]
    assert moved.energy() == pytest.approx(component, rel=1e-12)
    assert abs(report.ledger_residual) <= 1e-14 * report.energy_in


@pytest.mark.parametrize(
    ("element", "match"),
    [
        (Alignment(tilt=(0.0, 1e-3), model_error=BUDGET), "out of its x-z plane"),
        (TransmissionMask(np.ones(N_X), model_error=BUDGET), "line plane"),
        (
            LinearPlate(GLASS, 1e-3, SpatialMedium(), "fresnel", tilt=("x", 0.2)),
            "tilted about y only",
        ),
        (Aperture(0.5e-3, model_error=BUDGET), "not a circle"),
        (Aperture(0.0, model_error=BUDGET, shape="half_plane_y_ge"), "half_plane_y"),
        (
            FreeSpace(0.05, SpatialMedium(), output=FreeGrid(1e-3, 32, 1e-3, 32)),
            "same kind",
        ),
    ],
)
def test_a_line_refuses_what_would_leave_it_uniform_in_y(beam, element, match):
    line = beam(LineGrid(HALF_X, N_X), WAIST)
    with pytest.raises(CouplingError, match=match):
        element.apply(line)


def test_couple_refuses_a_line_plane_into_a_guide():
    port = Simulation.from_capillary(
        75e-6,
        1e-4,
        "Ar",
        3.0,
        modes=2,
        n_save=2,
        noise=None,
        envelope=True,
        energy=1e-6,
        fwhm=30e-15,
        wavelength=800e-9,
        wavelength_limits=(700e-9, 920e-9),
        trange=200e-15,
    ).input_port()
    pulse = GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6)
    plane = FieldPlane.from_pulse(
        SpatialPulse(pulse, 50e-6),
        port.grid,
        PlaneGeometry(0.0),
        space=LineGrid(300e-6, 64),
        medium=SpatialMedium("Ar", 3.0),
    )
    model = CouplingModel("scalar_paraxial", model_error=0.1)
    with pytest.raises(CouplingError, match="J/m"):
        couple(plane, port, model=model)


def test_free_space_continues_a_line_run():
    """A saved line plane, transported 1 mm, against the run's own plane there."""
    grid = EnvelopeGrid.from_limits(2e-3, 800e-9, (600e-9, 1.2e-6), 400e-15)
    settings = SimulationSettings(
        controller=PIController(rtol=1e-8, atol=1e-14),
        save_planes=[1e-3, 2e-3],
        dz_max=2e-4,
        dz_init=2e-4,
        backend="numpy_ref",
        absorber=bare_absorber(grid),
    )
    pulse = SpatialPulse(
        GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=3e-9), 2.5e-5
    )
    argon = SpatialMedium("Ar", 1.0)
    simulation = Simulation.from_free(
        grid,
        LineGrid(3e-4, 128),
        argon,
        [],
        pulse,
        settings=settings,
        noise=None,
    )
    output = simulation.run(progress="none")
    start = field_plane(output, 1, source=simulation)
    end = field_plane(output, 2, source=simulation)
    assert isinstance(start.basis.space, LineGrid)
    assert start.energy() == pytest.approx(3e-9, rel=1e-12)  # J/m
    framed, _ = transport(start, [FreeSpace(1e-3, argon)], frame=simulation.frame)
    # The same exact k_z on the same DFT columns as the run's five steps: measured
    # 6e-13 of the field, as on the radial grid.
    scale = np.linalg.norm(end.samples)
    assert np.linalg.norm(framed.samples - end.samples) <= 1e-11 * scale
    assert framed.reference.phase == pytest.approx(end.reference.phase, rel=1e-12)
    assert framed.reference.delay == pytest.approx(end.reference.delay, rel=1e-12)
    assert framed.basis.identity == end.basis.identity
    assert framed.energy() == pytest.approx(end.energy(), rel=1e-12)
