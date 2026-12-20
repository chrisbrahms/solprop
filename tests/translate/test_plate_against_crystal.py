# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""V10: a linear plate against a crystal run with no χ⁽²⁾ (SEP 62 section 4.7).

A Cartesian beam polarised at 45 deg enters a uniaxial crystal (constant indices,
optic axis at 45 deg in the x-z plane: the e branch walks off) through a reflectionless
face, runs on SEP 8's route, and leaves through a reflectionless exit. The same outside
field goes through :class:`~solprop.coupling.LinearPlate` of the same medium and
thickness. The plate is thin in the plane's path: it compares with the outside medium
it replaces, so the crystal's exit field is the plate's output carried a further ``L``
through air. The two route conventions (the crystal's frame, the plate's reference)
differ by an affine spectral phase, which is fitted and removed.
"""

import math
from typing import cast

import numpy as np
import pytest

from builders import uniaxial_medium
from crystal_route_cases import THRESHOLDS
from solprop.constants import C
from solprop.coupling.elements import SpatialState, _band
from solprop.coupling.plate import LinearPlate
from solprop.crystal import CrystalFrame, CrystalLaunch, CrystalOrientation
from solprop.grid import FieldGrid, FreeGrid
from solprop.output import MemoryOutput
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.translate.crystal_external import outside_amplitudes
from solprop.translate.crystal_face import (
    apply_exit,
    crystal_face_maps,
    outside_index,
    sp_to_transverse,
)
from solprop.translate.crystal_launch import crystal_launch_state

AIR = SpatialMedium(material=1.0 + 0j)


@pytest.mark.medium
def test_plate_equals_a_crystal_run_through_reflectionless_faces():
    from solprop.driver import Simulation, SimulationSettings  # noqa: PLC0415
    from solprop.stepper import PIController  # noqa: PLC0415
    from solprop.stepper.schedule import FixedSchedule  # noqa: PLC0415

    length, steps = 100e-6, 4
    medium = uniaxial_medium(1.66, 1.49)
    axis = np.array([math.sqrt(0.5), 0.0, math.sqrt(0.5)])
    first = np.cross([0.0, 0.0, 1.0], axis)
    first /= np.linalg.norm(first)
    orientation = CrystalOrientation(np.stack([first, np.cross(axis, first), axis], -1))
    grid = FieldGrid.from_limits(length, 800e-9, (600e-9, 1.1e-6), 300e-15)
    # A beam well inside the launch's product box (half the Nyquist band): a beam
    # reaching it is cut by the launch and not by the plate (1e-3 at w = 15 um).
    space = FreeGrid(80e-6, 32, 80e-6, 32)
    beam = SpatialPulse(
        GaussianPulse(wavelength=800e-9, fwhm=50e-15, energy=1e-9), 25e-6
    )
    launch = CrystalLaunch.external(
        beam,
        angle=(0.0, 0.0),
        polarisation=(math.sqrt(0.5) + 0j, math.sqrt(0.5) + 0j),
        outside=AIR,
        model="reflectionless",
    )
    frame = CrystalFrame.branch("slow", wavelength=800e-9)
    settings = SimulationSettings(
        backend="numpy_ref",
        controller=PIController(rtol=1e-8, atol=0.0),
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
        thresholds=THRESHOLDS,
        settings=settings,
        mask_warning=None,
        frame=frame,
        absorber=False,
        spatial_absorber=False,
        launch_budget=1e-6,
    )
    output = cast("MemoryOutput", simulation.run(progress="none"))
    final = np.asarray(output.planes()[-1].field)
    _, tables = crystal_launch_state(
        launch,
        grid,
        space,
        medium,
        orientation,
        frame=frame,
        thresholds=THRESHOLDS,
        launch_budget=1e-6,
    )
    index = outside_index(AIR, grid)
    maps = crystal_face_maps(AIR, tables, grid, space, "reflectionless")
    crystal = sp_to_transverse(
        apply_exit(maps, final, grid, space)[0], index, grid, space
    )

    member = launch.members[0]
    before = sp_to_transverse(
        outside_amplitudes(member, grid, space, index), index, grid, space
    )
    before = np.where(_band(grid)[None, None, :], before, 0.0)
    plate = LinearPlate(medium, length, AIR, "reflectionless", orientation=orientation)
    after = plate.apply(SpatialState(grid, space, before, AIR)).state.spectrum
    # The air the plate replaced: exp(+i k_z L) in the optics convention, conjugated.
    omega = np.asarray(grid.omega)
    q_x = 0.0 - np.tile(space.k_x, space.n_y)
    q_y = 0.0 - np.repeat(space.k_y, space.n_x)
    k_z = np.sqrt(
        np.maximum((omega / C) ** 2 - q_x[:, None] ** 2 - q_y[:, None] ** 2, 0)
    )
    after = after * np.exp(-1j * k_z * length)[:, None, :]

    # Fit the affine phase (and the launch's energy scale) between the conventions.
    weight = np.sum(np.abs(crystal) ** 2, axis=(0, 1))
    ratio = np.sum(np.conj(crystal) * after, axis=(0, 1)) / np.where(
        weight > 0, weight, 1
    )
    live = weight > 1e-8 * weight.max()
    slope, offset = np.polyfit(
        omega[live] - grid.omega0,
        np.unwrap(np.angle(ratio[live])),
        1,
        w=np.sqrt(weight[live] / weight.max()),
    )
    scale = np.mean(np.abs(ratio[live]))
    model = scale * np.exp(1j * (offset + slope * (omega - grid.omega0)))
    error = math.sqrt(
        np.sum(np.abs(after - model[None, None, :] * crystal) ** 2)
        / np.sum(np.abs(after) ** 2)
    )
    # Measured 4.2e-9: the route's step tolerance is 1e-8.
    assert error < 1e-7
