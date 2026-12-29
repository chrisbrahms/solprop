# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""Run a multi-pass cell as ordinary free-space runs (SEP 50 prototype, section 6.1 A).

PROTOTYPE, written by Claude, 2026-12-29. One runner per distinct nonlinear segment,
reused by every pass; mirrors, coatings and faces are applied between runs with
`transport`; planes are relaunched with `couple(..., same_basis)`. Not covered: resume,
the cell record with its identity, scans, the intensity integral, two polarisations.
"""

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from solprop.coupling import (
    Attenuator,
    CouplingModel,
    FieldPlane,
    PlanarInterface,
    couple,
    transport,
)
from solprop.driver.runner import SimulationRunner
from solprop.driver.settings import SimulationSettings
from solprop.driver.simulation import Simulation
from solprop.exceptions import DriverError
from solprop.fourier import spectrum_to_optics
from solprop.grid import RadialGrid
from solprop.multipass import MultipassCell, Plate
from solprop.noise import spatial_noise
from solprop.output import open_file
from solprop.processing import field_plane
from solprop.spatial import SpatialFlux, SpatialMedium
from solprop.stepper import PIController
from solprop.stepper.runge_kutta import RungeKutta

__all__ = ["MultipassSimulation", "read_exit", "second_moment_radius"]


@dataclass(eq=False)
class _Stage:
    """One distinct nonlinear segment: its simulation, port and reused runner."""

    simulation: Simulation
    port: object
    runner: SimulationRunner


class MultipassSimulation:
    """A cell on one temporal and one radial grid; `responses` are the ambient medium's."""

    def __init__(
        self,
        cell: MultipassCell,
        *,
        launch: FieldPlane,
        responses: Sequence[object] = (),
        controller: PIController | None = None,
        noise_seed: int | None = None,
    ) -> None:
        """Bind the cell to its launch: the entrance plane of pass 0 (a radial plane)."""
        self.cell, self.launch, self.responses = cell, launch, tuple(responses)
        self.controller, self.noise_seed = controller, noise_seed
        if not isinstance(launch.basis.space, RadialGrid):
            raise DriverError("this prototype runs cells on a radial grid only")
        self.space = launch.basis.space
        self._stages: dict[tuple[object, ...], _Stage] = {}

    def _stage(self, plate: Plate | None, length: float) -> _Stage:
        """Return the stage for a segment, built on first use."""
        own = plate.responses if plate else self.responses
        medium_id = id(plate.medium) if plate else 0
        key = (medium_id, tuple(id(one) for one in own), round(length, 12))
        if key not in self._stages:
            medium = plate.medium if plate else self.cell.medium
            responses = list(plate.responses if plate else self.responses)
            settings = SimulationSettings(
                # A segment is a few steps long: the multistep default restarts cold in
                # every one (272 steps in a 1.5 mm plate against 7), and the default step
                # cap, a fraction of the run, would otherwise set the step.
                integrator=RungeKutta(),
                dz_max=length,
                dz_init=length / 8,
                controller=self.controller,
                # The middle plane is the centre of a symmetric cell's inner gap.
                n_save=3,
                fields="planes",
                field_planes=(-1,),
            )
            simulation = Simulation.from_free(
                replace(self.launch.grid, length=length),
                self.space,
                medium,
                responses,
                np.zeros_like(self.launch.samples),
                settings=settings,
                noise=None,
            )
            self._stages[key] = _Stage(
                simulation, simulation.input_port(), simulation.runner()
            )
        return self._stages[key]

    def _face(
        self, plane: FieldPlane, to: SpatialMedium, transmission: float
    ) -> FieldPlane:
        """Cross a matched face: the medium changes, the normal flux is kept, times `transmission`."""
        band = plane.grid.active_mask
        first = np.real(plane.medium.index(plane.omega[band]))
        second = np.real(to.index(plane.omega[band]))
        crossed, _ = transport(
            plane, [PlanarInterface(plane.medium, to), Attenuator(transmission)]
        )
        undo = np.zeros(band.size)
        undo[band] = (first + second) / (2 * np.sqrt(first * second))
        return replace(crossed, samples=crossed.samples * undo)

    def run(
        self, output: Path | str, *, log: Callable[[object], None] = print
    ) -> list[dict[str, float]]:
        """Run every pass; write one ordinary output per pass (its last segment) and the ledger."""
        folder = Path(output)
        folder.mkdir(parents=True, exist_ok=False)
        cell, plane, ledger = self.cell, self.launch, []
        if self.noise_seed is not None:
            flux = SpatialFlux.resolve(plane.grid, self.space, cell.medium)
            draw = spatial_noise(flux, np.random.default_rng(self.noise_seed))
            added = spectrum_to_optics(draw.spectrum, kind=plane.grid.kind)
            plane = replace(plane, samples=plane.samples + added)
        try:
            for index in range(cell.passes):
                row = {"pass": index, "entrance": plane.energy()}
                segments = cell.segments(index)
                for number, segment in enumerate(segments):
                    plate = segment.plate
                    if plate is not None:
                        plane = self._face(plane, plate.medium, plate.face_transmission)
                    stage = self._stage(plate, segment.length)
                    before = plane.energy()
                    plane, _ = transport(plane, [], geometry=stage.port.geometry)
                    launched = couple(
                        plane, stage.port, model=CouplingModel("same_basis")
                    )
                    source = stage.simulation.with_input(launched.launch)
                    last = number == len(segments) - 1
                    run = stage.runner.run(
                        launched.launch,
                        output=folder / f"pass-{index:03d}.h5" if last else None,
                        progress="none",
                    )
                    if last:
                        with open_file(folder / f"pass-{index:03d}.h5") as saved:
                            plane = field_plane(saved, source=source)
                            peaks = saved["stats/peak_intensity"]
                    else:
                        plane = field_plane(run, source=source)
                        peaks = run["stats/peak_intensity"]
                    peak = float(np.max(peaks))
                    kind = "plate_peak" if plate is not None else "ambient_peak"
                    row[kind] = max(row.get(kind, 0.0), peak)
                    row[f"segment{number}_change"] = plane.energy() / before - 1
                    if plate is not None:
                        plane = self._face(plane, cell.medium, plate.face_transmission)
                row["exit"] = plane.energy()
                row["exit_radius"] = second_moment_radius(plane)
                ledger.append(row)
                (folder / "ledger.json").write_text(
                    json.dumps(ledger, indent=1), encoding="utf-8"
                )
                log(row)
                if index < cell.passes - 1:
                    plane = self.reflect(plane, index)
        finally:
            for stage in self._stages.values():
                stage.runner.close()
        return ledger

    def reflect(self, plane: FieldPlane, index: int) -> FieldPlane:
        """Return the entrance plane of pass `index + 1` from the exit of pass `index`."""
        mirror = self.cell.mirror_after(index)
        elements = [*mirror.elements()]
        if not math.isclose(mirror.reflectance, 1.0):
            elements.append(Attenuator(mirror.reflectance))
        return transport(plane, elements)[0]


def second_moment_radius(plane: FieldPlane) -> float:
    """Return sqrt(2 <r^2>) of the fluence (m), the 1/e^2 radius of a Gaussian."""
    space = plane.basis.space
    fluence = np.sum(np.abs(plane.node_spectra()[:, 0]) ** 2, axis=-1)
    weight = fluence * space.radial_weights
    return math.sqrt(2 * np.sum(weight * space.r**2) / np.sum(weight))


def read_exit(folder: Path | str, index: int, cell: MultipassCell) -> FieldPlane:
    """Read the exit plane of pass `index` from a cell's folder, before the reflection."""
    with open_file(Path(folder) / f"pass-{index:03d}.h5") as saved:
        return replace(field_plane(saved), medium=cell.medium)
