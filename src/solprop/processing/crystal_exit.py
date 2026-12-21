# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""A crystal run's exit face: a saved plane read as a field plane outside (SEP 62 4.6).

:func:`crystal_exit` takes one saved plane of a crystal run on a line or Cartesian
grid through a declared exit :class:`~solprop.crystal.face.Face` and returns the field
in the outside medium as a :class:`~solprop.coupling.plane.FieldPlane`, with the
exit's energy account (:class:`~solprop.translate.crystal_face.ExitReport`).
:func:`~solprop.processing.planes.field_plane` called with ``exit=`` on a crystal
file returns the same plane.

**Steps.** The stored branch amplitudes (kernel convention) are carried through the
face per column and bin (:func:`~solprop.translate.crystal_face.apply_exit`) on the
branch tables the run recorded (its gauged field map, roots and mask), turned into
the stored transverse field ``E_perp = (b_s s_hat + b_p cos(theta) q_hat) /
sqrt(eta)`` (:func:`~solprop.translate.crystal_face.sp_to_transverse`) and converted
to the optics convention by :func:`solprop.fourier.spectrum_to_optics`, as a free-space
run's planes are. The transverse phase origin stays the grid's first node, as every
spatial plane's does (:meth:`~solprop.pulses.SpatialPulse.build`), so the plane is
laid out exactly as a free-space run's plane on the same grid.

**Reference.** The crystal route removes ``beta1 omega z`` through the origin and no
``beta0`` (:func:`~solprop.translate.crystal.crystal_operator`), but its plane-
reference record carries no frame. The plane's reference is therefore formed here
from the record's ``beta1``: ``delay = tau_0 + beta1 (z - z_0)`` and ``phase =
phi_0``, each calibrated only where the origin is (``PlaneReference.plus``), with
``(phi_0, tau_0)`` the record's origin and ``z_0`` the run's first position.

**Geometry.** The exit plane continues the run's axis (SEP 62 Q3): its path origin
is the run's axis advanced along its normal by the length run, ``z - z_0``, with the
axis's normal and axes, and no held shift (a walk-off is in the field). A run
launched from a plane has the first plane member's path as its axis (recorded as
the configuration's ``realised_launch.axis``); any other run has the laboratory z
axis through the origin, at ``z_0``.

**Energy.** The report's energies are the vector flux of the outside equal-flux
amplitudes (SEP 62 section 4.2). The plane's own metric is SEP 34's per-component
measure (:meth:`~solprop.coupling.plane.FieldPlane.energy`), which reads p-polarised
content low by ``cos^2(theta)`` (Q9).
"""

from collections.abc import Mapping
from typing import cast

import numpy as np

from solprop import fourier
from solprop.coupling import (
    FieldPlane,
    PlaneBasis,
    PlaneGeometry,
    PlaneMetric,
    PlaneProvenance,
    PlaneReference,
)
from solprop.crystal.face import Face
from solprop.exceptions import ProcessingError
from solprop.grid import FreeGrid, PlaneWaveGrid
from solprop.output.store import Output
from solprop.processing.axes import grid_of
from solprop.processing.crystal import _record, _space
from solprop.processing.planes import _lineage, _selected
from solprop.spatial import SpatialFlux
from solprop.translate.crystal import BranchTables
from solprop.translate.crystal_face import (
    ExitReport,
    apply_exit,
    crystal_face_maps,
    outside_index,
    sp_to_transverse,
)

# crystal_exit is not in __all__ in the prototype: the reader enumeration of the
# crystal-refusal tests calls every public crystal reader on a plane-wave file,
# whose exit is refused. field_plane(output, exit=) is the public door.
__all__ = ["exit_text"]


def _tables(record: Mapping[str, object]) -> BranchTables:
    """Return the branch tables a crystal record holds: the ones the run used."""
    return BranchTables(
        field_map=np.asarray(record["field_map"], dtype=np.float64),
        admitted=np.asarray(record["admitted"], dtype=bool),
        k_z=np.asarray(record["k_z"], dtype=np.float64),
        anchor_bin=int(cast("int", record["anchor_bin"])),
    )


def _exit_geometry(
    configuration: Mapping[str, object], start: float, position: float
) -> PlaneGeometry:
    """Return the exit plane's geometry: the run's axis advanced by its length.

    - ``configuration``: the run's configuration, whose ``realised_launch.axis``
      (present for a run launched from a plane) is the run's axis.
    - ``start``, ``position``: the run's first position and the plane's, m.
    """
    length = position - start
    realised = configuration.get("realised_launch")
    axis = realised.get("axis") if isinstance(realised, Mapping) else None
    if not isinstance(axis, Mapping):
        return PlaneGeometry(position, origin=(0.0, 0.0, length))
    record = cast("Mapping[str, object]", axis)
    normal = np.asarray(cast("list[float]", record["normal"]), dtype=float)
    origin = np.asarray(cast("list[float]", record["origin"]), dtype=float)
    ahead = origin + length * normal
    x_axis = cast("list[float]", record["x_axis"])
    return PlaneGeometry(
        float(cast("float", record["z"])) + length,
        origin=(float(ahead[0]), float(ahead[1]), float(ahead[2])),
        normal=(float(normal[0]), float(normal[1]), float(normal[2])),
        x_axis=(float(x_axis[0]), float(x_axis[1]), float(x_axis[2])),
    )


def exit_text(face: Face, report: ExitReport, unit: str) -> str:
    """Return the history entry of an exit: the face and its energy account.

    Parameters
    ----------
    face : Face
        The exit face.
    report : ExitReport
        Its account.
    unit : str
        The unit of the energies ("J" or "J/m").

    Returns
    -------
    str
        One line.
    """
    return (
        f"exit: {face.model} face into {face.outside!r}; inside "
        f"{np.sum(report.inside):.6e} {unit}, transmitted "
        f"{np.sum(report.transmitted):.6e} {unit}, totally reflected "
        f"{np.sum(report.totally_reflected):.6e} {unit}, reflected "
        f"{np.sum(report.reflected):.6e} {unit} (vector flux)"
    )


def crystal_exit(
    output: Output,
    face: Face,
    plane: int | None = None,
    *,
    z: float | None = None,
) -> tuple[FieldPlane, ExitReport]:
    """Return a crystal run's saved plane through its exit face, and the account.

    Parameters
    ----------
    output : solprop.output.store.Output
        An opened handler of a crystal run on a line or Cartesian grid.
    face : Face
        The exit face: the outside medium and the model.
    plane : int or None, optional
        Index of the saved plane, negative from the end; default the last.
    z : float or None, optional
        Position of the plane instead, m (as
        :func:`~solprop.processing.planes.field_plane`).

    Returns
    -------
    FieldPlane
        A Cartesian plane (a line is one with ``n_y = 1``) in the outside medium,
        V/m, optics convention, with the exit in its provenance's history.
    ExitReport
        The energies per bin: inside, transmitted, totally reflected, reflected.

    Raises
    ------
    ProcessingError
        On the plane wave, whose exit is a record for tests and not a plane; or
        as :func:`~solprop.processing.planes.field_plane`'s selection.
    solprop.exceptions.OutputError
        If the handler holds no crystal run.
    solprop.exceptions.TranslationError
        If the outside medium is not lossless on the run's bins.
    """
    record = _record(output, "crystal_exit")
    metadata = output.metadata
    assert metadata is not None  # _record refuses a handler without one
    space = _space(record)
    if isinstance(space, PlaneWaveGrid):
        msg = (
            "crystal_exit: the plane wave's exit is not a field plane (it has no "
            "transverse axis to carry one); a line or Cartesian run has one"
        )
        raise ProcessingError(msg)
    free = cast("FreeGrid", space)
    grid = grid_of(output)
    index, position = _selected(output, plane, z)
    state = np.asarray(output.plane_field(index, "fft"), dtype=np.complex128)
    tables = _tables(record)
    maps = crystal_face_maps(face.outside, tables, grid, free, face.model)
    outside, report = apply_exit(maps, state, grid, free)
    refractive = outside_index(face.outside, grid)
    transverse = sp_to_transverse(outside, refractive, grid, free)
    samples = fourier.spectrum_to_optics(transverse, kind=grid.kind)
    reference_record = cast("Mapping[str, object]", metadata.reference)
    origin = PlaneReference.from_record(
        cast("Mapping[str, object]", reference_record["origin"])
    )
    beta1 = float(cast("float", record["beta1"]))
    start = float(metadata.initial_z or 0.0)
    reference = origin.plus(PlaneReference(0.0, beta1 * (position - start)))
    geometry = _exit_geometry(metadata.configuration, start, position)
    flux = SpatialFlux.resolve(grid, free, face.outside, z=position, side=geometry.side)
    unit = "J/m" if free.n_y == 1 else "J"
    provenance = PlaneProvenance(
        metadata.configuration_hash(),
        index,
        position,
        _lineage(metadata),
        (exit_text(face, report, unit),),
    )
    basis = PlaneBasis.of_space(free)
    result = FieldPlane(
        basis.kind,
        samples,
        grid,
        "V/m",
        basis,
        reference,
        geometry,
        PlaneMetric.from_flux(flux),
        "zero",
        face.outside,
        provenance=provenance,
    )
    return result, report
