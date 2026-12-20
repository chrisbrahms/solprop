# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""A crystal run's faces on its grid: entrance and exit maps per column and bin.

The physics is :mod:`solprop.crystal.face`; this module lays it on a run's temporal
and transverse grids and on its branch tables
(:class:`~solprop.translate.crystal.BranchTables`).

**Layout and conventions.** Arrays are ``(n_modes, 2, n_omega)`` as the kernel state
is: column ``c = i_x + n_x i_y``, then the pair (branches 0 and 1 inside; ``s`` and
``p``, or the stored ``x`` and ``y`` components, outside), then the bin. Amplitudes
are in the kernel (internal) convention, as the state is; the face maps are real on
propagating samples, so they apply unchanged (:mod:`solprop.crystal.face`). Column
``c`` holds the physical ``q_c = -k^(s)_c``
(:func:`~solprop.translate.crystal.crystal_columns`), and each column's s/p frame
is built at that physical ``q``. Outside, the equal-flux amplitudes ``b`` carry
``S_z = (eps0 c / 2) |b|^2`` per sample; the stored transverse field of a plane is
``E_perp = E_s s_hat + E_p cos(theta) q_hat`` with ``E = b / sqrt(eta)`` (SEP 62
sections 4.2 and 4.6).

**Energy.** ``(eps0 c / 2) sum_c w_c sum_b w_b |.|^2`` with the raw-DFT column
weights and the grid's energy weights by kind, as
:func:`~solprop.translate.crystal_launch.crystal_launch_state` measures a launch:
J on a Cartesian grid, J/m on a line, J/m^2 on the plane wave. Inside it is the
crystal's energy; outside, on equal-flux amplitudes, the vector flux of SEP 62
section 4.2, exact for s and p alike.
"""

from dataclasses import dataclass

import numpy as np
from jaxtyping import Bool, Complex, Float

from solprop import fourier
from solprop.constants import EPS0, C
from solprop.crystal.face import (
    FaceMaps,
    FaceModel,
    branch_vectors,
    face_maps,
    outside_vectors,
    sp_frame,
)
from solprop.exceptions import TranslationError
from solprop.grid import FreeGrid, PlaneWaveGrid, TimeGrid
from solprop.spatial import SpatialMedium
from solprop.translate.crystal import BranchTables, crystal_columns

__all__ = [
    "ExitReport",
    "apply_entrance",
    "apply_exit",
    "crystal_face_maps",
    "equal_flux_energy",
    "isotropic_face_maps",
    "outside_index",
    "sp_to_transverse",
    "transverse_to_sp",
]

_LOSSLESS_TOLERANCE = 1e-12
"""Largest ``|Im n| / Re n`` read as lossless: a face's outside medium must be."""


def outside_index(
    medium: SpatialMedium, grid: TimeGrid
) -> Float[np.ndarray, " n_omega"]:
    """Return a lossless medium's real index at every positive bin; 1 elsewhere.

    Parameters
    ----------
    medium : SpatialMedium
        The outside medium, homogeneous and lossless.
    grid : TimeGrid
        The run's temporal grid.

    Returns
    -------
    numpy.ndarray
        The index, shape (n_omega,); 1.0 at a bin with ``omega <= 0``.

    Raises
    ------
    TranslationError
        If the index has an imaginary part beyond rounding, or is not positive.

    Examples
    --------
    >>> from solprop.grid import FieldGrid
    >>> from solprop.spatial import SpatialMedium
    >>> from solprop.translate.crystal_face import outside_index
    >>> grid = FieldGrid.from_limits(1e-3, 800e-9, (400e-9, 2e-6), 200e-15)
    >>> float(outside_index(SpatialMedium(material=1.5 + 0j), grid)[5])
    1.5
    """
    omega = np.asarray(grid.omega, dtype=np.float64)
    positive_bins = omega > 0.0
    values = np.ones(grid.n_omega, dtype=np.complex128)
    values[positive_bins] = medium.index(omega[positive_bins])
    real = values.real
    if np.any(real <= 0.0) or np.any(
        np.abs(values.imag) > _LOSSLESS_TOLERANCE * np.abs(real)
    ):
        msg = (
            "a face's outside medium must be lossless with a positive real index, got "
            f"an index from {values[positive_bins][0]!r} to "
            f"{values[positive_bins][-1]!r}"
        )
        raise TranslationError(msg)
    return real


def _sample_axes(
    grid: TimeGrid, space: PlaneWaveGrid | FreeGrid
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``omega`` (1, n_omega) and physical ``q_x``, ``q_y`` (n_modes, 1)."""
    q_x, q_y = crystal_columns(space)
    omega = np.asarray(grid.omega, dtype=np.float64)[None, :]
    return omega, q_x[:, None], q_y[:, None]


def _outside(
    index: np.ndarray, grid: TimeGrid, space: PlaneWaveGrid | FreeGrid, direction: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the outside pair (n_modes, n_omega, 4, 2), ``eta`` and propagation."""
    omega, q_x, q_y = _sample_axes(grid, space)
    safe = np.where(omega > 0.0, omega, 1.0)
    vectors, eta, propagating = outside_vectors(
        index[None, :], safe, q_x, q_y, direction=1 if direction > 0 else -1
    )
    propagating &= omega > 0.0
    return vectors, eta, propagating


def crystal_face_maps(
    outside: SpatialMedium,
    tables: BranchTables,
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
    model: FaceModel,
) -> FaceMaps:
    """Return the face maps between an outside medium and a crystal run's branches.

    On every column and bin, from the run's own gauged tables. A sample is live
    where the outside medium propagates it and the crystal's mask admits it;
    elsewhere every map is zero.

    Parameters
    ----------
    outside : SpatialMedium
        The outside medium, lossless.
    tables : BranchTables
        The run's branch tables on `grid` and `space`.
    grid : TimeGrid
        The run's temporal grid.
    space : PlaneWaveGrid or FreeGrid
        The run's transverse grid.
    model : str
        "reflectionless" or "fresnel".

    Returns
    -------
    FaceMaps
        Arrays of shape (n_modes, n_omega, 2, 2) and (n_modes, n_omega).

    Raises
    ------
    TranslationError
        As :func:`outside_index`.
    CrystalError
        For an unknown model.
    """
    index = outside_index(outside, grid)
    vectors, _, propagating = _outside(index, grid, space, 1)
    omega, q_x, q_y = _sample_axes(grid, space)
    electric = np.moveaxis(tables.field_map, -1, 1)
    k_z = np.moveaxis(tables.k_z, -1, 1)
    inside = branch_vectors(electric, k_z, omega, q_x, q_y)
    live = propagating & tables.admitted
    return face_maps(vectors, inside, live, model)


def isotropic_face_maps(
    first: SpatialMedium,
    second: SpatialMedium,
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
    model: FaceModel,
) -> FaceMaps:
    """Return the face maps between two isotropic media, from `first` to `second`.

    The "inside" pair is `second`'s s and p, so the entrance takes `first`'s
    equal-flux ``(s, p)`` to `second`'s.

    Parameters
    ----------
    first, second : SpatialMedium
        The two lossless media.
    grid : TimeGrid
        The temporal grid.
    space : PlaneWaveGrid or FreeGrid
        The transverse grid.
    model : str
        "reflectionless" or "fresnel".

    Returns
    -------
    FaceMaps
        Live where both media propagate the sample.

    Raises
    ------
    TranslationError
        As :func:`outside_index`.
    """
    one, _, first_live = _outside(outside_index(first, grid), grid, space, 1)
    two, _, second_live = _outside(outside_index(second, grid), grid, space, 1)
    return face_maps(one, two, first_live & second_live, model)


def transverse_to_sp(
    field: Complex[np.ndarray, "n_modes 2 n_omega"],
    index: Float[np.ndarray, " n_omega"],
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
) -> tuple[
    Complex[np.ndarray, "n_modes 2 n_omega"], Bool[np.ndarray, "n_modes n_omega"]
]:
    """Return the equal-flux ``(s, p)`` amplitudes of a stored transverse field.

    ``b_s = sqrt(eta) s_hat . E_perp``, ``b_p = sqrt(eta) q_hat . E_perp /
    cos(theta)`` (SEP 62 section 4.2): the field read as a transverse vector field.
    Zero on samples that are not propagating; those are returned as a mask.

    Parameters
    ----------
    field : numpy.ndarray
        The stored ``(E_x, E_y)``, V/m, either convention (the maps are real).
    index : numpy.ndarray
        The medium's real index per bin, :func:`outside_index`.
    grid : TimeGrid
        The temporal grid.
    space : PlaneWaveGrid or FreeGrid
        The transverse grid.

    Returns
    -------
    amplitudes : numpy.ndarray
        ``(b_s, b_p)``, V/m equal-flux.
    propagating : numpy.ndarray
        Shape (n_modes, n_omega).
    """
    _, eta, propagating = _outside(index, grid, space, 1)
    _, q_x, q_y = _sample_axes(grid, space)
    s_hat, q_hat = sp_frame(q_x, q_y)
    cosine = np.where(propagating, eta / index[None, :], 1.0)
    root = np.sqrt(eta)
    e_s = s_hat[..., 0] * field[:, 0] + s_hat[..., 1] * field[:, 1]
    e_q = q_hat[..., 0] * field[:, 0] + q_hat[..., 1] * field[:, 1]
    out = np.stack([root * e_s, root * e_q / cosine], axis=1)
    return np.where(propagating[:, None, :], out, 0.0), propagating


def sp_to_transverse(
    amplitudes: Complex[np.ndarray, "n_modes 2 n_omega"],
    index: Float[np.ndarray, " n_omega"],
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
) -> Complex[np.ndarray, "n_modes 2 n_omega"]:
    """Return the stored transverse field of equal-flux ``(s, p)`` amplitudes.

    ``E_perp = (b_s s_hat + b_p cos(theta) q_hat) / sqrt(eta)`` (SEP 62 section 4.6);
    zero on samples that are not propagating.

    Parameters
    ----------
    amplitudes : numpy.ndarray
        ``(b_s, b_p)``, V/m equal-flux, either convention.
    index : numpy.ndarray
        The medium's real index per bin.
    grid : TimeGrid
        The temporal grid.
    space : PlaneWaveGrid or FreeGrid
        The transverse grid.

    Returns
    -------
    numpy.ndarray
        ``(E_x, E_y)`` in V/m, shape (n_modes, 2, n_omega).
    """
    _, eta, propagating = _outside(index, grid, space, 1)
    _, q_x, q_y = _sample_axes(grid, space)
    s_hat, q_hat = sp_frame(q_x, q_y)
    cosine = eta / index[None, :]
    root = np.sqrt(np.where(propagating, eta, 1.0))
    e_s = amplitudes[:, 0] / root
    e_q = amplitudes[:, 1] * cosine / root
    out = np.stack(
        [
            e_s * s_hat[..., 0] + e_q * q_hat[..., 0],
            e_s * s_hat[..., 1] + e_q * q_hat[..., 1],
        ],
        axis=1,
    )
    return np.where(propagating[:, None, :], out, 0.0)


def apply_entrance(
    maps: FaceMaps, amplitudes: Complex[np.ndarray, "n_modes 2 n_omega"]
) -> Complex[np.ndarray, "n_modes 2 n_omega"]:
    """Return the inside branch amplitudes ``a = T_in b`` per column and bin.

    Parameters
    ----------
    maps : FaceMaps
        Of :func:`crystal_face_maps` (or :func:`isotropic_face_maps`).
    amplitudes : numpy.ndarray
        The outside equal-flux ``(s, p)``, V/m.

    Returns
    -------
    numpy.ndarray
        The inside amplitudes; zero where the maps are.
    """
    return np.einsum("cwij,cjw->ciw", maps.entrance, amplitudes)


@dataclass(frozen=True)
class ExitReport:
    """The energy account of an exit, per bin, in the run's energy unit.

    Attributes
    ----------
    inside : numpy.ndarray
        The crystal's energy at the face, shape (n_omega,).
    transmitted : numpy.ndarray
        The outside vector-flux energy, shape (n_omega,).
    totally_reflected : numpy.ndarray
        The energy of samples evanescent outside (or off the mask), all reflected,
        shape (n_omega,).
    reflected : numpy.ndarray
        ``|a|^2 - |b|^2`` on propagating samples: zero to rounding for a
        reflectionless face, shape (n_omega,).
    """

    inside: Float[np.ndarray, " n_omega"]
    transmitted: Float[np.ndarray, " n_omega"]
    totally_reflected: Float[np.ndarray, " n_omega"]
    reflected: Float[np.ndarray, " n_omega"]


def equal_flux_energy(
    amplitudes: Complex[np.ndarray, "n_modes 2 n_omega"],
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
) -> Float[np.ndarray, " n_omega"]:
    """Return ``(eps0 c / 2) sum_c w_c sum_pair w_b |.|^2`` per bin.

    Parameters
    ----------
    amplitudes : numpy.ndarray
        Equal-flux amplitudes, branch or ``(s, p)``, V/m.
    grid : TimeGrid
        The temporal grid.
    space : PlaneWaveGrid or FreeGrid
        The transverse grid.

    Returns
    -------
    numpy.ndarray
        Energy per bin, J, J/m or J/m^2 by grid; their sum is the energy.
    """
    weights = fourier.energy_weights(grid.n_omega, grid.dt, kind=grid.kind)
    column = np.asarray(space.spectral_weights, dtype=np.float64)
    density = np.einsum("c,cjw->w", column, np.abs(amplitudes) ** 2)
    return 0.5 * EPS0 * C * weights * density


def apply_exit(
    maps: FaceMaps,
    state: Complex[np.ndarray, "n_modes 2 n_omega"],
    grid: TimeGrid,
    space: PlaneWaveGrid | FreeGrid,
) -> tuple[Complex[np.ndarray, "n_modes 2 n_omega"], ExitReport]:
    """Return the outside equal-flux ``(s, p)`` of a crystal state, and its account.

    ``b = T_out a`` on live samples; a sample that is not live (evanescent outside:
    total internal reflection) transmits nothing, and its energy is reported.

    Parameters
    ----------
    maps : FaceMaps
        Of :func:`crystal_face_maps`.
    state : numpy.ndarray
        The crystal's branch amplitudes at the face, kernel convention.
    grid : TimeGrid
        The temporal grid.
    space : PlaneWaveGrid or FreeGrid
        The transverse grid.

    Returns
    -------
    amplitudes : numpy.ndarray
        Outside ``(s, p)`` equal-flux amplitudes, kernel convention.
    report : ExitReport
        The energies per bin.
    """
    out = np.einsum("cwij,cjw->ciw", maps.exit, state)
    live = maps.propagating[:, None, :]
    inside = equal_flux_energy(state, grid, space)
    transmitted = equal_flux_energy(out, grid, space)
    dropped = equal_flux_energy(np.where(live, 0.0, state), grid, space)
    report = ExitReport(
        inside=inside,
        transmitted=transmitted,
        totally_reflected=dropped,
        reflected=inside - dropped - transmitted,
    )
    return out, report
