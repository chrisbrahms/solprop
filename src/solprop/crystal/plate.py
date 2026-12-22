# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

r"""A linear plate per plane wave: a slab's Jones matrix between equal media (SEP 62).

A plate of thickness ``d`` lies between two identical isotropic media of index
``n_a``. In the frame of the plane that meets it (the *beam frame*, axes ``x``, ``y``,
``z``) its normal is ``n_hat = R z_hat``: the columns of the rotation ``R`` are the
plate frame's axes in beam coordinates, so a beam-frame vector ``v`` has plate-frame
components ``R^T v``. The plate is a crystal whose relative permittivity is given in
the plate frame, or an isotropic medium of index ``n``. Its two faces share one
overlap ``C`` (:func:`solprop.crystal.face.overlap`), because both see the same outside
medium and the same tangential wavevector ``Q``.

For one plane wave ``(omega, kappa)`` of the beam frame, ``k = (kappa, k_z^a)`` and
``K = R^T k``; ``Q = (K_x, K_y)`` is conserved at both faces and ``K_z^a = K_z`` is the
outside medium's axial wavenumber along ``n_hat``. Then (SEP 62 section 4.7)

    J = P^-1 T_out diag(exp(i K_zj d)) T_in P ,

with ``T_in``, ``T_out`` the face maps of :func:`~solprop.crystal.face.face_maps` and
``P`` the map from the beam-frame transverse field ``(E_x, E_y)`` of the plane wave,
through its full vector ``E_z = -(kappa . E_perp) / k_z^a``, to its s/p field
amplitudes relative to ``n_hat``. The equal-flux factors of the two faces cancel,
because the two outside media are the same; ``P`` acts on field amplitudes.

**What J relates (face to face, no air).** The input is the beam-frame plane through
the point where the beam's axis meets the entrance face (the origin); the output is
the beam-frame plane through the exit-face point ``d n_hat``, with its transverse
origin at that point. On both planes the field is the outside field extended by its
plane waves (exact for an infinite slab between equal media, also where the plane
cuts the glass). ``J`` holds no air: the output plane is ``d n_hat_z`` downstream of
the input and laterally offset by ``d n_hat_perp``. Untilted, ``J`` is the plate's
full propagation over ``d``. In window coordinates of the input plane (transverse
origin on the input axis), the output field is ``J exp(-i kappa . n_hat_perp d)``,
which equals the excess over air ``J exp(-i K_z^a d)`` followed by free space over
``d n_hat_z`` (:mod:`solprop.coupling.plate`).

**Conventions.** Everything is in the optics convention, ``exp(i (k . r - omega t))``,
with ``kappa`` the physical transverse wavevector. On stored arrays (kernel
convention, ``k^(s) = -kappa``) the caller evaluates ``J`` at ``kappa = -k^(s)`` and
applies its elementwise complex conjugate (:mod:`solprop.coupling.plate`).
"""

import math
from dataclasses import dataclass

import numpy as np
from jaxtyping import Bool, Complex, Float, Inexact

from solprop.constants import C
from solprop.crystal.branches import masked_branches
from solprop.crystal.face import (
    FaceModel,
    branch_vectors,
    face_maps,
    outside_vectors,
    sp_frame,
)
from solprop.crystal.uniaxial import uniaxial_branches
from solprop.exceptions import CrystalError

__all__ = [
    "PlateTransfer",
    "eigen_axes",
    "plate_transfer",
    "tilt_rotation",
]


def tilt_rotation(axis: tuple[float, float], angle: float) -> Float[np.ndarray, "3 3"]:
    """Return the rotation by `angle` about a transverse axis, right-handed.

    Parameters
    ----------
    axis : tuple of float
        The tilt axis's ``(x, y)`` components in the beam frame; normalised here.
    angle : float
        The tilt angle in rad.

    Returns
    -------
    numpy.ndarray
        ``R``, shape (3, 3): its columns are the plate frame's axes in beam
        coordinates; the plate's normal is ``R[:, 2]``.

    Raises
    ------
    CrystalError
        If the axis is zero or not finite, or the angle is not finite.

    Examples
    --------
    >>> import numpy as np
    >>> from solprop.crystal.plate import tilt_rotation
    >>> np.round(tilt_rotation((0.0, 1.0), np.pi / 6)[:, 2], 6).tolist()
    [0.5, 0.0, 0.866025]
    """
    a_x, a_y = (float(axis[0]), float(axis[1]))
    size = math.hypot(a_x, a_y)
    if not (math.isfinite(size) and size > 0.0 and math.isfinite(angle)):
        msg = f"a tilt needs a nonzero finite axis and angle, got {axis!r}, {angle!r}"
        raise CrystalError(msg)
    unit = np.array([a_x / size, a_y / size, 0.0])
    cross = np.array(
        [[0.0, -unit[2], unit[1]], [unit[2], 0.0, -unit[0]], [-unit[1], unit[0], 0.0]]
    )
    return (
        math.cos(angle) * np.eye(3)
        + math.sin(angle) * cross
        + (1.0 - math.cos(angle)) * np.outer(unit, unit)
    )


@dataclass(frozen=True)
class PlateTransfer:
    """A plate's transfer on an array of samples.

    Attributes
    ----------
    jones : numpy.ndarray
        ``J`` in the optics convention, acting on the beam-frame ``(E_x, E_y)``,
        shape (..., 2, 2); zero where `live` is False.
    phase : numpy.ndarray
        ``K_zj d`` per branch, rad, shape (..., 2): the full phase through the
        plate, face to face; branch 0 is the slow one (larger ``K_zj``). Zero where
        `live` is False.
    forward : numpy.ndarray
        ``P``, beam-frame ``(E_x, E_y)`` to plate (s, p) field amplitudes, shape
        (..., 2, 2), real.
    middle : numpy.ndarray
        ``M = T_out diag(exp(i phase)) T_in`` on plate (s, p) amplitudes, shape
        (..., 2, 2); unitary for reflectionless faces. The vector-flux transmittance
        of an input ``e`` is ``|M P e|^2 / |P e|^2``.
    axes : numpy.ndarray
        Each branch's electric field direction projected on the beam's transverse
        plane and normalised, shape (..., 2, 2), columns the branches; zero for an
        isotropic plate and off `live`.
    live : numpy.ndarray
        Where the outside medium and the plate both propagate the sample, and the
        sample is on SEP 8's mask, shape (...).
    facing : numpy.ndarray
        Where the wave outside travels towards the entrance face, ``K_z > 0``, shape
        (...). A propagating wave off it meets the plate's other face, and is not
        `live`; an evanescent one counts as facing.
    entrance : numpy.ndarray
        ``T_in``, plate (s, p) amplitudes to equal-flux branch amplitudes, shape
        (..., 2, 2).
    delay : numpy.ndarray or None
        ``d phi_j / d omega`` at fixed ``kappa``, s, shape (..., 2), with ``phi_j =
        K_zj d - kappa . n_hat_perp d``: each branch's own group delay between the
        two planes. None unless the group permittivity was given.
    shift : numpy.ndarray or None
        ``-d phi_j / d kappa``, m, shape (..., 2, 2), branches by (x, y): each
        branch's own displacement in the input's window coordinates. None likewise.
    """

    jones: Complex[np.ndarray, "... 2 2"]
    phase: Float[np.ndarray, "... 2"]
    forward: Float[np.ndarray, "... 2 2"]
    middle: Complex[np.ndarray, "... 2 2"]
    axes: Float[np.ndarray, "... 2 2"]
    live: Bool[np.ndarray, "..."]
    facing: Bool[np.ndarray, "..."]
    entrance: Inexact[np.ndarray, "... 2 2"]
    delay: Float[np.ndarray, "... 2"] | None = None
    shift: Float[np.ndarray, "... 2 2"] | None = None


def _ray(
    electric: np.ndarray,
    wave: tuple[np.ndarray, np.ndarray, np.ndarray],
    omega: np.ndarray,
    displaced: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Return each branch's ray slopes and delay per depth from its group velocity.

    For a lossless branch of field :math:`\mathbf e`, :math:`\mathbf h=\mathbf
    K\times\mathbf e/\omega\mu_0`, the group velocity is the energy flux over the
    energy density: :math:`-\partial K_z/\partial\mathbf Q=\mathbf S_\perp/S_z` and
    :math:`\partial K_z/\partial\omega=(\varepsilon_0\mathbf e\cdot
    \partial_\omega(\omega\varepsilon)\mathbf e+\mu_0h^2)/2S_z`, exact and with no
    difference taken between branches.

    - ``electric``: real fields, shape (..., 3, 2), any scale.
    - ``wave``: ``Q_x``, ``Q_y`` (shape (...)) and the roots, shape (..., 2).
    - ``displaced``: ``d(omega eps)/d(omega) e``, the shape of `electric`.
    - Returns: ``dx/dz, dy/dz``, shape (..., 2, 2) with the branches first, and
      ``dK_z/domega``, s/m, shape (..., 2).
    """
    e = np.swapaxes(electric, -1, -2)  # (..., branch, 3)
    q_x, q_y, roots = wave
    k = np.stack([*np.broadcast_arrays(q_x[..., None], q_y[..., None], roots)], -1)
    # In units of eps_0: S -> (k (e.e) - e (e.k)) c^2 / omega, mu_0 h^2 -> |k x e|^2
    # c^2 / omega^2.
    square = np.sum(e * e, axis=-1)
    along = np.sum(e * k, axis=-1)
    scale = C**2 / omega[..., None]
    flux = (k * square[..., None] - e * along[..., None]) * scale[..., None]
    magnetic = (np.sum(k * k, axis=-1) * square - along**2) * scale / omega[..., None]
    electric_part = np.sum(e * np.swapaxes(displaced, -1, -2), axis=-1)
    axial = np.where(flux[..., 2] > 0.0, flux[..., 2], 1.0)
    return flux[..., :2] / axial[..., None], (electric_part + magnetic) / (2 * axial)


def _moves(
    slope: np.ndarray,
    per_depth: np.ndarray,
    wave: np.ndarray,
    axial_delay: np.ndarray,
    rotation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return each branch's delay and window displacement per unit thickness.

    The derivatives of :func:`_ray` are at fixed plate-frame ``Q``; these are at fixed
    beam-frame ``kappa``, where the beam's ``k_z``, and with it ``Q = R^T k``, moves
    with ``omega`` and ``kappa``.

    - ``wave``: the beam-frame ``k``, shape (..., 3); ``axial_delay``: ``dk_z/domega``.
    """
    tilt = slope @ rotation[2, :2]
    steer = wave[..., None, :2] / wave[..., None, 2:]
    delay = per_depth - tilt * axial_delay[..., None]
    shift = slope @ rotation[:2, :2].T - tilt[..., None] * steer + rotation[:2, 2]
    return delay, shift


def _displaced(
    electric: np.ndarray,
    group: np.ndarray,
    optic_axis: np.ndarray | None,
) -> np.ndarray:
    """Return ``d(omega eps)/d(omega) e``; an `optic_axis` marks a uniaxial `group`."""
    if optic_axis is None:
        return group @ electric
    along = optic_axis[:, None] * (optic_axis @ electric)[..., None, :]
    ordinary, extraordinary = group[..., 0, None, None], group[..., 1, None, None]
    return ordinary * (electric - along) + extraordinary * along


def _crystal_branches(
    permittivity: np.ndarray | None,
    uniaxial: np.ndarray | None,
    optic_axis: np.ndarray | None,
    samples: tuple[np.ndarray, np.ndarray, np.ndarray],
    **thresholds: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a crystal's mask, forward roots and electric vectors, slow first.

    A uniaxial crystal in closed form, any other by SEP 8's solver; `samples` holds
    ``omega`` and the tangential wavevector, `thresholds` the mask's two.
    """
    if uniaxial is not None:
        assert optic_axis is not None
        return uniaxial_branches(
            uniaxial[..., 0], uniaxial[..., 1], optic_axis, *samples, **thresholds
        )
    assert permittivity is not None
    tensor = np.broadcast_to(permittivity, (*samples[0].shape, 3, 3))
    table = masked_branches(tensor, *samples, **thresholds)
    return table.admitted, table.branches.k_z, table.branches.electric


def plate_transfer(  # noqa: PLR0915 - one pass over the transfer's parts
    omega: Float[np.ndarray, "..."],
    kappa_x: Float[np.ndarray, "..."],
    kappa_y: Float[np.ndarray, "..."],
    *,
    outside_index: Float[np.ndarray, "..."] | float,
    thickness: float,
    rotation: Float[np.ndarray, "3 3"],
    model: FaceModel,
    permittivity: Float[np.ndarray, "... 3 3"] | None = None,
    inside_index: Float[np.ndarray, "..."] | None = None,
    uniaxial: Float[np.ndarray, "... 2"] | None = None,
    optic_axis: Float[np.ndarray, "3"] | None = None,
    group: tuple[np.ndarray, np.ndarray] | None = None,
    separation_margin: float = 1e-3,
    cutoff_fraction: float = 0.05,
) -> PlateTransfer:
    """Return a plate's face-to-face Jones matrix per sample (module docstring).

    The phase is the full ``K_zj d`` through the plate, with no outside medium
    subtracted: the output plane is the beam-frame plane through the exit-face point
    ``d n_hat``, its transverse origin at that point.

    Parameters
    ----------
    omega : numpy.ndarray
        Angular frequency, rad/s, positive, shape (...).
    kappa_x, kappa_y : numpy.ndarray
        The physical transverse wavevector in the beam frame, rad/m, shape (...).
    outside_index : numpy.ndarray
        The outside medium's real positive index, shape (...).
    thickness : float
        ``d`` in m, along the plate's normal.
    rotation : numpy.ndarray
        ``R`` of :func:`tilt_rotation` (the identity for an untilted plate).
    model : {"reflectionless", "fresnel"}
        The faces' model.
    permittivity : numpy.ndarray or None
        A crystal plate's relative permittivity in the plate frame, shape
        (..., 3, 3), real symmetric.
    inside_index : numpy.ndarray or None
        An isotropic plate's real index, shape (...).
    uniaxial : numpy.ndarray or None
        A uniaxial plate's ordinary and extraordinary relative permittivities, shape
        (..., 2), solved in closed form
        (:func:`~solprop.crystal.uniaxial.uniaxial_branches`). Exactly one of
        `permittivity`, `inside_index` and `uniaxial` is given.
    optic_axis : numpy.ndarray or None
        The optic axis of a `uniaxial` plate, a unit vector in the plate frame.
    group : tuple of numpy.ndarray or None
        ``d(omega eps)/d(omega)`` of the plate, in the form of the permittivity given
        (a scalar permittivity for `inside_index`), and the outside medium's group
        index, shape (...). With them each branch's `delay` and `shift` are returned.
    separation_margin, cutoff_fraction : float
        SEP 8's mask thresholds (:func:`~solprop.crystal.branches.masked_branches`).

    Returns
    -------
    PlateTransfer
        The transfer, live mask and per-branch phases.

    Raises
    ------
    CrystalError
        If not exactly one of `permittivity`, `inside_index` and `uniaxial` is
        given, or `uniaxial` and `optic_axis` are not given together.
    """
    given = sum(v is not None for v in (permittivity, inside_index, uniaxial))
    if given != 1 or (uniaxial is None) != (optic_axis is None):
        msg = (
            "give one of a crystal plate's permittivity, an isotropic plate's index "
            "and a uniaxial plate's principal permittivities with its optic axis"
        )
        raise CrystalError(msg)
    omega, kappa_x, kappa_y, n_a = np.broadcast_arrays(
        *(
            np.asarray(v, dtype=np.float64)
            for v in (omega, kappa_x, kappa_y, outside_index)
        )
    )
    wavenumber = n_a * omega / C
    k_z_squared = wavenumber**2 - kappa_x**2 - kappa_y**2
    live = k_z_squared > 0.0
    k_z = np.sqrt(np.where(live, k_z_squared, 1.0))
    wave = np.stack([kappa_x, kappa_y, k_z], axis=-1)
    plate_wave = wave @ rotation  # K = R^T k, row-vector form
    q_x, q_y, k_z_plate = plate_wave[..., 0], plate_wave[..., 1], plate_wave[..., 2]
    facing = ~live | (k_z_plate > 0.0)
    live &= facing
    outside, _, outside_live = outside_vectors(n_a, omega, q_x, q_y)
    live &= outside_live
    if inside_index is not None:
        n_in = np.broadcast_to(np.asarray(inside_index, np.float64), omega.shape)
        inside, _, inside_live = outside_vectors(n_in, omega, q_x, q_y)
        live &= inside_live
        root = np.sqrt(np.where(live, (n_in * omega / C) ** 2 - q_x**2 - q_y**2, 1.0))
        roots = np.stack([root, root], axis=-1)
        axes = np.zeros((*omega.shape, 2, 2))
        electric = None
    else:
        admitted, roots, electric = _crystal_branches(
            permittivity,
            uniaxial,
            optic_axis,
            (omega, q_x, q_y),
            separation_margin=separation_margin,
            cutoff_fraction=cutoff_fraction,
        )
        live &= admitted
        inside = branch_vectors(electric, roots, omega, q_x, q_y)
        transverse = (rotation @ electric)[..., :2, :]
        size = np.linalg.norm(transverse, axis=-2, keepdims=True)
        axes = np.where(size > 0.0, transverse / np.where(size > 0, size, 1.0), 0.0)
    maps = face_maps(outside, inside, live, model)
    phase = np.where(live[..., None], roots * thickness, 0.0)
    middle = maps.exit @ (np.exp(1j * phase)[..., :, None] * maps.entrance)
    # P: beam (E_x, E_y) -> full E (beam) -> plate frame -> plate (s, p).
    s_hat, q_hat = sp_frame(q_x, q_y)
    safe_k = np.where(live, wavenumber, 1.0)
    cos_theta = np.where(live, k_z_plate / safe_k, 1.0)
    sin_theta = np.where(live, np.hypot(q_x, q_y) / safe_k, 0.0)
    rows = np.stack(
        [
            np.stack([s_hat[..., 0], s_hat[..., 1], np.zeros_like(cos_theta)], -1),
            np.stack(
                [cos_theta * q_hat[..., 0], cos_theta * q_hat[..., 1], -sin_theta], -1
            ),
        ],
        axis=-2,
    )  # (..., 2, 3) in the plate frame
    lift = np.zeros((*omega.shape, 3, 2))
    lift[..., 0, 0] = 1.0
    lift[..., 1, 1] = 1.0
    lift[..., 2, 0] = -kappa_x / k_z
    lift[..., 2, 1] = -kappa_y / k_z
    forward = rows @ (rotation.T @ lift)  # (..., 2, 2)
    backward = (rotation @ np.swapaxes(rows, -1, -2))[..., :2, :]
    jones = backward @ middle @ forward
    dead = ~live[..., None, None]
    delay = shift = None
    if group is not None:
        if electric is None:
            slope = np.stack([q_x, q_y], axis=-1)[..., None, :] / roots[..., None]
            assert inside_index is not None
            # K_z^2 = eps omega^2 / c^2 - Q^2, and d(omega^2 eps) = omega (eps + D).
            total = np.asarray(inside_index, np.float64) ** 2 + group[0]
            per_depth = (total * omega / C**2)[..., None] / (2 * roots)
        else:
            moved = _displaced(electric, group[0], optic_axis)
            slope, per_depth = _ray(electric, (q_x, q_y, roots), omega, moved)
        delay, shift = _moves(
            slope, per_depth, wave, wavenumber * group[1] / (C * k_z), rotation
        )
        delay = np.where(live[..., None], thickness * delay, 0.0)
        shift = np.where(dead, 0.0, thickness * shift)
    return PlateTransfer(
        jones=np.where(dead, 0.0, jones),
        phase=phase,
        forward=np.where(dead, 0.0, forward),
        middle=np.where(dead, 0.0, middle),
        axes=np.where(dead, 0.0, axes),
        live=live,
        facing=facing,
        entrance=np.where(dead, 0.0, maps.entrance),
        delay=delay,
        shift=shift,
    )


def eigen_axes(axes: Float[np.ndarray, "2 2"]) -> Float[np.ndarray, "2 2"]:
    """Return the orthonormal eigen-axes ``R(psi)`` of a plate at its central column.

    From the branches' transverse field directions at ``kappa = 0``
    (:attr:`PlateTransfer.axes`): column 0 is the slow branch's, column 1 the
    orthogonal direction, completing a proper rotation. An isotropic plate (zero
    axes) returns the identity.

    Parameters
    ----------
    axes : numpy.ndarray
        :attr:`PlateTransfer.axes` at one central sample, shape (2, 2).

    Returns
    -------
    numpy.ndarray
        Shape (2, 2), columns the slow and fast axes in the beam's ``(x, y)``.
    """
    first = np.asarray(axes, dtype=np.float64)[:, 0]
    size = float(np.linalg.norm(first))
    if size == 0.0:
        return np.eye(2)
    first = first / size
    return np.stack([first, np.array([-first[1], first[0]])], axis=-1)
