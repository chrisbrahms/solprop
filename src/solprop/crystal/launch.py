# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The input field of a crystal run, stated by branch or by laboratory field (SEP 8).

A :class:`CrystalLaunch` says what light enters the crystal (SEP 8 section 5.2); it
holds no array. Its realisation on a run's grid and branch tables is
:func:`solprop.translate.crystal_launch.crystal_launch_state`. Each
:class:`LaunchMember` is one beam, launched one of two ways:

- **on one branch**, named by a polarisation label
  (:data:`~solprop.crystal.labels.BranchLabel`: "ordinary", "extraordinary",
  "in_plane", "out_of_plane") or by its root order ("slow" or "fast"): the beam's
  scalar shape is put on that branch at every sample, keeping the branch's own
  frequency-dependent polarisation (section 6.3 part 2). The label is turned into a
  root at each frequency at ``q = 0`` and used for every column;
- **as laboratory fields**: the beam's two optics-convention Jones components are the
  laboratory ``x`` and ``y`` fields inside the crystal, projected on the two forward
  branches at each sample by the 2 x 2 inverse of the ``x`` and ``y`` rows of the
  branch field map.

The beam is a :class:`~solprop.pulses.SpatialPulse` on a line or Cartesian grid, and a
temporal :class:`~solprop.pulses.Pulse` on the plane wave. What each member requests is
its **energy**, in the grid's transverse measure: J on a Cartesian grid, J/m on a line
and J/m^2 (a fluence) on the plane wave, read from the energy of its temporal
pulse's built spectrum, as :class:`~solprop.pulses.SpatialPulse` reads it. The
realisation scales each member alone to the equal-flux energy
``(eps0 c / 2) sum |a|^2`` of its branch amplitudes (section 4.4): the time-integrated
axial Poynting flux. A member's field off the crystal's sample mask (outside the
active band, below cutoff, evanescent) or outside the product box is zeroed. The
share of the member's in-band norm so removed is judged against the launch budget in
force, the larger of the budget the caller states and
:func:`~solprop.pulses.rounding_share`, and refused beyond it; spectrum outside the
active band is cut and not judged. Each member is then rescaled to its requested
energy, so the launched energy is the request
(:func:`~solprop.translate.crystal_launch.crystal_launch_state`). A temporal pulse
whose request is not an energy (a
:class:`~solprop.pulses.ShapedPulse` given ``peak_power``, or a
:class:`~solprop.pulses.CWPulse`) is refused by name.

The launch lies **inside** the crystal, at its entrance plane: no Fresnel factor of a
crossing from outside is applied. As for :class:`~solprop.pulses.SpatialPulse` on the
free-space route, a beam's `tilt` and `displacement` are applied at the launch plane,
after `propz`: the beam's centre enters at `displacement`, and `propz` carries the
centred, untilted waist to the launch plane by each branch's own linear operator, so
that a negative `propz` puts the waist at ``z = -propz`` inside the crystal. The waist
lies where the physics puts it: an extraordinary beam's is displaced from the
ordinary one's by the walk-off over ``|propz|``. `tilt` is the internal wave-normal
angle, the same on every branch: a branch's transverse wavenumber is
``n_j(s) (omega / c) sin(tilt)``, with ``n_j(s)`` its phase index along the requested
wave normal ``s`` (Fresnel's wave-normal equation in the laboratory frame, in or out
of a principal plane), so one tilt gives transverse wavenumbers in the ratio
``q_e / q_o = n_e(s) / n_o``, and an extraordinary beam moves at ``tan(tilt)`` plus
its walk-off. A laboratory-field member takes no tilt.

The run's moving frame defaults, in :meth:`Simulation.from_crystal
<solprop.driver.simulation.Simulation.from_crystal>`, to the branch of a launch of
one labelled member (:attr:`CrystalLaunch.single_label`) at the grid's reference
wavelength; any other launch states its frame.
"""

import cmath
import math
import numbers
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Literal, cast, get_args

import numpy as np

from solprop._display import Displayed, line
from solprop.coupling.plane import FieldPlane, _quantised
from solprop.crystal.face import FaceModel
from solprop.crystal.labels import BranchLabel
from solprop.exceptions import CrystalError
from solprop.pulses import (
    CWPulse,
    PlanarPulse,
    Pulse,
    PulseSum,
    ShapedPulse,
    SpatialPulse,
    SpatialPulseSum,
)
from solprop.spatial import SpatialMedium

__all__ = [
    "CrystalLaunch",
    "ExternalBeam",
    "LaunchLabel",
    "LaunchMember",
    "PlaneLaunch",
    "TiltModel",
    "member_text",
]

type LaunchLabel = BranchLabel | Literal["slow", "fast"]
"""The branch of a labelled launch member: a polarisation label or a root order."""

_LABELS: tuple[str, ...] = (
    *get_args(BranchLabel.__value__),
    "slow",
    "fast",
)
"""Every accepted label, polarisation labels first."""


type TiltModel = Literal["frame", "screen"]
"""How an outside beam's tilt is put on the face (SEP 62 section 6.4)."""


@dataclass(frozen=True)
class ExternalBeam:
    """How a member launched from outside the crystal crosses its entrance face.

    Attributes
    ----------
    angle : tuple of float
        The external direction, two tilts ``(theta_x, theta_y)`` in rad: the beam's
        axis is ``(sin(theta_x), sin(theta_y), sqrt(1 - sin^2(theta_x) -
        sin^2(theta_y)))`` in the outside medium. A positive tilt puts the content
        at physical ``q > 0``, stored ``k^(s) < 0``.
    polarisation : str or tuple of complex
        "s" or "p" of the beam's central plane of incidence (at normal incidence
        "s" is ``y`` and "p" is ``x``), or an optics-convention Jones vector in
        the beam's own transverse axes: the laboratory ``x`` and ``y`` carried by
        the least rotation from ``z`` to the beam's axis.
    outside : SpatialMedium
        The homogeneous lossless medium before the face. The member's energy is
        measured there, in the vector flux, before the face.
    model : str
        The face: "reflectionless" or "fresnel".
    tilt_model : str
        "frame" (default): the beam built in its own frame, its waist normal to
        its axis, mapped exactly per plane wave with the Jacobian
        ``k'_z / k_z``; Gaussian beams (``m = 1``) only. "screen": the same
        profile, its waist normal to the axis too, read on the face plane and tilted by
        the paraxial screen
        ``exp(-i n omega / c (x sin(theta_x) + y sin(theta_y)))``; for a
        super-Gaussian only, and refused where its field error exceeds the run's
        launch budget.
    """

    angle: tuple[float, float]
    polarisation: Literal["s", "p"] | tuple[complex, complex]
    outside: SpatialMedium
    model: FaceModel
    tilt_model: TiltModel = "frame"

    def __post_init__(self) -> None:
        """Refuse a direction, polarisation, model or tilt model that is not one."""
        angle = tuple(float(value) for value in self.angle)
        sines = [math.sin(value) for value in angle]
        if (
            len(angle) != 2
            or not all(math.isfinite(value) for value in angle)
            or any(abs(value) >= math.pi / 2 for value in angle)
            or sines[0] ** 2 + sines[1] ** 2 >= 1.0
        ):
            msg = (
                "angle must be two finite tilts below pi/2 in magnitude with "
                f"sin^2(theta_x) + sin^2(theta_y) < 1, got {self.angle!r}"
            )
            raise CrystalError(msg)
        object.__setattr__(self, "angle", angle)
        if isinstance(self.polarisation, str):
            if self.polarisation not in {"s", "p"}:
                msg = (
                    "polarisation must be 's', 'p' or a Jones vector, got "
                    f"{self.polarisation!r}"
                )
                raise CrystalError(msg)
        else:
            components = _two_components(self.polarisation)
            if components is None or not any(components):
                msg = (
                    "a Jones polarisation needs two finite components, not both zero, "
                    f"got {self.polarisation!r}"
                )
                raise CrystalError(msg)
            object.__setattr__(self, "polarisation", components)
        if self.model not in {"reflectionless", "fresnel"}:
            msg = f"model must be 'reflectionless' or 'fresnel', got {self.model!r}"
            raise CrystalError(msg)
        if self.tilt_model not in {"frame", "screen"}:
            msg = f"tilt_model must be 'frame' or 'screen', got {self.tilt_model!r}"
            raise CrystalError(msg)


@dataclass(frozen=True, eq=False)
class PlaneLaunch:
    """A field plane launched as given through the entrance face (SEP 62 5.3, 4.8).

    Build it with :meth:`CrystalLaunch.plane`, which forms the recorded parts. The
    plane is held for the realisation and left out of the run's record: what the
    record (and so the configuration hash) holds is the face, the plane's
    provenance, reference and geometry, and a digest of its samples rounded as
    :func:`~solprop.coupling.plane.basis_identity` rounds its tables (SEP 62
    section 6.6, option A).

    Attributes
    ----------
    plane : FieldPlane
        A Cartesian (or line) plane in the outside medium, optics convention.
    model : str
        The entrance face: "reflectionless" or "fresnel".
    outside : SpatialMedium
        The face's outside medium: the plane's own medium.
    source : collections.abc.Mapping
        The plane's provenance record.
    reference : collections.abc.Mapping
        The plane's reference record: the receiving run's time origin.
    digest : str
        SHA-256 of the samples' real and imaginary parts rounded to 40 bits.
    geometry : collections.abc.Mapping
        The plane's geometry record: its path origin, normal and axes, which place
        it in the run's laboratory frame, and its held shift, which says where in
        that frame the window's content lies (SEP 62 Q3). Two planes with equal
        samples but another path or held shift launch another state.
    """

    plane: FieldPlane = field(metadata={"record": False}, repr=False)
    model: FaceModel
    outside: SpatialMedium
    source: Mapping[str, object]
    reference: Mapping[str, object]
    digest: str
    geometry: Mapping[str, object]

    @classmethod
    def of(cls, plane: FieldPlane, model: FaceModel) -> "PlaneLaunch":
        """Return the launch of `plane` through a face of `model`, its record formed.

        Parameters
        ----------
        plane : FieldPlane
            The plane.
        model : str
            "reflectionless" or "fresnel".

        Returns
        -------
        PlaneLaunch
            The launch.

        Raises
        ------
        CrystalError
            If `plane` is not a Cartesian plane with a medium, or `model` is not
            one.
        """
        if not isinstance(plane, FieldPlane) or plane.kind != "cartesian":
            msg = (
                "a crystal launches a Cartesian (or line) field plane through its "
                f"entrance face, got {plane!r}; a radial plane is first put on the "
                "run's grid with solprop.coupling.to_cartesian"
            )
            raise CrystalError(msg)
        if plane.medium is None:
            msg = (
                "the plane's medium is the entrance face's outside medium, and this "
                "plane carries none"
            )
            raise CrystalError(msg)
        if model not in {"reflectionless", "fresnel"}:
            msg = f"model must be 'reflectionless' or 'fresnel', got {model!r}"
            raise CrystalError(msg)
        samples = np.asarray(plane.samples, dtype=np.complex128)
        digest = _quantised(np.stack([np.real(samples), np.imag(samples)]))
        return cls(
            plane,
            model,
            plane.medium,
            plane.provenance.record(),
            plane.reference.record(),
            f"{samples.shape}:{digest}",
            {
                "origin": list(plane.geometry.origin),
                "normal": list(plane.geometry.normal),
                "x_axis": list(plane.geometry.x_axis),
                "held": list(plane.geometry.held),
            },
        )


@dataclass(frozen=True, eq=False)
class LaunchMember:
    """One beam of a :class:`CrystalLaunch`, on a branch or as laboratory fields.

    Build members through :class:`CrystalLaunch`'s constructors; a member made
    directly is checked alike. Two members compare by identity.

    Attributes
    ----------
    beam : SpatialPulse or Pulse
        The beam: a :class:`~solprop.pulses.SpatialPulse` for a line or Cartesian
        grid, a temporal pulse for the plane wave. Its temporal pulse's energy is
        the member's requested energy (J, J/m or J/m^2 by grid).
    label : str or None
        The branch the beam is launched on ("ordinary", "extraordinary",
        "in_plane", "out_of_plane", "slow" or "fast"), or None for laboratory
        ``x``/``y`` fields.
    jones : tuple of complex or None
        For laboratory fields, the optics-convention ``(x, y)`` components: a
        spatial beam's own two-component Jones vector, or the one given beside a
        temporal pulse. None for a labelled member.
    external : ExternalBeam or None
        For a member launched from outside through the entrance face, how it
        crosses; its label and jones are then None. None for an inside member.
    plane : PlaneLaunch or None
        For a member launched from a field plane, used as given; its beam, label,
        jones and external are then None.

    Raises
    ------
    CrystalError
        Naming the beam, label or polarisation, if a check of
        :class:`CrystalLaunch` fails.

    Examples
    --------
    >>> from solprop.crystal.launch import LaunchMember
    >>> from solprop.pulses import GaussianPulse
    >>> pulse = GaussianPulse(wavelength=1030e-9, fwhm=50e-15, energy=1.0)
    >>> LaunchMember(pulse, "ordinary").label
    'ordinary'
    """

    beam: SpatialPulse | Pulse | None
    label: LaunchLabel | None
    jones: tuple[complex, complex] | None = None
    external: ExternalBeam | None = None
    plane: PlaneLaunch | None = None

    def __post_init__(self) -> None:  # noqa: PLR0912 - prototype: one more kind
        """Refuse a beam, label or polarisation the launch cannot carry."""
        beam = self.beam
        if self.plane is not None or beam is None:
            if not isinstance(self.plane, PlaneLaunch) or any(
                part is not None
                for part in (beam, self.label, self.jones, self.external)
            ):
                msg = (
                    "a member launched from a field plane holds a PlaneLaunch and no "
                    "beam, label, jones or external; any other member holds a beam"
                )
                raise CrystalError(msg)
            return
        if isinstance(beam, SpatialPulseSum):
            msg = (
                "a launch member is one beam, got a SpatialPulseSum: give each beam as "
                "its own member and add the launches (CrystalLaunch + CrystalLaunch)"
            )
            raise CrystalError(msg)
        if isinstance(beam, PlanarPulse):
            msg = (
                "a PlanarPulse launches into a planar guide, not a crystal: give a "
                "SpatialPulse on a line or Cartesian grid"
            )
            raise CrystalError(msg)
        # Pulse is a protocol of one method: what it checks, read directly.
        if not callable(getattr(beam, "build", None)):
            msg = (
                "beam must be a SpatialPulse or a temporal Pulse, got "
                f"{type(beam).__name__}"
            )
            raise CrystalError(msg)
        spatial = isinstance(beam, SpatialPulse)
        temporal = beam.temporal if isinstance(beam, SpatialPulse) else beam
        _refuse_non_energy(temporal)
        if self.external is not None:
            _refuse_external(self)
            return
        if self.label is not None:
            if self.label not in _LABELS:
                msg = f"label must be one of {_LABELS!r} or None, got {self.label!r}"
                raise CrystalError(msg)
            if self.jones is not None:
                msg = (
                    f"a member on the {self.label!r} branch takes that branch's own "
                    f"polarisation: jones must be None, got {self.jones!r}"
                )
                raise CrystalError(msg)
            if spatial and len(cast("SpatialPulse", beam).jones) != 1:
                msg = (
                    f"a member on the {self.label!r} branch takes a scalar beam: its "
                    "SpatialPulse jones must have one component (a phase), got "
                    f"{cast('SpatialPulse', beam).jones!r}"
                )
                raise CrystalError(msg)
            return
        components = None if self.jones is None else _two_components(self.jones)
        if (
            components is None
            or not all(cmath.isfinite(value) for value in components)
            or not any(components)
        ):
            msg = (
                "a laboratory-field member needs the (x, y) components of its "
                "polarisation: jones must hold two finite components, not both "
                f"zero, got {self.jones!r}"
            )
            raise CrystalError(msg)
        if spatial and tuple(map(complex, cast("SpatialPulse", beam).jones)) != (
            components
        ):
            msg = (
                "a laboratory-field member's jones must be its SpatialPulse's own, "
                f"{cast('SpatialPulse', beam).jones!r}, got {self.jones!r}"
            )
            raise CrystalError(msg)
        if spatial and any(cast("SpatialPulse", beam).tilt):
            msg = (
                "a laboratory-field member takes no tilt, got tilt="
                f"{cast('SpatialPulse', beam).tilt!r}: a tilted beam is launched on a "
                "branch (CrystalLaunch.branch), each with its own wavenumber"
            )
            raise CrystalError(msg)


@dataclass(frozen=True, eq=False)
class CrystalLaunch(Displayed):
    """The light launched into a crystal: beams on branches or as laboratory fields.

    A launch of one or more :class:`LaunchMember`, built with :meth:`branch` (or its
    shorthands :meth:`ordinary`, :meth:`extraordinary`, :meth:`slow` and
    :meth:`fast`) and :meth:`fields`, and combined with ``+``. Each member is
    normalised to its own requested energy (module docstring); members on one branch
    with overlapping spectra then interfere, as fields do. Two launches compare by
    identity.

    Attributes
    ----------
    members : tuple of LaunchMember
        The beams, at least one.

    Raises
    ------
    CrystalError
        If there is no member or a member is not a :class:`LaunchMember`.

    Examples
    --------
    >>> from solprop.crystal import CrystalLaunch
    >>> from solprop.pulses import GaussianPulse, SpatialPulse
    >>> pump = SpatialPulse(
    ...     GaussianPulse(wavelength=1030e-9, fwhm=50e-15, energy=1e-6), 60e-6)
    >>> CrystalLaunch.ordinary(pump).single_label
    'ordinary'
    >>> seed = SpatialPulse(
    ...     GaussianPulse(wavelength=515e-9, fwhm=50e-15, energy=1e-8), 60e-6,
    ...     jones=(1.0, 1.0j))
    >>> both = CrystalLaunch.ordinary(pump) + CrystalLaunch.fields(seed)
    >>> len(both.members), both.single_label
    (2, None)
    """

    members: tuple[LaunchMember, ...]

    def __post_init__(self) -> None:
        """Refuse an empty launch and members of another type."""
        members = tuple(self.members)
        if not members:
            msg = "a CrystalLaunch needs at least one member, got none"
            raise CrystalError(msg)
        for member in members:
            if not isinstance(member, LaunchMember):
                msg = (
                    "members must be LaunchMember instances, got "
                    f"{type(member).__name__}"
                )
                raise CrystalError(msg)
        object.__setattr__(self, "members", members)

    @classmethod
    def branch(cls, label: LaunchLabel, beam: SpatialPulse | Pulse) -> "CrystalLaunch":
        """Return a launch of one beam on a named branch.

        Parameters
        ----------
        label : str
            The branch: "ordinary", "extraordinary", "in_plane", "out_of_plane",
            "slow" (root 0) or "fast" (root 1).
        beam : SpatialPulse or Pulse
            A scalar beam (a one-component Jones vector, which sets only its phase)
            or, on the plane wave, a temporal pulse.

        Returns
        -------
        CrystalLaunch
            The launch of one labelled member.

        Raises
        ------
        CrystalError
            As :class:`LaunchMember`.

        Examples
        --------
        >>> from solprop.crystal import CrystalLaunch
        >>> from solprop.pulses import GaussianPulse
        >>> pulse = GaussianPulse(wavelength=1030e-9, fwhm=50e-15, energy=1.0)
        >>> CrystalLaunch.branch("fast", pulse).single_label
        'fast'
        """
        return cls((LaunchMember(beam, label),))

    @classmethod
    def ordinary(cls, beam: SpatialPulse | Pulse) -> "CrystalLaunch":
        """Return a launch of one beam on the ordinary branch.

        Parameters
        ----------
        beam : SpatialPulse or Pulse
            As :meth:`branch`.

        Returns
        -------
        CrystalLaunch
            ``branch("ordinary", beam)``.

        Examples
        --------
        >>> from solprop.crystal import CrystalLaunch
        >>> from solprop.pulses import GaussianPulse
        >>> pulse = GaussianPulse(wavelength=1030e-9, fwhm=50e-15, energy=1.0)
        >>> CrystalLaunch.ordinary(pulse).members[0].label
        'ordinary'
        """
        return cls.branch("ordinary", beam)

    @classmethod
    def extraordinary(cls, beam: SpatialPulse | Pulse) -> "CrystalLaunch":
        """Return a launch of one beam on the extraordinary branch.

        Parameters
        ----------
        beam : SpatialPulse or Pulse
            As :meth:`branch`.

        Returns
        -------
        CrystalLaunch
            ``branch("extraordinary", beam)``.

        Examples
        --------
        >>> from solprop.crystal import CrystalLaunch
        >>> from solprop.pulses import GaussianPulse
        >>> pulse = GaussianPulse(wavelength=1030e-9, fwhm=50e-15, energy=1.0)
        >>> CrystalLaunch.extraordinary(pulse).members[0].label
        'extraordinary'
        """
        return cls.branch("extraordinary", beam)

    @classmethod
    def slow(cls, beam: SpatialPulse | Pulse) -> "CrystalLaunch":
        """Return a launch of one beam on the slow branch, root 0.

        Parameters
        ----------
        beam : SpatialPulse or Pulse
            As :meth:`branch`.

        Returns
        -------
        CrystalLaunch
            ``branch("slow", beam)``.

        Examples
        --------
        >>> from solprop.crystal import CrystalLaunch
        >>> from solprop.pulses import GaussianPulse
        >>> pulse = GaussianPulse(wavelength=1030e-9, fwhm=50e-15, energy=1.0)
        >>> CrystalLaunch.slow(pulse).members[0].label
        'slow'
        """
        return cls.branch("slow", beam)

    @classmethod
    def fast(cls, beam: SpatialPulse | Pulse) -> "CrystalLaunch":
        """Return a launch of one beam on the fast branch, root 1.

        Parameters
        ----------
        beam : SpatialPulse or Pulse
            As :meth:`branch`.

        Returns
        -------
        CrystalLaunch
            ``branch("fast", beam)``.

        Examples
        --------
        >>> from solprop.crystal import CrystalLaunch
        >>> from solprop.pulses import GaussianPulse
        >>> pulse = GaussianPulse(wavelength=1030e-9, fwhm=50e-15, energy=1.0)
        >>> CrystalLaunch.fast(pulse).members[0].label
        'fast'
        """
        return cls.branch("fast", beam)

    @classmethod
    def fields(
        cls,
        beam: SpatialPulse | Pulse,
        *,
        jones: tuple[complex, complex] | None = None,
    ) -> "CrystalLaunch":
        """Return a launch of one beam as laboratory ``x`` and ``y`` fields.

        The polarisation is optics-convention ``(x, y)``: a spatial beam's own
        two-component Jones vector, or, for a temporal pulse on the plane wave,
        which has none, the `jones` keyword. It is projected on the two forward
        branches at each sample (module docstring).

        Parameters
        ----------
        beam : SpatialPulse or Pulse
            A spatial beam with a two-component Jones vector and no tilt, or a
            temporal pulse.
        jones : tuple of complex or None, optional
            The ``(x, y)`` components for a temporal pulse; refused beside a
            spatial beam, which carries its own. Default None.

        Returns
        -------
        CrystalLaunch
            The launch of one laboratory-field member.

        Raises
        ------
        CrystalError
            If `jones` is missing for a temporal pulse, is not two numbers, or is
            given beside a spatial beam, and as :class:`LaunchMember`.

        Examples
        --------
        >>> from solprop.crystal import CrystalLaunch
        >>> from solprop.pulses import GaussianPulse
        >>> pulse = GaussianPulse(wavelength=1030e-9, fwhm=50e-15, energy=1.0)
        >>> CrystalLaunch.fields(pulse, jones=(1.0, 0.0)).members[0].jones
        (1.0, 0.0)
        """
        if isinstance(beam, SpatialPulse):
            if jones is not None:
                msg = (
                    "a SpatialPulse carries its own polarisation in its jones: the "
                    f"jones keyword must be None beside it, got {jones!r}"
                )
                raise CrystalError(msg)
            if len(beam.jones) != 2:
                msg = (
                    "a laboratory-field member needs the (x, y) components of its "
                    "polarisation: the SpatialPulse's jones must hold two finite "
                    f"components, got {beam.jones!r}"
                )
                raise CrystalError(msg)
            vector = (complex(beam.jones[0]), complex(beam.jones[1]))
        elif jones is None:
            msg = (
                "a temporal pulse has no polarisation: give the laboratory (x, y) "
                "components with jones=(x, y)"
            )
            raise CrystalError(msg)
        else:
            # Read once: an iterator given as jones is spent by its first reading.
            values: object = (
                tuple(cast("Iterable[object]", jones))
                if isinstance(jones, Iterable) and not isinstance(jones, str | bytes)
                else jones
            )
            if _two_components(values) is None:
                msg = (
                    "jones must hold the two (x, y) components of the polarisation, "
                    f"two numbers, got {values!r}"
                )
                raise CrystalError(msg)
            # Kept as given: the member's record shows the caller's values.
            vector = cast("tuple[complex, complex]", values)
        return cls((LaunchMember(beam, None, vector),))

    @classmethod
    def external(
        cls,
        beam: SpatialPulse | Pulse,
        *,
        angle: tuple[float, float],
        polarisation: Literal["s", "p"] | tuple[complex, complex],
        outside: SpatialMedium,
        model: FaceModel,
        tilt_model: TiltModel = "frame",
    ) -> "CrystalLaunch":
        """Return a launch of one beam from outside, through the entrance face.

        The beam lies in `outside` and is untilted, undisplaced only by its own
        `displacement`: its direction is `angle`. Its energy is measured in the
        outside medium, in the vector flux, before the face (SEP 62 section 4.5);
        what crosses is the request under a reflectionless face and the request less
        the reflection under a Fresnel one.

        Parameters
        ----------
        beam : SpatialPulse or Pulse
            A scalar spatial beam with no tilt, `propz` metres past its waist along its
            own axis at the face, or, on the plane wave
            (normal incidence only), a temporal pulse.
        angle : tuple of float
            The external tilts ``(theta_x, theta_y)``, rad (:class:`ExternalBeam`).
        polarisation : str or tuple of complex
            "s", "p" or a Jones vector in the beam's own transverse axes.
        outside : SpatialMedium
            The medium before the face.
        model : str
            "reflectionless" or "fresnel".
        tilt_model : str, optional
            "frame" (default) or "screen" (:class:`ExternalBeam`).

        Returns
        -------
        CrystalLaunch
            The launch of one external member.

        Raises
        ------
        CrystalError
            As :class:`ExternalBeam` and :class:`LaunchMember`.

        Examples
        --------
        >>> from solprop.crystal import CrystalLaunch
        >>> from solprop.pulses import GaussianPulse, SpatialPulse
        >>> from solprop.spatial import SpatialMedium
        >>> beam = SpatialPulse(
        ...     GaussianPulse(wavelength=800e-9, fwhm=30e-15, energy=1e-6), 100e-6)
        >>> launch = CrystalLaunch.external(beam, angle=(0.05, 0.0),
        ...     polarisation="p", outside=SpatialMedium(material=1.0 + 0j),
        ...     model="reflectionless")
        >>> launch.members[0].external.angle
        (0.05, 0.0)
        """
        crossing = ExternalBeam(
            angle=angle,
            polarisation=polarisation,
            outside=outside,
            model=model,
            tilt_model=tilt_model,
        )
        return cls((LaunchMember(beam, None, None, crossing),))

    @classmethod
    def plane(cls, plane: FieldPlane, *, model: FaceModel) -> "CrystalLaunch":
        """Return a launch of a field plane, used as given, through the entrance face.

        The plane is a Cartesian or line plane in the outside medium (its own
        medium), on the run's temporal lattice and transverse grid; it is carried
        through a face of `model` and never rescaled (SEP 62 section 5.3). The
        receiving run takes the plane's reference as its time origin (Q2).

        Parameters
        ----------
        plane : FieldPlane
            The plane, for example a crystal run's exit plane.
        model : str
            "reflectionless" or "fresnel".

        Returns
        -------
        CrystalLaunch
            The launch of one plane member.

        Raises
        ------
        CrystalError
            As :meth:`PlaneLaunch.of`.
        """
        return cls((LaunchMember(None, None, plane=PlaneLaunch.of(plane, model)),))

    def __add__(self, other: "CrystalLaunch") -> "CrystalLaunch":
        """Return the launch of both launches' members, this one's first.

        Parameters
        ----------
        other : CrystalLaunch
            The launch to add.

        Returns
        -------
        CrystalLaunch
            Every member of both.
        """
        if not isinstance(other, CrystalLaunch):
            return NotImplemented
        return CrystalLaunch((*self.members, *other.members))

    @property
    def single_label(self) -> LaunchLabel | None:  # numpydoc ignore=RT01
        """The label of a launch of one labelled member; None otherwise."""
        if len(self.members) == 1:
            return self.members[0].label
        return None

    def __repr__(self) -> str:
        """Return a one-line description: the members' labels.

        Returns
        -------
        str
            For example ``CrystalLaunch(members=ordinary + fields)``.
        """
        names = " + ".join(_member_name(member) for member in self.members)
        return line("CrystalLaunch", [("members", names)])

    def _describe(self) -> tuple[str, list[tuple[str, object]]]:
        """Return the title and rows of the printed block.

        - Returns: the title and one ``(key, value)`` row per member.
        """
        rows: list[tuple[str, object]] = [
            (f"member {index}", member_text(member))
            for index, member in enumerate(self.members)
        ]
        return "CrystalLaunch: the light launched into a crystal", rows


def _member_name(member: LaunchMember) -> str:
    """Return a member's short name: its label, "fields", "external" or "plane"."""
    if member.plane is not None:
        return "plane"
    if member.external is not None:
        return "external"
    return "fields" if member.label is None else member.label


def member_text(member: LaunchMember) -> str:
    """Return a member's description, as a launch's record shows it.

    Parameters
    ----------
    member : LaunchMember
        The member.

    Returns
    -------
    str
        Its branch, laboratory fields or outside crossing, then its beam.
    """
    if member.plane is not None:
        launched = member.plane
        return (
            f"field plane {launched.plane!r} through a {launched.model} face from "
            f"{launched.plane.medium!r}, as given; source {launched.source['source']}"
            f", samples {launched.digest}"
        )
    if member.external is not None:
        crossing = member.external
        return (
            f"from outside at {crossing.angle!r} rad, {crossing.polarisation!r}, "
            f"{crossing.model} face from {crossing.outside!r} ({crossing.tilt_model}):"
            f" {member.beam!r}"
        )
    if member.label is not None:
        return f"{member.label} branch: {member.beam!r}"
    return f"laboratory fields {member.jones!r}: {member.beam!r}"


def _refuse_external(member: LaunchMember) -> None:
    """Refuse an external member with a label, a jones, a tilt or a screened `propz`."""
    beam = member.beam
    if member.label is not None or member.jones is not None:
        msg = (
            "a member launched from outside takes its polarisation from its "
            "ExternalBeam: label and jones must be None, got "
            f"{member.label!r} and {member.jones!r}"
        )
        raise CrystalError(msg)
    if isinstance(beam, SpatialPulse):
        if any(beam.tilt) or len(beam.jones) != 1:
            msg = (
                "a beam launched from outside takes its direction and polarisation "
                "from angle and polarisation: its SpatialPulse is scalar and untilted, "
                f"got tilt={beam.tilt!r}, jones={beam.jones!r}"
            )
            raise CrystalError(msg)
        external = cast("ExternalBeam", member.external)
        if external.tilt_model == "screen" and beam.propz != 0.0:
            msg = (
                "the 'screen' tilt model has no beam frame to carry the beam along: "
                f"launch it at its waist, got propz={beam.propz!r}"
            )
            raise CrystalError(msg)
        if external.tilt_model == "frame" and beam.m != 1:
            msg = (
                "the 'frame' tilt model has the closed form of a Gaussian only (m = 1),"
                f" got m={beam.m!r}: use tilt_model='screen'"
            )
            raise CrystalError(msg)


def _refuse_non_energy(pulse: Pulse) -> None:
    """Refuse a temporal pulse whose request is not an energy, by name.

    A pulse sum is checked member by member.
    """
    if isinstance(pulse, PulseSum):
        for member in pulse.pulses:
            _refuse_non_energy(member)
        return
    if isinstance(pulse, CWPulse):
        msg = (
            "a CWPulse requests an average power, which the crystal launch cannot "
            "carry: the launch requests an energy (J, J/m or J/m^2 by grid)"
        )
        raise CrystalError(msg)
    if isinstance(pulse, ShapedPulse) and pulse.peak_power is not None:
        msg = (
            f"a {type(pulse).__name__} given peak_power={pulse.peak_power!r} requests "
            "a peak power, which the crystal launch cannot carry: give its energy "
            "(J, J/m or J/m^2 by grid)"
        )
        raise CrystalError(msg)


def _two_components(jones: object) -> tuple[complex, complex] | None:
    """Return a Jones vector's two components as complex numbers, or ``None``.

    ``None`` for anything but an iterable of exactly two numbers (a string, a bool
    or a scalar among the refused).
    """
    if isinstance(jones, str | bytes) or not isinstance(jones, Iterable):
        return None
    values = tuple(cast("Iterable[object]", jones))
    if len(values) != 2 or not all(
        isinstance(value, numbers.Number) and not isinstance(value, bool)
        for value in values
    ):
        return None
    first, second = cast("tuple[complex, complex]", values)
    return complex(first), complex(second)
