# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""A crystal run's exit plane and a crystal run launched from a plane (SEP 62).

The exit (section 4.6), the launch from a sampled plane used as given (section 5.3),
the hand-over's time origin (Q2) and identity key (section 6.6), and V11: a split run
through two reflectionless faces against one run of the summed length.

Every run is the reference backend on a short crystal: a type I ``o + o -> e``
one-pole crystal at 1030 nm (``backends.crystal_runs.mixed_medium``) on a line of
64 columns, and a zero-tensor BBO on a 24 x 24 Cartesian grid for the chain into a
crystal of another cut.
"""

import dataclasses
import functools
import math
from typing import cast

import numpy as np
import pytest
from optmat.solid.models.registry import default_model
from scipy.integrate import quad
from scipy.special import j0, jn_zeros

from backends.crystal_runs import mixed_matching_angle
from builders import one_pole_index, uniaxial_medium
from crystal_route_cases import THRESHOLDS
from solprop.constants import C
from solprop.coupling import (
    CouplingModel,
    FieldPlane,
    FreeSpace,
    PlaneGeometry,
    ThinLens,
    couple,
    to_cartesian,
    transport,
)
from solprop.coupling.remap import regrid
from solprop.crystal import (
    CrystalFrame,
    CrystalLaunch,
    CrystalMedium,
    CrystalOrientation,
)
from solprop.crystal.face import Face
from solprop.driver import Simulation, SimulationSettings
from solprop.driver.routes.crystal import CrystalSpec
from solprop.exceptions import (
    CouplingError,
    CrystalError,
    OutputError,
    ProcessingError,
    TranslationError,
)
from solprop.grid import FieldGrid, FreeGrid, LineGrid, RadialGrid
from solprop.output import MemoryOutput
from solprop.output.metadata import RunMetadata
from solprop.physdata import OptmatGlass
from solprop.processing import field_plane
from solprop.processing.crystal_exit import crystal_exit
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stepper import PIController
from solprop.translate import crystal_launch
from solprop.translate.crystal_face import equal_flux_energy

AIR = SpatialMedium(material=1.0 + 0j)
"""A dispersionless outside medium of index 1."""

LENGTH = 100e-6
"""The one run's length, m; the split runs are each half of it."""

RTOL = 1e-8
"""The runs' step tolerance (a test value), which V11 is judged against."""

SPACE = LineGrid(300e-6, 64)

STRENGTHS = (1.7, 1.5)
"""The one-pole strengths of the ordinary and extraordinary index (pole 0.15 um)."""

# Test values: below one half, as a Kerr term requires (SEP 8 section 6.7).
CUT = dataclasses.replace(THRESHOLDS, product_margin=0.45)

CHI3 = 5e-22
"""A Kerr susceptibility, m^2/V^2 (a test value: a B-integral of a few tenths)."""


def _grid(length: float) -> FieldGrid:
    return FieldGrid.from_limits(length, 1030e-9, (450e-9, 2.2e-6), 250e-15)


def _medium(chi3: float | None, *, tensor: bool = True) -> CrystalMedium:
    """The type I crystal: d22, d12 = d26 of 2 pm/V (test values), or no tensor."""
    d = np.zeros((3, 6))
    if tensor:
        d[1, 1] = d[0, 1] = d[1, 5] = 2e-12
    return uniaxial_medium(
        one_pole_index(STRENGTHS[0], 0.15),
        one_pole_index(STRENGTHS[1], 0.15),
        d,
        chi3=chi3,
    )


ORIENTATION = CrystalOrientation.from_wave_normal(mixed_matching_angle(), 0.0)
FRAME = CrystalFrame.branch("ordinary", wavelength=1030e-9)
PUMP = CrystalLaunch.ordinary(
    SpatialPulse(GaussianPulse(wavelength=1030e-9, fwhm=60e-15, energy=3e-2), 50e-6)
)


def _simulation(
    launch: CrystalLaunch,
    length: float,
    *,
    chi3: float | None,
    budget: float,
    tensor: bool = True,
) -> Simulation:
    return Simulation.from_crystal(
        _grid(length),
        SPACE,
        _medium(chi3, tensor=tensor),
        ORIENTATION,
        launch,
        thresholds=CUT,
        settings=SimulationSettings(
            backend="numpy_ref",
            controller=PIController(rtol=RTOL, atol=0.0),
            n_save=2,
        ),
        mask_warning=None,
        frame=FRAME,
        absorber=False,
        spatial_absorber=False,
        launch_budget=budget,
    )


def _run(
    launch: CrystalLaunch,
    length: float,
    *,
    chi3: float | None = None,
    budget: float = 0.0,
    tensor: bool = True,
) -> tuple[Simulation, MemoryOutput]:
    simulation = _simulation(launch, length, chi3=chi3, budget=budget, tensor=tensor)
    return simulation, cast("MemoryOutput", simulation.run(progress="none"))


@functools.cache
def _one(length: float, chi3: float | None = None) -> MemoryOutput:
    return _run(PUMP, length, chi3=chi3)[1]


def _spec(simulation: Simulation) -> CrystalSpec:
    return cast("CrystalSpec", simulation.crystal)


def _beta1(output: MemoryOutput) -> float:
    record = cast("RunMetadata", output.metadata).crystal
    return float(cast("float", cast("dict[str, object]", record)["beta1"]))


def _last(output: MemoryOutput) -> np.ndarray:
    return np.asarray(output.plane_field(-1, "fft"))


def _relative(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(a))


@pytest.mark.medium
def test_exit_plane_keeps_an_uncalibrated_origin_uncalibrated(monkeypatch):
    # Section 4.6: adding the frame's known delay cannot calibrate an unknown one, so
    # an origin calibrated in phase only gives an exit calibrated in phase only.
    output = _one(LENGTH)
    metadata = cast("RunMetadata", output.metadata)
    record = dict(cast("dict[str, object]", metadata.reference))
    record["origin"] = {
        **cast("dict[str, object]", record["origin"]),
        "calibrated": ["phase"],
    }
    loose = dataclasses.replace(metadata, reference=record)
    monkeypatch.setattr(output, "_metadata", loose)
    plane, _ = crystal_exit(output, Face(AIR, "reflectionless"))
    assert plane.reference.calibrated == ("phase",)
    assert plane.reference.delay == pytest.approx(_beta1(output) * LENGTH, rel=1e-12)


@pytest.mark.medium
@pytest.mark.parametrize("model", ["reflectionless", "fresnel"])
def test_exit_plane_is_a_field_plane_outside(model):
    # Section 4.6: a line plane in air, V/m, its reference the frame's delay over the
    # crystal (calibrated), its energy account closed, its history the exit's.
    output = _one(LENGTH)
    plane, report = crystal_exit(output, Face(AIR, model))
    assert isinstance(plane, FieldPlane)
    assert (plane.kind, plane.units, plane.medium) == ("cartesian", "V/m", AIR)
    beta1 = _beta1(output)
    assert plane.reference.delay == pytest.approx(beta1 * LENGTH, rel=1e-12)
    assert plane.reference.calibrated == ("phase", "delay")
    total = report.transmitted + report.totally_reflected + report.reflected
    np.testing.assert_allclose(total, report.inside, rtol=1e-12, atol=0.0)
    assert np.sum(report.totally_reflected) == 0.0  # every column propagates in air
    # The plane's own metric is the per-component measure: below the vector flux by
    # the p content's cos^2(theta), of order (1 / k w)^2 here.
    assert plane.energy() == pytest.approx(np.sum(report.transmitted), rel=1e-5)
    assert plane.energy() <= np.sum(report.transmitted)
    assert plane.provenance.history[-1].startswith(f"exit: {model} face")
    same = field_plane(output, exit=Face(AIR, model))
    np.testing.assert_array_equal(same.samples, plane.samples)


def test_a_crystal_file_needs_its_exit_face():
    with pytest.raises(OutputError, match="field_plane"):
        field_plane(_one(LENGTH))


@pytest.mark.medium
@pytest.mark.parametrize("chi3", [None, CHI3])
def test_split_run_equals_one_run_within_the_step_tolerance(chi3):
    # V11. The half run's exit plane re-enters an identical crystal through a
    # reflectionless face. A run holds light beyond SEP 8's product box; a state
    # handed over from a plane is exempt from the box (the mask alone applies), so
    # it is launched as given, and the split run is the one run to well within its
    # step tolerance, the two faces cancelling to rounding.
    face = Face(AIR, "reflectionless")
    half = _one(LENGTH / 2, chi3)
    exit_plane = field_plane(half, exit=face)
    simulation, split = _run(
        CrystalLaunch.plane(exit_plane, model="reflectionless"), LENGTH / 2, chi3=chi3
    )
    realised = _spec(simulation).launch_state
    assert realised.handed_over
    assert realised.removed_share == 0.0
    # The half run's state does hold light outside the box, which a cut would drop.
    box = crystal_launch.product_box(SPACE, CUT.product_margin)
    assert np.any(np.asarray(realised.state)[~box] != 0.0)
    assert _relative(_last(half), np.asarray(realised.state)) < 1e-15
    assert _relative(_last(_one(LENGTH, chi3)), _last(split)) < RTOL
    # The receiving run's planes carry the sender's delay: its exit plane is
    # referenced as the one run's is.
    whole = field_plane(_one(LENGTH, chi3), exit=face)
    second = field_plane(split, exit=face)
    assert second.reference.delay == pytest.approx(whole.reference.delay, rel=1e-12)
    assert second.provenance.lineage[-1] == exit_plane.provenance.source


def _ordinary_index(wavelength: float) -> float:
    """The one-pole ordinary index at `wavelength`, m, in closed form."""
    square = (wavelength * 1e6) ** 2
    return math.sqrt(1.0 + STRENGTHS[0] * square / (square - 0.15**2))


@pytest.mark.medium
def test_fresnel_split_run_loses_the_two_faces_transmittance():
    # V11's Fresnel variant, without chi2 so the light stays on the ordinary branch:
    # exit and entrance each transmit 4 n_o / (1 + n_o)^2 of each bin at normal
    # incidence, to the beam's angular spread, (1 / k w)^2 of order 1e-5.
    _, output = _run(PUMP, LENGTH / 2, tensor=False)
    exit_plane, report = crystal_exit(output, Face(AIR, "fresnel"))
    simulation = _simulation(
        CrystalLaunch.plane(exit_plane, model="fresnel"),
        LENGTH / 2,
        chi3=None,
        budget=1e-6,
        tensor=False,
    )
    realised = _spec(simulation).launch_state
    grid = _grid(LENGTH / 2)
    after = equal_flux_energy(np.asarray(realised.state), grid, SPACE)
    inside = report.inside
    peak = inside > 1e-3 * np.max(inside)
    wavelengths = 2.0 * math.pi * C / np.asarray(grid.omega)[peak]
    n_o = np.array([_ordinary_index(wavelength) for wavelength in wavelengths])
    expected = (4.0 * n_o / (1.0 + n_o) ** 2) ** 2
    np.testing.assert_allclose(after[peak] / inside[peak], expected, rtol=3e-5)
    lost = np.sum(report.reflected) + realised.external[0].reflected
    assert np.sum(after) + lost == pytest.approx(np.sum(inside), rel=1e-9)


# --- Into a crystal of another cut, through air, on a Cartesian grid ----------------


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


CARTESIAN = FreeGrid(240e-6, 24, 240e-6, 24)
BBO_GRID = FieldGrid.from_limits(100e-6, 800e-9, (500e-9, 1.6e-6), 150e-15)


def _bbo_run(launch, orientation, frame):
    simulation = Simulation.from_crystal(
        BBO_GRID,
        CARTESIAN,
        _bbo(),
        orientation,
        launch,
        thresholds=THRESHOLDS,
        settings=SimulationSettings(
            backend="numpy_ref", controller=PIController(rtol=1e-6, atol=0.0), n_save=2
        ),
        mask_warning=None,
        frame=frame,
        absorber=False,
        spatial_absorber=False,
        launch_budget=1e-3,
    )
    return simulation, cast("MemoryOutput", simulation.run(progress="none"))


@pytest.mark.medium
def test_exit_plane_enters_a_crystal_of_another_cut_and_a_far_field():
    # The worked example's chain without the plate: type I BBO, a reflectionless
    # exit into air, then a BBO cut off its principal planes (40 deg, 30 deg), whose
    # orientation is stated against the plane's axes. Energy is kept through both
    # faces; the exit plane also goes through FreeSpace (section 4.6's far field).
    pulse = GaussianPulse(wavelength=800e-9, fwhm=40e-15, energy=1e-6)
    _, first = _bbo_run(
        CrystalLaunch.ordinary(SpatialPulse(pulse, 50e-6)),
        CrystalOrientation.from_wave_normal(math.radians(29.2), 0.0),
        CrystalFrame.branch("ordinary", wavelength=800e-9),
    )
    plane, report = crystal_exit(first, Face(AIR, "reflectionless"))
    far, _ = transport(plane, [FreeSpace(5e-3, AIR)])
    assert far.energy() == pytest.approx(plane.energy(), rel=1e-12)
    simulation, second = _bbo_run(
        CrystalLaunch.plane(plane, model="reflectionless"),
        CrystalOrientation.from_wave_normal(math.radians(40.0), math.radians(30.0)),
        CrystalFrame.branch("slow", wavelength=800e-9),
    )
    account = _spec(simulation).launch_state.external[0]
    assert account.before == pytest.approx(np.sum(report.transmitted), rel=1e-12)
    assert account.transmitted == pytest.approx(account.before, rel=1e-12)
    final, _ = crystal_exit(second, Face(AIR, "reflectionless"))
    beta1 = _beta1(second)
    assert final.reference.delay == pytest.approx(
        plane.reference.delay + beta1 * 100e-6, rel=1e-12
    )


def _launched(plane):
    """The launch state of a plane in a BBO run on the Cartesian grid, not run."""
    simulation = Simulation.from_crystal(
        BBO_GRID,
        CARTESIAN,
        _bbo(),
        CrystalOrientation.from_wave_normal(math.radians(40.0), math.radians(30.0)),
        CrystalLaunch.plane(plane, model="fresnel"),
        thresholds=THRESHOLDS,
        settings=SimulationSettings(
            backend="numpy_ref", controller=PIController(rtol=1e-6, atol=0.0)
        ),
        mask_warning=None,
        frame=CrystalFrame.branch("slow", wavelength=800e-9),
        absorber=False,
        spatial_absorber=False,
        launch_budget=1e-3,
    )
    return _spec(simulation).launch_state


def _air_plane(space, jones):
    pulse = GaussianPulse(wavelength=800e-9, fwhm=40e-15, energy=1e-6)
    return FieldPlane.from_pulse(
        SpatialPulse(pulse, 50e-6, jones=jones),
        BBO_GRID,
        PlaneGeometry(0.0),
        space=space,
        medium=AIR,
    )


@pytest.mark.parametrize("jones", [(1.0 + 0j,), (0.6 + 0j, 0.8j)])
def test_a_radial_plane_enters_a_crystal_through_the_cartesian_grid(jones):
    # V30: a radial beam put on the crystal's grid launches the state of the same beam
    # built there, through a crystal cut off its principal planes. The reference samples
    # the beam at nodes 20 um apart, which folds back its spectrum beyond the band edge,
    # exp(-(pi w / 2 dx)^2) = 2e-7 of the peak; the conversion leaves it out.
    radial = _air_plane(RadialGrid(400e-6, 96), jones)
    with pytest.raises(CrystalError, match="to_cartesian"):
        CrystalLaunch.plane(radial, model="fresnel")
    moved, _ = to_cartesian(radial, CARTESIAN)
    realised = _launched(moved)
    reference = _launched(_air_plane(CARTESIAN, jones))
    assert _relative(np.asarray(reference.state), np.asarray(realised.state)) < 1e-6
    # The account is the vector flux, which the radial plane's measure is the mean of.
    assert realised.external[0].before == pytest.approx(
        to_cartesian(radial, CARTESIAN)[1].energy_in, rel=1e-6
    )


def test_a_scalar_plane_is_launched_polarised_along_its_x_axis():
    # Section 4.2: one stored component is E_x, so the launch is the two-component
    # plane's with E_y = 0, exactly: the same samples beside zeros.
    scalar = _air_plane(CARTESIAN, (1.0 + 0j,))
    both = _air_plane(CARTESIAN, (1.0 + 0j, 0j))
    assert (scalar.samples.shape[1], both.samples.shape[1]) == (1, 2)
    np.testing.assert_array_equal(
        np.asarray(_launched(scalar).state), np.asarray(_launched(both).state)
    )


@pytest.mark.medium
def test_an_exit_plane_continues_the_run_axis():
    # SEP 62 Q3 (item 5): an exit plane's path origin is the run's axis advanced by
    # the length run. The first run (no plane member) runs along the laboratory z
    # axis; the second is launched from its exit plane with the path moved 40 um
    # along +x, so its exit lies at (40 um, 0, L). A bypass of the second run
    # (the first exit through L/2 of air) ends on the same plane at (0, 0, L): the
    # two launch together, the bypass 40 um along -x of the second exit's axis.
    # (Before, every exit plane had its origin at zero, and the pair was refused as
    # lying L apart along the normal.)
    face = Face(AIR, "reflectionless")
    first = field_plane(_one(LENGTH / 2), exit=face)
    assert first.geometry.origin == (0.0, 0.0, pytest.approx(LENGTH / 2, rel=1e-15))
    offset = 40e-6
    moved = dataclasses.replace(
        first,
        geometry=dataclasses.replace(first.geometry, origin=(offset, 0.0, LENGTH / 2)),
    )
    second = field_plane(
        _run(CrystalLaunch.plane(moved, model="reflectionless"), LENGTH / 2)[1],
        exit=face,
    )
    assert second.geometry.origin == pytest.approx((offset, 0.0, LENGTH), rel=1e-15)
    assert second.geometry.z == pytest.approx(LENGTH, rel=1e-15)
    assert second.geometry.held == (0.0, 0.0)
    bypass = transport(first, [FreeSpace(LENGTH / 2, AIR)])[0]
    assert bypass.geometry.origin == pytest.approx((0.0, 0.0, LENGTH), rel=1e-15)
    # A test construct: the bypass is given the second exit's time origin (as if a
    # delay line matched them), so the pair is not refused for wrapping in time.
    bypass = dataclasses.replace(bypass, reference=second.reference)
    simulation = _simulation(
        CrystalLaunch.plane(second, model="reflectionless")
        + CrystalLaunch.plane(bypass, model="reflectionless"),
        LENGTH / 2,
        chi3=None,
        budget=1e-6,
    )
    both = np.asarray(_spec(simulation).launch_state.state)
    alone = _simulation(
        CrystalLaunch.plane(second, model="reflectionless"),
        LENGTH / 2,
        chi3=None,
        budget=1e-6,
    )
    lone = _simulation(
        CrystalLaunch.plane(bypass, model="reflectionless"),
        LENGTH / 2,
        chi3=None,
        budget=1e-6,
    )
    placed = both - np.asarray(_spec(alone).launch_state.state)
    centred = np.asarray(_spec(lone).launch_state.state)
    assert _x_centroid(placed) - _x_centroid(centred) == pytest.approx(
        -offset, rel=1e-9
    )


def _x_centroid(state: np.ndarray) -> float:
    field = np.fft.ifft(state, axis=0)
    weight = np.sum(np.abs(field) ** 2, axis=(1, 2))
    return float(weight @ np.asarray(SPACE.x) / weight.sum())


# --- The identity key and the refusals -----------------------------------------------


def _hash(launch: CrystalLaunch) -> str:
    simulation = _simulation(launch, LENGTH / 2, chi3=None, budget=1e-6)
    return simulation.metadata().configuration_hash()


@pytest.mark.medium
def test_identity_key_holds_the_plane_and_the_face():
    # V14 (Phase 4): the key holds the source plane's provenance and a digest of its
    # samples, and the face's model; the same plane read again keys the same.
    output = _one(LENGTH / 2)
    face = Face(AIR, "reflectionless")
    plane = field_plane(output, exit=face)
    again = field_plane(output, exit=face)
    first = _hash(CrystalLaunch.plane(plane, model="reflectionless"))
    assert first == _hash(CrystalLaunch.plane(again, model="reflectionless"))
    assert first != _hash(CrystalLaunch.plane(plane, model="fresnel"))
    other = field_plane(output, exit=Face(AIR, "fresnel"))
    assert first != _hash(CrystalLaunch.plane(other, model="reflectionless"))
    scaled = dataclasses.replace(plane, samples=plane.samples * (1 + 1e-9))
    assert first != _hash(CrystalLaunch.plane(scaled, model="reflectionless"))
    denser = dataclasses.replace(plane, medium=SpatialMedium(material=1.0003 + 0j))
    assert first != _hash(CrystalLaunch.plane(denser, model="reflectionless"))


def test_a_plane_on_another_grid_is_refused():
    plane = field_plane(_one(LENGTH / 2), exit=Face(AIR, "reflectionless"))
    moved = dataclasses.replace(
        plane, basis=type(plane.basis).of_space(LineGrid(320e-6, 32))
    )
    with pytest.raises(TranslationError, match="transverse grid is not the run's"):
        _hash(CrystalLaunch.plane(moved, model="reflectionless"))
    other = FieldGrid.from_limits(LENGTH / 2, 1030e-9, (450e-9, 2.2e-6), 300e-15)
    with pytest.raises(TranslationError, match="temporal lattice"):
        Simulation.from_crystal(
            other,
            SPACE,
            _medium(None),
            ORIENTATION,
            CrystalLaunch.plane(plane, model="reflectionless"),
            thresholds=THRESHOLDS,
            settings=SimulationSettings(
                backend="numpy_ref", controller=PIController(rtol=RTOL, atol=0.0)
            ),
            mask_warning=None,
            frame=FRAME,
            absorber=False,
            spatial_absorber=False,
        )


def test_exit_on_another_run_is_refused():
    simulation = Simulation.from_gnlse(
        0.11, 0.01, [0.0, 0.0, -1.183e-26], wavelength=835e-9,
        wavelength_limits=(500e-9, 2e-6), trange=1.2e-12,
        width=100e-15, peak_power=9.8, shape="sech", n_save=2,
    )  # fmt: skip
    with pytest.raises(ProcessingError, match="not a crystal run"):
        field_plane(simulation.run(), exit=Face(AIR, "reflectionless"))


# --- V13: crystal -> fibre ----------------------------------------------------------

ARGON = SpatialMedium("Ar", 3.0)
"""The capillary's gas, and the medium the crystal exits into."""


@pytest.mark.medium
def test_v13_a_crystal_exit_focused_into_a_capillary():
    # V13: a Gaussian through 50 um of zero-tensor BBO (an o wave, polarised along
    # x), a reflectionless exit into argon, a thin lens at the exit and the free
    # space to its focus, then couple into a 75 um capillary's HE11 mode. The
    # reference is the Gaussian-Bessel overlap of the coupling chapter's example,
    # by quadrature, bin by bin for the beam the ABCD law gives at the port (the
    # crystal, the face, the lens and the gap), weighted by the incident spectrum.
    waist, crystal, core = 50e-6, 50e-6, 75e-6
    rotation = CrystalOrientation.from_wave_normal(math.radians(29.2), 0.0).rotation
    # Turned by 90 deg about z: the o wave is polarised along x, the port's.
    quarter = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    simulation = Simulation.from_crystal(
        FieldGrid.from_limits(crystal, 800e-9, (600e-9, 1.1e-6), 200e-15),
        FreeGrid(150e-6, 32, 150e-6, 32),
        _bbo(),
        CrystalOrientation(quarter @ rotation),
        CrystalLaunch.ordinary(
            SpatialPulse(
                GaussianPulse(wavelength=800e-9, fwhm=40e-15, energy=1e-6), waist
            )
        ),
        thresholds=THRESHOLDS,
        settings=SimulationSettings(
            backend="numpy_ref", controller=PIController(rtol=1e-6, atol=0.0), n_save=2
        ),
        mask_warning=None,
        frame=CrystalFrame.branch("ordinary", wavelength=800e-9),
        absorber=False,
        spatial_absorber=False,
        launch_budget=1e-3,
    )
    output = cast("MemoryOutput", simulation.run(progress="none"))
    plane, _ = crystal_exit(output, Face(ARGON, "reflectionless"))
    # The lens focuses the 50 um waist to 0.5 a = 37.5 um at 800 nm.
    omega0 = 2 * math.pi * C / 800e-9
    n_gas = float(np.real(ARGON.index(np.array([omega0])))[0])
    rayleigh = math.pi * waist**2 * n_gas / 800e-9
    focal = rayleigh / math.sqrt((waist / (0.5 * core)) ** 2 - 1)
    gap = focal / (1 + (focal / rayleigh) ** 2)
    lens = [ThinLens(focal, model_error=0.05), FreeSpace(gap, ARGON)]
    receiver = Simulation.from_capillary(
        core,
        1e-3,
        "Ar",
        3.0,
        wavelength=800e-9,
        wavelength_limits=(700e-9, 920e-9),
        trange=400e-15,
        fwhm=40e-15,
        energy=1e-6,
        modes=1,
        n_save=2,
        noise=None,
        envelope=True,
        plasma=False,
        backend="numpy_ref",
    )
    port = receiver.input_port()
    model = CouplingModel("scalar_paraxial", model_error=0.05)
    # The exit plane's path origin is the run's axis advanced by the crystal, and
    # the lens and the gap advance it again; the port sits at the capillary's own
    # origin. Moved along its path, the plane is not the port's.
    along, _ = transport(plane, lens)
    assert along.geometry.origin == pytest.approx((0.0, 0.0, crystal + gap), rel=1e-12)
    with pytest.raises(CouplingError, match=r"geometry=port\.geometry"):
        couple(
            regrid(along, port.grid, truncate=True, crop_band=True)[0],
            port,
            model=model,
        )
    # Declared in the port's coordinates, it is.
    focused, _ = transport(plane, lens, geometry=port.geometry)
    at_port, _ = regrid(focused, port.grid, truncate=True, crop_band=True)
    report = couple(at_port, port, model=model).report
    incident = np.asarray(report.incident)
    omega = np.asarray(port.grid.omega)
    first_zero = float(jn_zeros(0, 1)[0])
    # In units of the core radius, s = r / a: the area factors a^2 cancel.
    mode_norm = quad(lambda s: j0(first_zero * s) ** 2 * s, 0, 1, epsabs=0.0)[0]
    ordinary = _bbo().permittivity[0]
    overlap = np.zeros_like(incident)
    for k in np.flatnonzero(incident > 1e-6 * np.max(incident)):
        k0 = omega[k] / C
        n_m = float(np.real(ARGON.index(omega[k : k + 1]))[0])
        n_o = float(np.real(ordinary.index(omega[k : k + 1]))[0])
        q = (crystal + 1j * n_o * k0 * waist**2 / 2) * n_m / n_o  # through the face
        q = 1 / (1 / q - 1 / focal) + gap
        # The beam exp(-i k r^2 / 2q) at r = s a.
        curvature = n_m * k0 * core**2 / (2 * q)

        def beam(s, curvature=curvature):
            return np.exp(-1j * curvature * s * s)

        parts = [
            quad(
                lambda s, part=part: part(beam(s) * j0(first_zero * s) * s),
                0,
                1,
                epsabs=0.0,
                epsrel=1e-12,
            )[0]
            for part in (np.real, np.imag)
        ]
        power = quad(lambda s: abs(beam(s)) ** 2 * s, 0, 20, epsabs=0.0)[0]
        overlap[k] = (parts[0] ** 2 + parts[1] ** 2) / (power * mode_norm)
    expected = float(np.sum(incident * overlap) / np.sum(incident[overlap > 0]))
    captured = report.captured_energy
    assert captured is not None
    # Measured -8.8e-6 relative: the grid's sampling of the 37.5 um focus (dx = 9.4
    # um), the paraxial lens and ABCD law against the exact propagation, and the
    # bins below 1e-6 of the peak left out of the reference (1.4e-7 of the energy).
    assert captured / report.incident_energy == pytest.approx(expected, rel=1e-4)
    assert expected == pytest.approx(0.907, abs=1e-3)
