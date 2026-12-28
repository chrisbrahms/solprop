# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""YAG filament of Galinis et al. 2015 (doi:10.1103/PhysRevA.92.033857), prototype.

Written by Claude. 1055 nm, 1.3 ps, flat phase at the input face. Their parameters (p2):
n2 6.5e-20 m^2/W used with n0 = 1.74, gap 6.5 eV, mass 1, collision time 0.1 fs,
2.1e28 m^-3, recombination 1 ps, avalanche sigma I / gap, no Raman. The paper does not
print the Keldysh prefactor (``--scale``: 2 is Keldysh's own, 1 is corrected), nor
whether mass 1 is the reduced mass (``--mass``: 0.5 is two carriers of mass 1). Its
8.8 uJ, 1.3 ps and 25 um give 900 GW/cm^2 where it prints 600. Its Figs. 1(d) and 2(a)
start at 28-29 um FWHM, so the spot is 28.7 um here, and ``--energy`` is that outside
the crystal; the entrance face's loss leaves 8.06 uJ inside, 623 GW/cm^2.
The index is Zelmon et al. 1998 (doi:10.1364/AO.37.004933).
Raw output (full fields) goes to an HDF5 file.
"""

import argparse
import dataclasses
from pathlib import Path
from time import perf_counter

import numpy as np
from optmat.solid.ionisation import (
    DynamicalAvalanche,
    KeldyshRate,
    NoAvalanche,
    SimpleAvalanche,
    solid_ionisation,
)
from scipy.constants import c, e, m_e

from solprop.driver import SimulationSettings, prop_free
from solprop.driver.simulation import BoundaryCheck
from solprop.grid import EnvelopeGrid, RadialGrid
from solprop.nonlinear.responses import KerrResponse
from solprop.nonlinear.solid_plasma import SolidPlasmaResponse
from solprop.physdata.glasses import SellmeierGlass
from solprop.physdata.nonlinear_data import chi3_from_n2
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.spatial_absorber import SpatialAbsorber
from solprop.stats import StatsSpec
from solprop.stepper import PIController

AVALANCHES = {
    "none": NoAvalanche(),
    "simple": SimpleAvalanche(),
    "old": SimpleAvalanche(corrected=False),
    "dre": DynamicalAvalanche(),
}
parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
parser.add_argument("--energy", type=float, default=8.8e-6, help="outside, J")
parser.add_argument("--spot", type=float, default=28.7e-6, help="FWHM diameter, m")
parser.add_argument("--length", type=float, default=1.2e-2)
parser.add_argument("--avalanche", choices=[*AVALANCHES, "off"], default="old")
parser.add_argument("--no-drude", action="store_true", help="carriers carry no current")
parser.add_argument("--mass", type=float, default=1.0)
parser.add_argument("--scale", type=float, default=2.0)
parser.add_argument("--tau", type=float, default=0.1e-15)
parser.add_argument("--n-r", type=int, default=600)
parser.add_argument("--radius", type=float, default=300e-6)
parser.add_argument("--rtol", type=float, default=1e-4)
parser.add_argument("--planes", type=int, default=240)
parser.add_argument("--band", type=float, nargs=2, default=(400e-9, 2.5e-6))
parser.add_argument("--window", type=float, default=6e-12)
parser.add_argument("--backend", default="numpy_ref")
parser.add_argument("--absorber", type=float, help="cone half-angle absorbed, rad, air")
parser.add_argument("--collar", type=float, default=0.3, help="with --absorber")
options = parser.parse_args()
if options.output.exists():
    parser.error(f"{options.output} exists; it is not overwritten")

wavelength = 1055e-9
yag = SellmeierGlass(
    poles=((2.28200, np.sqrt(0.01185)), (3.27644, np.sqrt(282.734))),
    name="YAG",
    source="Zelmon 1998",
    wavelength_range=(0.4e-6, 5e-6),
    citation="doi:10.1364/AO.37.004933",
)
index = float(np.real(yag.index(2 * np.pi * c / wavelength)))
if abs(index - 1.8148) > 1e-3:
    parser.error(f"YAG's index at 1055 nm came out as {index}")
inside = options.energy * 4 * index / (1 + index) ** 2
# Their polarisation is 2 n0 n2 with n0 = 1.74, driving a field of index 1.815.
responses = [KerrResponse(chi3_from_n2(6.5e-20 * 1.74 / index, index), thg=False)]
if options.avalanche != "off":
    laws = dataclasses.replace(
        solid_ionisation("YAG", wavelength, avalanche=AVALANCHES[options.avalanche]),
        photoionisation=KeldyshRate(
            wavelength, 6.5 * e, options.mass * m_e, options.scale
        ),
        gap=6.5 * e,
        reduced_mass=options.mass * m_e,
        # 5.669/5.6 gives their printed cross-section, 5.6e-22 m^2.
        # A very heavy carrier neither defocuses nor absorbs (nor drives avalanche).
        drude_mass=(1e9 if options.no_drude else 5.669 / 5.6) * m_e,
        density=2.1e28,
        collision_time=options.tau,
        trapping_time=1e-12,
    )
    responses.append(SolidPlasmaResponse(laws))

started = perf_counter()
result = prop_free(
    EnvelopeGrid.from_limits(
        options.length, wavelength, tuple(options.band), options.window, thg=False
    ),
    RadialGrid(options.radius, options.n_r)
    if options.absorber is None
    else RadialGrid(options.radius, options.n_r, collar_fraction=options.collar),
    SpatialMedium(yag),
    responses,
    SpatialPulse(
        GaussianPulse(wavelength=wavelength, fwhm=1.3e-12, energy=inside),
        options.spot / np.sqrt(2 * np.log(2)),
    ),
    settings=SimulationSettings(
        controller=PIController(rtol=options.rtol, atol=1e-13),
        save_planes=np.arange(1, options.planes + 1) * options.length / options.planes,
        dz_init=1e-6,
        dz_max=5e-5,
        backend=options.backend,
        # All radial nodes in one chunk: split ones miss native's BLAS transform and run
        # ten times slower at 600 nodes and 8192 frequencies.
        node_budget=2**34 if options.backend == "native" else None,
        stats=StatsSpec(
            names=("energy", "peak_intensity", "fwhm_r")
            + (() if options.avalanche == "off" else ("electron_density",))
        ),
        ionisation_field_range=None if options.avalanche == "off" else (1e8, 5e10),
    ),
    noise=None,
    # Without --absorber the edge is a wall: conical light comes back from it.
    spatial_absorber=None
    if options.absorber is None
    else SpatialAbsorber(angle=options.absorber),
    boundary_check=BoundaryCheck(transverse_budget=1e-2),
    output=options.output,
)
print(vars(options), f"inside {inside:.4g} J")
energy = np.asarray(result["stats/energy"])
z = np.asarray(result["z"]) * 1e3
intensity = np.asarray(result["stats/peak_intensity"]) / 1e16
print(
    f"time {perf_counter() - started:.0f} s, energy kept {energy[-1] / energy[0]:.4f}"
)
print(f"input peak {intensity[0] * 1e3:.0f} GW/cm2 (first radial sample)")
print(f"largest {intensity.max():.1f} TW/cm2 at {z[intensity.argmax()]:.3f} mm")
if options.avalanche != "off":
    density = np.asarray(result["stats/electron_density"]) / 1e6
    print(f"largest density {density.max():.2e} cm^-3 at {z[density.argmax()]:.3f} mm")
    print(f"density passes 1e16 cm^-3 at {z[np.argmax(density > 1e16)]:.3f} mm")
