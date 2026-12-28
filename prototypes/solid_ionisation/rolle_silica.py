# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""Silica filament of Rolle et al. 2014 (doi:10.1103/PhysRevA.90.023834), prototype.

Written by Claude. 800 nm, 1/e^2 intensity half-duration 50 fs, waist 60 um, collimated.
Their energy is taken as already inside the glass. The photoionisation mass, which the
paper does not print, is an argument. Raw output (full fields) goes to an HDF5 file.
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
from solprop.nonlinear.raman import RamanResponse, normalised_damped_oscillator
from solprop.nonlinear.responses import KerrResponse
from solprop.nonlinear.solid_plasma import SolidPlasmaResponse
from solprop.physdata.glasses import glass
from solprop.physdata.nonlinear_data import chi3_from_n2
from solprop.pulses import GaussianPulse, SpatialPulse
from solprop.spatial import SpatialMedium
from solprop.stats import StatsSpec
from solprop.stepper import PIController

AVALANCHES = {
    "none": NoAvalanche(),
    "simple": SimpleAvalanche(),
    "old": SimpleAvalanche(corrected=False, saturates=False),
    "dre": DynamicalAvalanche(),
}
parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
parser.add_argument("--energy", type=float, default=1e-6)
parser.add_argument("--length", type=float, default=1e-2)
parser.add_argument("--avalanche", choices=[*AVALANCHES, "off"], default="old")
parser.add_argument("--mass", type=float, default=0.64)
parser.add_argument("--scale", type=float, default=1.0)
parser.add_argument("--tau", type=float, default=20e-15)
parser.add_argument("--n-r", type=int, default=256)
parser.add_argument("--radius", type=float, default=250e-6)
parser.add_argument("--rtol", type=float, default=1e-4)
parser.add_argument("--planes", type=int, default=100)
parser.add_argument("--shortest", type=float, default=400e-9)
parser.add_argument("--window", type=float, default=400e-15)
options = parser.parse_args()
if options.output.exists():
    parser.error(f"{options.output} exists; it is not overwritten")

wavelength = 800e-9
silica = glass("SiO2")
index = float(np.real(silica.index(2 * np.pi * c / wavelength)))
if abs(index - 1.4533) > 1e-3:
    parser.error(f"silica's index at 800 nm came out as {index}")
total = chi3_from_n2(3.2e-20, index)
share = 0.18
# A Raman term of integral X acts as a Kerr term of 2X/3 for a slow envelope.
responses = [
    KerrResponse((1 - share) * total, thg=False),
    RamanResponse(
        (normalised_damped_oscillator(1.5 * total, 8.2e13, 32e-15),),
        fraction=share,
    ),
]
if options.avalanche != "off":
    laws = dataclasses.replace(
        solid_ionisation("SiO2", wavelength, avalanche=AVALANCHES[options.avalanche]),
        photoionisation=KeldyshRate(
            wavelength, 9 * e, options.mass * m_e, options.scale
        ),
        reduced_mass=options.mass * m_e,
        density=2.1e28,
        collision_time=options.tau,
    )
    responses.append(SolidPlasmaResponse(laws))

started = perf_counter()
result = prop_free(
    EnvelopeGrid.from_limits(
        options.length,
        wavelength,
        (options.shortest, 1.8e-6),
        options.window,
        thg=False,
    ),
    RadialGrid(options.radius, options.n_r),
    SpatialMedium(silica),
    responses,
    SpatialPulse(
        GaussianPulse(
            wavelength=wavelength,
            fwhm=50e-15 * np.sqrt(2 * np.log(2)),
            energy=options.energy,
        ),
        60e-6,
    ),
    settings=SimulationSettings(
        controller=PIController(rtol=options.rtol, atol=1e-13),
        save_planes=np.arange(1, options.planes + 1) * options.length / options.planes,
        dz_init=2e-6,
        dz_max=1e-4,
        backend="numpy_ref",
        stats=StatsSpec(
            names=("energy", "peak_intensity", "fwhm_r")
            + (() if options.avalanche == "off" else ("electron_density",))
        ),
        ionisation_field_range=None if options.avalanche == "off" else (1e8, 5e10),
    ),
    noise=None,
    # Conical light leaves through the absorbing edge; the share is in the energy loss.
    boundary_check=BoundaryCheck(transverse_budget=1e-2),
    output=options.output,
)
stats = {k: np.asarray(result["stats/" + k]) for k in ("energy", "peak_intensity")}
z = np.asarray(result["stats/z"]) if "stats/z" in result else None
print(vars(options))
print(f"time {perf_counter() - started:.0f} s, {len(stats['energy'])} statistics rows")
print("energy kept", stats["energy"][-1] / stats["energy"][0])
print("largest intensity TW/cm2", stats["peak_intensity"].max() / 1e16)
if options.avalanche != "off":
    print(
        "largest density cm^-3",
        np.max(np.asarray(result["stats/electron_density"])) / 1e6,
    )
