# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""Peak intensity and carrier density exactly on the axis, for every saved plane.

Written by Claude. The statistics report the first radial sample, which is off the axis;
this synthesises the axial field and recomputes the density there. For runs with the
Rolle parameters (0.64 electron masses, scale 2, 20 fs) only.
"""

import argparse
import dataclasses
from pathlib import Path

import h5py
import numpy as np
from optmat.solid.ionisation import (
    KeldyshRate,
    NoAvalanche,
    SimpleAvalanche,
    solid_ionisation,
)
from scipy.constants import c, e, epsilon_0, m_e

from solprop.nonlinear.solid_plasma import carrier_density
from solprop.output import HDF5Output
from solprop.processing import on_axis_power
from solprop.translate.solid_plasma import solid_rate_table

parser = argparse.ArgumentParser()
parser.add_argument("run", type=Path)
parser.add_argument("processed", type=Path)
parser.add_argument("--avalanche", choices=("old", "none"), default="old")
options = parser.parse_args()
avalanche = (
    NoAvalanche()
    if options.avalanche == "none"
    else SimpleAvalanche(corrected=False, saturates=False)
)
laws = dataclasses.replace(
    solid_ionisation("SiO2", 800e-9, avalanche=avalanche),
    photoionisation=KeldyshRate(800e-9, 9 * e, 0.64 * m_e, 2.0),
    reduced_mass=0.64 * m_e,
    density=2.1e28,
    collision_time=20e-15,
)
table = solid_rate_table(laws, (1e8, 5e10))
intensity, density, duration = [], [], []
with HDF5Output(options.run, readonly=True) as run:
    z = np.asarray(run["z"])
    energy = np.asarray(run["stats/energy"])
    for plane in range(len(z)):
        t, flux = on_axis_power(run, plane=plane, oversampling=4)
        amplitude = np.sqrt(2 * np.maximum(flux, 0) / (1.4537 * epsilon_0 * c))
        carriers = carrier_density(laws, amplitude, table(amplitude), t[1] - t[0])
        above = np.flatnonzero(flux > flux.max() / 2)
        intensity.append(flux.max())
        density.append(carriers.max())
        duration.append((above[-1] - above[0]) * (t[1] - t[0]))
with h5py.File(options.processed, "x") as file:
    file.attrs["origin"] = (
        f"on_axis.py from {options.run}, avalanche {options.avalanche}"
    )
    for name, values, unit in (
        ("z", z, "m"),
        ("peak_intensity", intensity, "W/m^2, on axis"),
        ("electron_density", density, "m^-3, largest in the pulse, on axis"),
        ("duration", duration, "s, outermost half-maximum width on axis"),
        ("energy", energy, "J"),
    ):
        file[name] = np.asarray(values)
        file[name].attrs["unit"] = unit
i = int(np.argmax(intensity))
print(options.run.stem, f"max I {intensity[i] / 1e16:.1f} TW/cm2 at {z[i] * 1e3:.2f} mm,",
      f"max n {max(density) / 1e6:.2e} cm^-3, shortest {min(duration) * 1e15:.1f} fs,",
      f"loss {100 * (1 - energy[-1] / energy[0]):.2f}%")  # fmt: skip
for k in range(1, len(z) - 1):
    if intensity[k] > max(intensity[k - 1], intensity[k + 1]) and intensity[k] > 3e17:
        print(
            f"  peak {z[k] * 1e3:.2f} mm {intensity[k] / 1e16:.1f} TW/cm2 {density[k] / 1e6:.1e}"
        )
