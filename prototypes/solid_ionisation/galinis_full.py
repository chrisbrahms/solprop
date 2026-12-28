# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""Plot processed full-length YAG runs beside Galinis 2015, Figs. 1 and 4.

Written by Claude. ``runs`` are "path=label"; the first is also shown as a map. The
paper's curves are the digitised CSV files in ``paper``. Prints the numbers they quote.
"""

import argparse
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

parser = argparse.ArgumentParser()
parser.add_argument("paper", type=Path)
parser.add_argument("figure", type=Path)
parser.add_argument("runs", nargs="+")
parser.add_argument("--per", choices=("wavelength", "frequency"), default="wavelength")
parser.add_argument(
    "--axis", action="store_true", help="on-axis spectra, not the beam's"
)
options = parser.parse_args()


def width(t, power, i):
    """Return the full width at half maximum of the peak at sample i."""
    half, a, b = power[i] / 2, i, i
    while a > 0 and power[a] > half:
        a -= 1
    while b < len(t) - 1 and power[b] > half:
        b += 1
    left = np.interp(half, power[a : a + 2], t[a : a + 2])
    right = np.interp(-half, -power[b - 1 : b + 1], t[b - 1 : b + 1])
    return right - left


def spectra_of(file, planes):
    """Return wavelength in m and the chosen spectra, per wavelength or frequency."""
    if options.axis:
        omega = file["omega"][:]
        order = np.flatnonzero(omega > 0)[np.argsort(-omega[omega > 0])]
        w = 2 * np.pi * 299792458 / omega[order]
        s = np.abs(file["on_axis_field"][planes][..., order]) ** 2 / w**2
    else:
        w, s = file["wavelength"][:], file["spectrum"][planes]
    return w, s * w**2 if options.per == "frequency" else s


def levels(file, millimetres):
    """Return wavelength in um and log10 of the spectrum over its own peak."""
    i = int(np.argmin(abs(file["z"][:] - millimetres * 1e-3)))
    w, s = spectra_of(file, i)
    return w * 1e6, np.log10(np.maximum(s / s.max(), 1e-12))


figure = plt.figure(figsize=(13, 11), layout="constrained")
grid = figure.add_gridspec(3, 6)
maps = figure.add_subplot(grid[0, :3]), figure.add_subplot(grid[0, 3:])
dens, beam = figure.add_subplot(grid[1, :3]), figure.add_subplot(grid[1, 3:])
spectra = [figure.add_subplot(grid[2, 2 * i : 2 * i + 2]) for i in range(3)]
z0, n0 = np.loadtxt(options.paper / "galinis_fig1c_full.csv", delimiter=",").T
dens.plot(z0, n0, "k", lw=4, alpha=0.35, label="Galinis simulation (digitised)")
for axis, mm in zip(spectra, (3, 6, 10), strict=True):
    for part, style, name in (("a", "k-", "simulated"), ("b", "k:", "measured")):
        w, s = np.loadtxt(
            options.paper / f"galinis_fig4{part}_{mm}mm.csv", delimiter=","
        ).T
        s = np.where(np.concatenate([[False], np.diff(w) > 0.03]), np.nan, s)
        axis.plot(w, s, style, lw=3, alpha=0.4, label=f"Galinis, {name}")
    axis.set(xlim=(0.4, 2), ylim=(-7, 0.2), xlabel="Wavelength (µm)", title=f"{mm} mm")
for k, item in enumerate(options.runs):
    path, label = item.split("=", 1)
    with h5py.File(path) as file:
        z, t = file["z"][:] * 1e3, file["t"][:] * 1e12
        power, log = (
            file["on_axis_intensity"][:],
            np.log10(file["electron_density"][:] / 1e6 + 1),
        )
        energy, fwhm = file["energy"][:], file["fwhm_r"][:] * 1e6
        print(f"\n{label}: {z[-1]:.2f} mm, energy kept {energy[-1] / energy[0]:.3f}")
        first = z < 2
        i = int(log[first].argmax())
        print(f"  first plasma peak {10 ** log[i]:.2e} cm^-3 at {z[i]:.2f} mm")
        for i in find_peaks(log, prominence=0.15)[0]:
            print(f"  plasma peak {10 ** log[i]:.2e} at {z[i]:.2f} mm")
        for mm in (1.2, 3, 6, 10):
            if z[-1] < mm - 0.05:
                continue
            i = int(np.argmin(abs(z - mm)))
            p, dt = power[i], t[1] - t[0]
            # Subpulses, not the few-fs beat of the blue light with the pump: found on
            # a trace smoothed over 30 fs, then placed at the largest sample nearby.
            smooth = gaussian_filter1d(p, 0.030 / 2.355 / dt)
            found = find_peaks(
                smooth, height=smooth.max() * 0.03, prominence=smooth.max() * 0.03
            )[0]
            reach = int(0.03 / dt)
            found = [
                j - reach + int(p[j - reach : j + reach + 1].argmax())
                for j in found
                if reach <= j < len(p) - reach
            ]
            text = ", ".join(
                f"{t[j]:+.2f} ps {p[j] / 1e16:.2f} TW/cm2 {width(t, p, j) * 1e3:.0f} fs"
                for j in found
            )
            print(f"  {z[i]:.2f} mm: {text}")
        for axis, mm in zip(spectra, (3, 6, 10), strict=True):
            if z[-1] < mm - 0.05:
                continue
            w, s = levels(file, mm)
            axis.plot(w, s, color=f"C{k}", lw=1.2, label=label)
            above = w[(s > -7) & (w > 0.4)]  # the index data start at 0.4 um
            blue = (w > 0.42) & (w < 0.75)
            print(
                f"  spectrum {mm} mm: 1e-7 from {above.min():.3f} to {above.max():.2f} um, "
                f"at 0.54/0.7/1.4/1.8 um "
                + " ".join(f"{np.interp(x, w, s):.1f}" for x in (0.54, 0.7, 1.4, 1.8))
                + (
                    f", blue peak {w[blue][s[blue].argmax()]:.3f} um"
                    if find_peaks(s[blue], height=-7, prominence=0.1)[0].size
                    else ", no blue peak"
                )
            )
        if k == 0:
            image = maps[0].pcolormesh(
                z,
                t[::4],
                np.log10(np.maximum(power[:, ::4].T / 1e13, 1)),
                vmin=2.5,
                vmax=4.3,
                cmap="jet",
                rasterized=True,
            )
            figure.colorbar(image, ax=maps[0], label="log₁₀ on-axis I (GW/cm²)")
            maps[0].set(ylim=(1.5, -1.5), ylabel="t (ps)", title=label)
            w, s = spectra_of(file, slice(None))
            image = maps[1].pcolormesh(
                z,
                w * 1e6,
                np.log10(np.maximum(s / s.max(axis=1, keepdims=True), 1e-9)).T,
                vmin=-7,
                vmax=0,
                cmap="jet",
                rasterized=True,
            )
            figure.colorbar(image, ax=maps[1], label="log₁₀ spectrum (arb.)")
            maps[1].set(ylim=(0.4, 2), ylabel="Wavelength (µm)", title=label)
    dens.plot(z, log, color=f"C{k}", label=label)
    beam.plot(z, fwhm / 2, color=f"C{k}", label=label)
for axis in (*maps, dens, beam):
    axis.set(xlim=(0, 12), xlabel="z (mm)")
dens.set(ylim=(16, 22), ylabel="log₁₀ peak on-axis density (cm⁻³)")
dens.legend(fontsize=8)
beam.set(ylim=(0, 16), ylabel="Fluence half width (µm)")
spectra[0].set_ylabel("log₁₀ spectrum (arb.)")
spectra[0].legend(fontsize=8)
figure.savefig(options.figure, dpi=130)
