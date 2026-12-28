# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""Table of processed Galinis runs against the paper's Fig. 1(c). Written by Claude."""

import argparse
from pathlib import Path

import h5py
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("paper", type=Path, help="CSV: z (mm), log10 density (cm^-3)")
parser.add_argument("runs", type=Path, nargs="+")
options = parser.parse_args()
z0, log0 = np.loadtxt(options.paper, delimiter=",").T
grid = np.arange(0.6, 1.51, 0.1)
print("paper".ljust(24), np.round(np.interp(grid, z0, log0), 2))
for path in options.runs:
    with h5py.File(path) as file:
        z = file["z"][:] * 1e3
        log = np.log10(np.maximum(file["electron_density"][:] / 1e6, 1))
        top = file["on_axis_intensity"][:].max(axis=1) / 1e16
        kept = file["energy"][-1] / file["energy"][0]
    use = (z >= 0.6) & (z <= 1.5)
    rms = np.sqrt(np.mean((log[use] - np.interp(z[use], z0, log0)) ** 2))
    i = int(log.argmax())
    print(
        path.stem.ljust(24),
        np.round(np.interp(grid, z, log), 2),
        f"rms {rms:.2f} peak {10 ** log[i]:.2e} at {z[i]:.2f} mm, largest "
        f"{top.max():.1f} TW/cm2, passes 1e16 at {np.interp(16, log[:i], z[:i]):.2f},"
        f" loss {100 * (1 - kept):.0f}%",
    )
