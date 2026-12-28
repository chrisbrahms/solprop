# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""Plot processed Galinis runs over the paper's density curve. Written by Claude."""

import argparse
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("paper", type=Path)
parser.add_argument("figure", type=Path)
parser.add_argument("runs", nargs="+", help="path=label")
options = parser.parse_args()
z0, log0 = np.loadtxt(options.paper, delimiter=",").T
figure, axis = plt.subplots(figsize=(8, 5), layout="constrained")
axis.plot(z0, log0, "k", lw=4, alpha=0.4, label="Galinis 2015, Fig. 1(c), digitised")
for item in options.runs:
    path, label = item.split("=", 1)
    with h5py.File(path) as file:
        z = file["z"][:] * 1e3
        axis.plot(z, np.log10(file["electron_density"][:] / 1e6 + 1), label=label)
axis.set(xlim=(0.2, 1.5), ylim=(15, 21.7), xlabel="z (mm)")
axis.set_ylabel("log₁₀ on-axis peak carrier density (cm⁻³)")
axis.set_title("YAG, 1055 nm, 1.3 ps: first focus")
axis.legend(loc="lower right")
figure.savefig(options.figure, dpi=130)
