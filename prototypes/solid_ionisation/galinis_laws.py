# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later
"""The YAG carrier laws that galinis_yag.py runs and galinis_process.py recomputes.

Written by Claude. Two sets: ``galinis``, the paper's own numbers with a chosen mass and
rate scale, and ``measured``, optmat's provisional YAG set (gap 7.7 eV, mass 0.6,
collision time 1 fs, 4.63e27 m^-3, no trapping; Keldysh scaled to the five-photon
absorption of Okhrimchuk 2009, doi:10.1134/S1054660X09070081, at 800 nm and 10 TW/cm^2).
Avalanche ``xu`` is the 0.7 cm^2/J that Xu 2007 (doi:10.1016/j.optcom.2007.01.079) fits
to YAG's damage thresholds at 800 nm.
"""

import argparse
import dataclasses

from optmat.solid.ionisation import (
    DynamicalAvalanche,
    KeldyshRate,
    NoAvalanche,
    SimpleAvalanche,
    SolidIonisation,
    solid_ionisation,
)
from scipy.constants import e, m_e

WAVELENGTH = 1055e-9
INDEX = 1.8148
AVALANCHES = {
    "none": NoAvalanche(),
    "simple": SimpleAvalanche(),
    "old": SimpleAvalanche(corrected=False),
    "xu": SimpleAvalanche(coefficient=0.7e-4, index=INDEX),
    "dre": DynamicalAvalanche(),
}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the options that choose the laws; give both scripts the same ones."""
    parser.add_argument("--set", choices=("galinis", "measured"), default="galinis")
    parser.add_argument("--avalanche", choices=[*AVALANCHES, "off"], default="old")
    parser.add_argument("--no-drude", action="store_true", help="no carrier current")
    parser.add_argument("--mass", type=float, default=1.0, help="galinis set only")
    parser.add_argument("--scale", type=float, default=2.0, help="galinis set only")
    parser.add_argument("--tau", type=float, default=0.1e-15, help="galinis set only")


def carrier_laws(options: argparse.Namespace) -> SolidIonisation | None:
    """Return the chosen laws, or None with the avalanche "off"."""
    if options.avalanche == "off":
        return None
    laws = solid_ionisation("YAG", WAVELENGTH, avalanche=AVALANCHES[options.avalanche])
    if options.set == "galinis":
        laws = dataclasses.replace(
            laws,
            photoionisation=KeldyshRate(
                WAVELENGTH, 6.5 * e, options.mass * m_e, options.scale
            ),
            gap=6.5 * e,
            reduced_mass=options.mass * m_e,
            # 5.669/5.6 gives their printed cross-section, 5.6e-22 m^2.
            drude_mass=5.669 / 5.6 * m_e,
            density=2.1e28,
            collision_time=options.tau,
            trapping_time=1e-12,
        )
    if options.no_drude:
        # A very heavy carrier neither defocuses nor absorbs (nor drives avalanche).
        laws = dataclasses.replace(laws, drude_mass=1e9 * m_e)
    return laws
