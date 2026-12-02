# SPDX-FileCopyrightText: 2026 Frédéric Berthommier
# SPDX-License-Identifier: GPL-3.0-or-later
"""Canonical VocalTractLab mid-sagittal tract constants.

The 19 tract control parameters of VocalTractLab 2.x (Birkholz) in their
standard order, and the 400 Hz synthesis frame rate of the .tract format.
"""
from __future__ import annotations

#: Synthesis frame rate of the .tract parameter files (Hz).
TRACT_SR: float = 400.0

#: Number of vocal-tract control parameters per frame.
N_TRACT_PARAMS: int = 19

#: Standard order of the 19 tract parameters.
TRACT_PARAM_NAMES: list[str] = [
    'HX', 'HY',          # hyoid
    'JX', 'JA',          # jaw
    'LP', 'LD',          # lips
    'VS', 'VO',          # velum
    'TCX', 'TCY',        # tongue body
    'TTX', 'TTY',        # tongue tip
    'TBX', 'TBY',        # tongue blade
    'TRX', 'TRY',        # tongue root
    'TS1', 'TS2', 'TS3', # tongue shape
]

assert len(TRACT_PARAM_NAMES) == N_TRACT_PARAMS
