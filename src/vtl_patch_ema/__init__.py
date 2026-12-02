# SPDX-FileCopyrightText: 2026 Frédéric Berthommier
# SPDX-License-Identifier: GPL-3.0-or-later
"""vtl-patch-ema — virtual-EMA coil trajectories from VocalTractLab.

An adaptation (F. Berthommier, GIPSA-Lab) of the virtual-EMA idea of
Steiner & Richmond (Interspeech 2009): material-point coil trajectories
computed on the mid-sagittal contours of a VocalTractLab .tract file,
for cross-pipeline comparison (vtl-pipeline, covtl-pipeline, other EMA
sources).
"""
from vtl_patch_ema.ema import (
    EmaExtractor,
    EmaResult,
    EMA_COILS_DEFAULT,
    EMA_COIL_CATALOG,
    extract_ema_from_array,
    extract_ema_from_tract,
)
from vtl_patch_ema.ema_writer import write_ema

__version__ = '0.1.0'

__all__ = [
    'EmaExtractor', 'EmaResult', 'EMA_COILS_DEFAULT', 'EMA_COIL_CATALOG',
    'extract_ema_from_array', 'extract_ema_from_tract', 'write_ema',
    '__version__',
]
