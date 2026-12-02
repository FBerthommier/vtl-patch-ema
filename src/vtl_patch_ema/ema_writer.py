# SPDX-FileCopyrightText: 2026 Frédéric Berthommier
# SPDX-License-Identifier: GPL-3.0-or-later
# -*- coding: utf-8 -*-
"""
ema_writer.py
============
Multi-format writers for :class:`vtl_synth.core.ema.EmaResult`.

Supported output formats
------------------------
1. **CSV** (``.csv``) — one row per frame, columns
   ``t_ms, x_T1, y_T1, x_T2, y_T2, …``. Easy to load in pandas / R /
   Excel. Recommended for analysis pipelines.

2. **JSON** (``.json``) — structured payload with metadata
   (sample_rate, coils, duration, mode) + the trajectory array.
   Recommended for programmatic consumption.

3. **Posit-style text** (``.pos``) — header with the coil list and
   sampling rate, then one row per frame with ``x y x y ...`` per
   coil. Compatible with the legacy Posit format used by some EMA
   analysis tools.

4. **NumPy binary** (``.npy``) — raw ``(n, k, 2)`` array. No metadata;
   the caller must keep the coil order. Recommended for fast reload
   in Python pipelines.

All writers honour the EMA result's ``sample_rate`` field for the
time column / sample period.

References
----------
- Birkholz, P. (2010+). VocalTractLab 2.4. https://www.vocaltractlab.de/
- Berthommier, F. (2021). arXiv:2111.00868.
- Berthommier, F. (2023). arXiv:2307.02299.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Union

import numpy as np

from vtl_patch_ema.ema import EmaResult

logger = logging.getLogger(__name__)


# ========================================================================== #
# Format selection                                                            #
# ========================================================================== #

def write_ema(result: EmaResult, path: Union[str, Path]) -> Path:
    """Dispatch to the right writer based on the file extension.

    Parameters
    ----------
    result : EmaResult
    path : path
        Output file. The extension selects the format:
        ``.csv`` -> CSV, ``.json`` -> JSON, ``.pos`` -> Posit,
        ``.npy`` -> NumPy binary.

    Returns
    -------
    Path
        Absolute path of the written file.
    """
    p = Path(path)
    ext = p.suffix.lower()
    if ext == '.csv':
        return write_csv(result, p)
    if ext == '.json':
        return write_json(result, p)
    if ext in ('.pos', '.posit'):
        return write_posit(result, p)
    if ext == '.npy':
        return write_npy(result, p)
    raise ValueError(
        f'unsupported EMA file extension {ext!r}. '
        f"Use '.csv', '.json', '.pos' or '.npy'.")


# ========================================================================== #
# CSV writer                                                                  #
# ========================================================================== #

def write_csv(result: EmaResult, path: Union[str, Path]) -> Path:
    """Write the EMA trajectories to a CSV file.

    Columns: ``t_ms`` then ``x_<coil>, y_<coil>`` for each coil.
    The time column is in milliseconds; the (x, y) coordinates are in
    cm in the VTL sagittal plane.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        header = ['t_ms']
        for name in result.coils:
            header += [f'x_{name}', f'y_{name}']
        w.writerow(header)
        period_ms = 1000.0 / result.sample_rate if result.sample_rate else 0.0
        for i in range(result.n_frames):
            row = [f'{i * period_ms:.4f}']
            for k in range(result.n_coils):
                x, y = result.data[i, k]
                row += [f'{x:.4f}', f'{y:.4f}']
            w.writerow(row)
    logger.info('EMA CSV written: %s (%d frames, %d coils)',
                p, result.n_frames, result.n_coils)
    return p.resolve()


# ========================================================================== #
# JSON writer                                                                 #
# ========================================================================== #

def write_json(result: EmaResult, path: Union[str, Path]) -> Path:
    """Write the EMA trajectories to a JSON file with metadata."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'format': 'covtl-pipeline.ema.v1',
        'n_frames': result.n_frames,
        'n_coils': result.n_coils,
        'sample_rate_hz': float(result.sample_rate),
        'duration_s': float(result.duration_s),
        'coils': list(result.coils),
        'mode': result.mode,
        'tract_path': result.tract_path,
        'coordinates': 'VTL sagittal plane, cm, origin at glottis, '
                       '+x anterior, +y superior',
        'data': result.data.tolist(),
    }
    with open(p, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
    logger.info('EMA JSON written: %s (%d frames, %d coils)',
                p, result.n_frames, result.n_coils)
    return p.resolve()


# ========================================================================== #
# Posit-style text writer                                                     #
# ========================================================================== #

def write_posit(result: EmaResult, path: Union[str, Path]) -> Path:
    """Write the EMA trajectories to a Posit-style text file.

    Header (one line)::

        # n_coils sample_rate_hz coil_1 coil_2 ... coil_k

    Then one row per frame, with ``x1 y1 x2 y2 ... x_k y_k`` (cm).
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'w', encoding='utf-8') as f:
        f.write(f'# {result.n_coils} {result.sample_rate} '
                + ' '.join(result.coils) + '\n')
        for i in range(result.n_frames):
            coords = []
            for k in range(result.n_coils):
                x, y = result.data[i, k]
                coords.append(f'{x:.4f} {y:.4f}')
            f.write(' '.join(coords) + '\n')
    logger.info('EMA Posit written: %s (%d frames, %d coils)',
                p, result.n_frames, result.n_coils)
    return p.resolve()


# ========================================================================== #
# NumPy binary writer                                                         #
# ========================================================================== #

def write_npy(result: EmaResult, path: Union[str, Path]) -> Path:
    """Write the raw ``(n_frames, n_coils, 2)`` array as a NumPy file.

    No metadata is stored; the caller must keep the coil order
    (``result.coils``) and the sample rate (``result.sample_rate``).
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, result.data)
    logger.info('EMA npy written: %s (%d frames, %d coils)',
                p, result.n_frames, result.n_coils)
    return p.resolve()


__all__ = [
    'write_ema',
    'write_csv',
    'write_json',
    'write_posit',
    'write_npy',
]
