# SPDX-FileCopyrightText: 2026 Frédéric Berthommier
# SPDX-License-Identifier: GPL-3.0-or-later
"""Readers for the two .tract dialects of the pipelines.

* covtl-pipeline: one state per line (19 tract + 11 glottis columns),
  optional ``# sample_rate:`` header;
* vtl-pipeline native: ``<glottis model>`` + ``<n_states>`` header then
  glottis/tract line pairs.
Both return ``(data (n, 30), sample_rate)`` with the 19 tract columns
first.
"""
from __future__ import annotations

import re

import numpy as np

def read_tract(path):
    """Read a VTL .tract file -> (data (n, 30), sample_rate).

    Supports both formats:
      - covtl-pipeline: single line per state with 19+11 cols + header
      - vtl-pipeline native: alternating glottis/tract lines with
        `Geometric glottis` + n_states header
    """
    import re
    import numpy as np
    sr = 400.0
    with open(path, encoding='utf-8', errors='replace') as f:
        lines = f.readlines()
    for line in lines:
        if line.startswith('#'):
            m = re.match(r'#\s*sample_rate:\s*([\d.]+)', line)
            if m:
                sr = float(m.group(1))
    non_comment = [ln.strip() for ln in lines if ln.strip()
                   and not ln.strip().startswith('#')]
    if not non_comment:
        raise ValueError(f'{path}: empty .tract file')
    try:
        float(non_comment[0].split()[0])
        first_line_numeric = True
    except (ValueError, IndexError):
        first_line_numeric = False
    if not first_line_numeric:
        data_lines = non_comment[2:]
        if len(data_lines) % 2 != 0:
            raise ValueError(
                f'{path}: vtl-pipeline .tract has odd number of '
                f'data lines')
        n_states = len(data_lines) // 2
        glottis_arr = np.zeros((n_states, 11), dtype=np.float64)
        tract_arr = np.zeros((n_states, 19), dtype=np.float64)
        for i in range(n_states):
            g_line = data_lines[2 * i].split()
            t_line = data_lines[2 * i + 1].split()
            glottis_arr[i, :len(g_line)] = [float(x) for x in g_line]
            tract_arr[i, :len(t_line)] = [float(x) for x in t_line]
        data = np.concatenate([tract_arr, glottis_arr], axis=1)
    else:
        data = np.loadtxt(path, comments='#')
        if data.ndim != 2 or data.shape[1] < 19:
            raise ValueError(f'{path}: unexpected .tract format ({data.shape})')
    return data, sr
