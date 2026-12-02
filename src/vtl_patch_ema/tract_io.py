# -*- coding: utf-8 -*-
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

def read_tract(path) -> tuple:
    """Read a VTL .tract -> (data (n, 30), sample_rate)."""
    sr = 400.0
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            if not line.startswith('#'):
                break
            m = re.match(r'#\s*sample_rate:\s*([\d.]+)', line)
            if m:
                sr = float(m.group(1))
    data = np.loadtxt(path, comments='#')
    if data.ndim != 2 or data.shape[1] < 19:
        raise ValueError(f'{path}: unexpected .tract format ({data.shape})')
    return data, sr


# ==========================================================================
# SVG -> PNG rendering (PIL; the VTL SVG = rect + polylines)
# ==========================================================================
