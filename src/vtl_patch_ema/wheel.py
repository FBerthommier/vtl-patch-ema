# SPDX-FileCopyrightText: 2026 Frédéric Berthommier
# SPDX-License-Identifier: GPL-3.0-or-later
"""Thin bridge to the vocaltractlab-cython wheel (optional dependency).

Only ``get_outlines`` (the mid-sagittal contours) is required for EMA
extraction; ``tract_state_to_svg`` is additionally used by the overlay
renderer. The wheel also carries the JD3 speaker anatomy at import time.
"""
from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

_VTL = None
_VTL_INIT_ERROR = None


def _wheel():
    global _VTL, _VTL_INIT_ERROR
    if _VTL is None and _VTL_INIT_ERROR is None:
        try:
            import vocaltractlab_cython as _VTL  # noqa: N806
        except Exception as e:  # ImportError or DLL load failure
            _VTL_INIT_ERROR = str(e)
            logger.warning('vocaltractlab-cython unavailable: %s', e)
    if _VTL is None:
        raise ImportError(
            'vocaltractlab-cython is required for this operation '
            f'({ _VTL_INIT_ERROR }). Install it with: '
            'pip install vocaltractlab-cython>=0.0.16')
    return _VTL


def is_vtl_available() -> bool:
    try:
        _wheel()
        return True
    except ImportError:
        return False


def get_outlines(tract_state):
    """Mid-sagittal outlines of a 19-parameter tract state.

    Returns a dict with keys among 'upper', 'lower', 'tongue',
    'epiglottis' (numpy arrays of (x, y) in cm, +x anterior).
    """
    w = _wheel()
    return w.get_outlines(
        np.asarray(tract_state, dtype=np.float64).ravel())
