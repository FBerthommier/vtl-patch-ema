# SPDX-License-Identifier: GPL-3.0-or-later
"""Pytest conftest for the VTL->EMA patch tests (vtl-pipeline).

``vtl_pipeline/__init__.py`` imports the full pipeline, whose video
renderer requires ``cairosvg`` (native cairo). On machines without a
native cairo (plain Windows without the GTK runtime) that import
fails and even ``vtl_pipeline.core.ema`` becomes unimportable —
although the EMA module itself never renders SVG. This conftest puts
a minimal import-only ``cairosvg`` stub on ``sys.path`` (and on
``PYTHONPATH`` for CLI subprocess tests) WHEN AND ONLY WHEN the real
package is unavailable. Calling the stub's functions raises, so any
test that actually renders video still fails loudly.
"""
import os
import sys
from pathlib import Path

_SHIM = Path(__file__).resolve().parent / '_shim'


def _real_cairosvg_available() -> bool:
    # ensure a path entry does not shadow a truly working package
    saved = sys.path[:]
    sys.path = [p for p in sys.path if str(_SHIM) != p]
    try:
        import cairosvg  # noqa: F401  (raises if the cairo DLL is missing)
        return True
    except Exception:
        return False
    finally:
        sys.path = saved


if not _real_cairosvg_available():
    sys.path.insert(0, str(_SHIM))
    os.environ['PYTHONPATH'] = (
        str(_SHIM) + os.pathsep + os.environ.get('PYTHONPATH', ''))
