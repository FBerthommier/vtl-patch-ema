# SPDX-License-Identifier: GPL-3.0-or-later
"""Import-only cairosvg stub (no native cairo on this machine).

Injected by tests/conftest.py ONLY when the real cairosvg package is
unavailable. Importing this module succeeds so that
``vtl_pipeline.video.renderer`` (imported transitively by the package
``__init__``) loads; calling any conversion function raises, since
there is no cairo to back it. The EMA extraction path never converts
SVG and is unaffected.
"""


def _unavailable(*args, **kwargs):
    raise RuntimeError(
        'cairosvg stub: native cairo is not installed on this machine; '
        'SVG rendering is unavailable (EMA extraction does not need it)')


svg2png = svg2ps = svg2pdf = svg2rlg = _unavailable
