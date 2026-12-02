# SPDX-FileCopyrightText: 2026 Frédéric Berthommier
# SPDX-License-Identifier: GPL-3.0-or-lATER
# -*- coding: utf-8 -*-
"""
ema.py
======
EMA (Electromagnetic Articulography) simulation from VTL anchor points.

This module extracts EMA-style coil trajectories from a VocalTractLab
``.tract`` file (400 Hz, 19 tract parameters per frame). Each frame is
converted to a set of (x, y) coordinates representing the position of
standard EMA coils placed on the articulators.

Two extraction modes
--------------------
1. ``mode='vtl'`` (default, anatomically accurate): uses the VTL
   geometric API ``get_outlines(tract_state)`` to obtain the mid-
   sagittal contour. Coils are placed once (anatomical initialisation)
   then **tracked as material points** on segmented anatomical chains
   (see *Coil anchoring* below). Requires ``vocaltractlab-cython >=
   0.0.16`` and an active ``.speaker`` file.

2. ``mode='approx'`` (fallback, no VTL wheel needed): computes
   (x, y) from the 19 VTL parameters directly using a simplified
   affine mapping derived from the COVTL parameter semantics. Less
   accurate — useful for testing I/O and writers in environments
   without the VTL wheel. The affine mapping is parametric, hence
   naturally "glued" (continuous) — no tracking needed.

Coil anchoring: material-point tracking (v2/v3)
-----------------------------------------------
A real EMA coil is **glued to one tissue point**: its trajectory must
be continuous, must never jump between anatomical layers (tongue
mucosa vs sublingual base, lip vs incisor) and must not drift along
the surface. Selecting "the most anterior contour point" at every
frame violates all three: the argmax vertex is not the same material
point when LP/LD/JA/TTY vary, so the anchor slides along the tissue
("patinage") and can flip between layers.

The extractor therefore works in two phases:

1. **Initialisation (frame 0)** — each contour is split into
   anatomical *chains* (:func:`_segment_contour`) and the classical
   heuristics (max-x + tie-breaks, arc distances 1.5/3.0 cm for
   T2/T3, vermillion fraction of the lip arc for LL) select the
   initial material point of every coil, stored as ``(chain, s, pos)``
   where ``s`` is an arc-length coordinate on the contour.

2. **Tracking (every frame)** — for each coil the new position is
   the point of its **own chain** (layer changes are impossible by
   construction) minimising::

       d(pos, pos_pred)^2 + lambda * (m - m_ref)^2

   with ``pos_pred = pos_{t-1}`` (persistence), ``m`` a per-coil
   MEMORY coordinate and a bounded arc window (±0.5 cm/frame). The
   update is a continuous interpolation on the chain polyline (no
   vertex snapping). Guardrails: steps > 1 cm/frame are rejected
   (previous position held, event counted); a coil lost for 40
   frames is re-initialised anatomically.

v3 — anchored memories. The memory coordinate defines what "the same
tissue point" means, and must be referenced to tissue that is RIGID
or MOVES WITH the articulator the coil measures:

* the outline-ROOT arc of the lower outline is deformed by HX/HY
  (hyoid/pharynx, measured ±1.6 cm over a phrase): a root-memory
  JAW/LL pair follows the larynx, not the jaw — the two coils
  covaried exactly as users observed on JD3;
* an ANCHORED memory recomputes its anatomical reference each frame:
  ``'incisor'`` (JAW) is the arc distance to the detected
  lower-incisor bottom (tall-wall structural detector + temporal
  gate), ``'lip'`` (LL) is a FIXED setpoint on the fraction of the
  lip arc between the incisor bottom and the lip tip — a pure
  differential memory is a damper without anchor (the coil cannot
  follow the quasi-uniform lip stretch) and an absolute tip distance
  ratchets through the lip fold; the fraction setpoint follows the
  lip with zero net drift.

The 19 VTL parameters (cf. ``constants.py``)::

    HX  HY  JX  JA  LP  LD  VS  VO  TCX TCY TTX TTY TBX TBY TRX TRY TS1 TS2 TS3
     0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16  17  18

Standard EMA coils (default set, 6 coils)
----------------------------------------
================  ===================================================
Coil name         Anatomical landmark
================  ===================================================
``T1``            Tongue tip (apex)         <- tongue surface chain
``T2``            Tongue blade (laminal)    <- 1.5 cm back from T1
``T3``            Tongue dorsum (dorsal)    <- 3.0 cm back from T1
``UL``            Upper lip                 <- upper anterior chain
``LL``            Lower lip (vermillion)    <- lip-arc fraction anchor
``JAW``           Jaw (lower incisor)       <- incisor-bottom anchor
``VEL``           Velum (soft palate)       <- VS, VO (affine, no contour)
================  ===================================================

References
----------
- Birkholz, P. (2010+). VocalTractLab 2.4. https://www.vocaltractlab.de/
- Berthommier, F. (2021). A mathematical model of the vowel space.
  arXiv:2111.00868. https://arxiv.org/abs/2111.00868
- Berthommier, F. (2023). Why can big.bi be changed to bi.gbi?
  arXiv:2307.02299. https://arxiv.org/abs/2307.02299
- Berthommier, F. (2024). Synthèse de syllabes avec un modèle de Maeda
  piloté par une représentation complexe. JEP 2024.
  https://aclanthology.org/2024.jeptalnrecital-jep.55/
- Berthommier, F. (2025). Articulatory modeling of the S-shaped F2
  trajectories observed in Öhman's VCV syllables. Interspeech 2025.
  HAL: hal-05233039.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from vtl_patch_ema.constants import (
    TRACT_SR,
    N_TRACT_PARAMS,
    TRACT_PARAM_NAMES,
)

logger = logging.getLogger(__name__)


# ========================================================================== #
# Coil catalogue and default coil set                                        #
# ========================================================================== #

#: Catalogue of all supported EMA coils and a short anatomical note.
EMA_COIL_CATALOG: Dict[str, str] = {
    'T1':  'Tongue tip (apex)         — derived from TTX, TTY',
    'T2':  'Tongue blade (laminal)   — derived from TBX, TBY',
    'T3':  'Tongue dorsum (dorsal)    — derived from TCX, TCY',
    'UL':  'Upper lip                 — derived from LP, LD, JX',
    'LL':  'Lower lip                 — derived from LP, LD, JX',
    'JAW': 'Jaw (mentum)              — derived from JX, JA',
    'VEL': 'Velum (soft palate)       — derived from VS, VO',
    # Optional, non-standard coils kept for research use
    'TR':  'Tongue root               — derived from TRX, TRY',
    'HX':  'Hyoid reference            — derived from HX, HY',
}

#: Default coil set (6 coils) — the standard Carstens AG500
#: articulatory measurement setup used in the EMA literature.
#: The velum (VEL) coil is intentionally excluded from the default
#: set: ``get_outlines`` does not expose the velum contour, so the
#: only available estimate is the affine fallback (VS/VO-driven),
#: which has limited anatomical value for downstream analysis.
EMA_COILS_DEFAULT: Tuple[str, ...] = (
    'T1', 'T2', 'T3', 'UL', 'LL', 'JAW',
)


# ========================================================================== #
# Indices of the VTL parameters used by the EMA extractor                    #
# ========================================================================== #

# Built once from TRACT_PARAM_NAMES (single source of truth) to avoid
# a silent desync if the order ever changes in constants.py.
_PARAM_INDEX: Dict[str, int] = {name: idx for idx, name in
                                enumerate(TRACT_PARAM_NAMES)}

IDX_HX  = _PARAM_INDEX['HX']
IDX_HY  = _PARAM_INDEX['HY']
IDX_JX  = _PARAM_INDEX['JX']
IDX_JA  = _PARAM_INDEX['JA']
IDX_LP  = _PARAM_INDEX['LP']
IDX_LD  = _PARAM_INDEX['LD']
IDX_VS  = _PARAM_INDEX['VS']
IDX_VO  = _PARAM_INDEX['VO']
IDX_TT  = _PARAM_INDEX['TTX']      # 10
IDX_TTY = _PARAM_INDEX['TTY']      # 11
IDX_TB  = _PARAM_INDEX['TBX']      # 12
IDX_TBY = _PARAM_INDEX['TBY']      # 13
IDX_TC  = _PARAM_INDEX['TCX']      # 8
IDX_TCY = _PARAM_INDEX['TCY']      # 9


# ========================================================================== #
# Contour segmentation into anatomical chains                                #
# ========================================================================== #
#
# ``get_outlines`` returns four mid-sagittal contours ('upper',
# 'lower', 'tongue', 'epiglottis') that each MIX several anatomical
# layers along one polyline:
#
#   * ``tongue`` walks the mucosal surface from the root, over the
#     dorsum, down to the apex — then turns under the rim and drops
#     almost vertically to the sublingual base / jaw floor (the
#     "gutter": a 0.6-3 cm near-vertical step near the contour end).
#   * ``upper`` ends with the upper-incisor zigzag followed by the
#     upper-lip outer surface (the anterior-most tissue).
#   * ``lower`` ends with the lower-incisor zigzag followed by the
#     lower-lip outer surface.
#
# The contour point ORDER is not contractual (the wheel may reorder
# vertices across versions) and duplicate vertices are observed.
# The segmentation below therefore relies on GEOMETRY only:
#
#   * tongue surface/base split: the last near-vertical gutter step
#     (|dy| >= 0.6 cm, |dy| >= 2|dx|) among the trailing 8 steps.
#     Works for apex-up AND apex-down postures (a y-threshold does
#     not: the apex itself crosses y=0 between postures).
#   * upper/lower anterior chain: from the max-x vertex, extend
#     along the polyline in both directions while the walk stays
#     smooth (step <= 0.5 cm) and x does not re-advance by more
#     than 0.25 cm (the incisor zigzag hops back forward). The
#     chain covers the inciso-labial complex; the wheel does not
#     expose lip and incisor as separate contours.

@dataclass
class _Chain:
    """One anatomical chain of a contour, with stable arc coordinates.

    Attributes
    ----------
    key : str
        Chain identifier, e.g. 'tongue.surface', 'lower.anterior'.
    pts : ndarray (m, 2)
        Deduplicated polyline of the chain, in contour order.
    s : ndarray (m,)
        Arc-length coordinate of each vertex, measured from the
        START of the (deduplicated) parent outline. Measuring s on
        the full outline — not on the chain alone — keeps the
        coordinate stable when the chain boundaries fluctuate by one
        vertex from frame to frame.
    """
    key: str
    pts: np.ndarray
    s: np.ndarray


def _dedup_indices(points: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Indices of the distinct vertices (drops consecutive duplicates)."""
    keep = [0]
    for i in range(1, len(points)):
        if float(np.hypot(points[i, 0] - points[keep[-1], 0],
                          points[i, 1] - points[keep[-1], 1])) > tol:
            keep.append(i)
    return np.asarray(keep, dtype=int)


def _split_tongue_at_gutter(pts: np.ndarray,
                            tail: int = 8,
                            min_dy: float = 0.6) -> int:
    """Index k of the dominant gutter step: surface = pts[:k+1].

    The sublingual base hangs below the tongue surface and connects
    to it through a near-vertical step (0.6-3 cm, |dy| >= 2|dx|).
    Among the trailing ``tail`` steps the DOMINANT (largest |dy|)
    vertical step is the gutter — picking the dominant rather than
    the last one keeps the split index stable frame-to-frame when
    smaller vertical wobbles exist near the contour end. When no
    gutter exists the contour carries no separate base layer and
    everything is surface.
    """
    n = len(pts)
    if n < 4:
        return n - 1
    d = np.diff(pts, axis=0)
    lo = max(0, n - 1 - tail)
    best_i, best_dy = -1, min_dy
    for i in range(lo, n - 1):
        dx, dy = float(d[i, 0]), float(d[i, 1])
        step = float(np.hypot(dx, dy))
        if abs(dy) >= best_dy and abs(dy) >= 2.0 * abs(dx) and step >= min_dy:
            best_i, best_dy = i, abs(dy)
    if best_i < 0:
        return n - 1
    return best_i


def _anterior_run(pts: np.ndarray,
                  max_step: float = 0.5,
                  x_hop: float = 0.25,
                  min_pts: int = 3) -> np.ndarray:
    """Indices of the anterior (inciso-labial) chain of a contour.

    From the max-x vertex, extend along the polyline in BOTH
    directions while (a) consecutive steps stay <= ``max_step`` and
    (b) x does not re-advance by more than ``x_hop`` (the incisor
    zigzag hops back toward the front). If the resulting run is
    shorter than ``min_pts`` the thresholds are relaxed once (some
    speakers expose a very short lip segment).
    """
    n = len(pts)
    i_star = int(np.argmax(pts[:, 0]))

    def walk(stop_step: float, stop_hop: float) -> List[int]:
        run = [i_star]
        for direction in (-1, +1):
            i = i_star
            while 0 <= i + direction < n:
                j = i + direction
                step = float(np.hypot(pts[j, 0] - pts[i, 0],
                                      pts[j, 1] - pts[i, 1]))
                xhop = float(pts[j, 0] - pts[i, 0])
                if step > stop_step or xhop > stop_hop:
                    break
                run.append(j)
                i = j
        return sorted(set(run))

    run = walk(max_step, x_hop)
    if len(run) < min_pts:
        relaxed = walk(max_step * 1.6, x_hop * 1.6)
        if len(relaxed) > len(run):
            run = relaxed
    return np.asarray(run, dtype=int)


def _segment_contour(points: np.ndarray,
                     kind: str) -> Dict[str, np.ndarray]:
    """Split one contour into anatomical chains (index arrays).

    Parameters
    ----------
    points : ndarray (n, 2)
        Contour vertices (contour order, duplicates tolerated).
    kind : {'tongue', 'upper', 'lower', 'any'}
        Which anatomical splitting rules to apply. 'any' returns the
        whole (deduplicated) contour as a single chain.

    Returns
    -------
    dict
        Maps chain label ('surface', 'base', 'anterior', 'all') to
        an index array into the DEDUPLICATED vertex sequence.
    """
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 2:
        return {}
    keep = _dedup_indices(points)
    pts = points[keep]
    if kind == 'tongue':
        if len(pts) >= 4:
            k = _split_tongue_at_gutter(pts)
            chains = {'surface': np.arange(0, k + 1)}
            if k + 1 < len(pts):
                chains['base'] = np.arange(k + 1, len(pts))
            return chains
        # Degenerate tongue contour: no gutter detectable, everything
        # is surface (the base layer, if any, is not separable).
        return {'surface': np.arange(len(pts))}
    if kind in ('upper', 'lower'):
        run = _anterior_run(pts)
        out = {'anterior': run,
               'full': np.arange(len(pts))}
        return out
    return {'all': np.arange(len(pts))}


def _segment_outlines(outlines: Dict[str, np.ndarray]) -> Dict[str, _Chain]:
    """Segment every relevant outline into named anatomical chains.

    Returns a dict of :class:`_Chain` keyed by coil-facing names:

    - ``'tongue.surface'`` — mucosal surface (root -> dorsum -> apex);
    - ``'tongue.base'`` — sublingual base / jaw floor (informational;
      no coil lives there);
    - ``'upper.anterior'`` — upper incisor + lip complex;
    - ``'lower.anterior'`` — lower incisor + lip complex.
    """
    out: Dict[str, _Chain] = {}
    for name, kind, label in (('tongue', 'tongue', 'tongue'),
                              ('upper', 'upper', 'upper'),
                              ('lower', 'lower', 'lower')):
        raw = outlines.get(name)
        if raw is None or len(raw) < 3:
            continue
        pts = np.asarray(raw, dtype=np.float64)
        keep = _dedup_indices(pts)
        pts_d = pts[keep]
        seg = np.hypot(*np.diff(pts_d, axis=0).T)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        chains = _segment_contour(pts, kind)
        for chain_label, idx in chains.items():
            if len(idx) == 0:
                continue
            out[f'{label}.{chain_label}'] = _Chain(
                key=f'{label}.{chain_label}',
                pts=pts_d[idx],
                s=cum[idx])
    return out


def _chain_candidates(chain: _Chain,
                      ds: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    """Dense resampling of a chain: positions P (M, 2) and arc coords S.

    Candidates include the exact vertices plus interpolated points
    every ``ds`` cm, so the tracked position is continuous along the
    tissue (no vertex snapping). ``np.interp`` over the monotone
    cumulative arc realises exactly the polyline parametrisation.
    """
    cum = np.concatenate([[0.0], np.cumsum(
        np.hypot(*np.diff(chain.pts, axis=0).T))])
    total = float(cum[-1])
    grid = np.arange(0.0, total, ds)
    s = np.unique(np.concatenate([grid, cum]))
    x = np.interp(s, cum, chain.pts[:, 0])
    y = np.interp(s, cum, chain.pts[:, 1])
    return np.column_stack([x, y]), chain.s[0] + s


def _project_onto_chain(chain: _Chain,
                        pos: Tuple[float, float],
                        ds: float = 0.05) -> Tuple[float, Tuple[float, float]]:
    """Nearest dense candidate of ``chain`` to ``pos`` -> (s, on-chain pos)."""
    P, S = _chain_candidates(chain, ds=ds)
    j = int(np.argmin((P[:, 0] - pos[0]) ** 2 + (P[:, 1] - pos[1]) ** 2))
    return float(S[j]), (float(P[j, 0]), float(P[j, 1]))


# ========================================================================== #
# Anatomical landmark identification (initialiser for the tracker)           #
# ========================================================================== #

def _refine_maxx_subvertex(
    points: np.ndarray,
    i: int,
) -> Tuple[float, float]:
    """Sub-vertex refinement of a max-x landmark.

    The contour vertices are ~0.2-0.7 cm apart: snapping the anchor to
    the argmax vertex leaves residual 0.2-0.7 cm steps each time the
    extremum crosses to the next vertex. A parabolic fit of x over the
    vertex and its two neighbours locates the extremum continuously in
    index space; the position is then linearly interpolated. Falls back
    to the vertex itself at the contour ends or on degenerate fits.
    """
    n = len(points)
    if i <= 0 or i >= n - 1:
        return tuple(points[i])
    x0, x1, x2 = points[i - 1, 0], points[i, 0], points[i + 1, 0]
    denom = x0 - 2.0 * x1 + x2
    if abs(denom) < 1e-9:
        return tuple(points[i])
    d = 0.5 * (x0 - x2) / denom
    if not (-0.5 <= d <= 0.5):
        d = max(-0.5, min(0.5, d))
    pos = points[i] + d * 0.5 * (points[i + 1] - points[i - 1])
    return tuple(pos)


def _point_at_arc_back(
    points: np.ndarray,
    cum: np.ndarray,
    i_ref: int,
    dist_cm: float,
) -> Tuple[float, float]:
    """Continuous position at ``dist_cm`` back along the arc from ``i_ref``.

    Linear interpolation between the two contour vertices bracketing the
    target arc length — avoids the discrete jumps (vertex snapping) of a
    plain ``argmin`` on the cumulative arc array, which made the lip and
    jaw coil positions quantized frame-to-frame.
    """
    target = max(0.0, cum[i_ref] - dist_cm)
    if cum[i_ref] < dist_cm:
        # Not enough arc behind the reference point (it sits at the
        # contour end): walk FORWARD along the arc instead, so the
        # coil stays at the requested tissue distance.
        target = cum[i_ref] + dist_cm
    if target <= 0.0:
        return tuple(points[0])
    j = int(np.searchsorted(cum, target))
    if j <= 0:
        return tuple(points[0])
    if j >= len(points):
        return tuple(points[-1])
    c0, c1 = cum[j - 1], cum[j]
    w = 0.0 if c1 == c0 else (target - c0) / (c1 - c0)
    return tuple(points[j - 1] + w * (points[j] - points[j - 1]))


def _refine_extremum_subvertex(
    points: np.ndarray,
    i: int,
    mode: str = 'min_y',
) -> Tuple[float, float]:
    """Sub-vertex refinement of a min-y / max-y extremum.

    Same idea as :func:`_refine_maxx_subvertex`: a parabolic fit of y
    over the vertex and its two neighbours locates the extremum
    continuously in index space, so the JAW coil pinned to the incisor
    corner does not staircase between adjacent bottom vertices.
    """
    n = len(points)
    if i <= 0 or i >= n - 1:
        return tuple(points[i])
    y0, y1, y2 = points[i - 1, 1], points[i, 1], points[i + 1, 1]
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-9:
        return tuple(points[i])
    d = 0.5 * (y0 - y2) / denom
    if not (-0.5 <= d <= 0.5):
        d = max(-0.5, min(0.5, d))
    pos = points[i] + d * 0.5 * (points[i + 1] - points[i - 1])
    return tuple(pos)


def _point_at_arc(
    points: np.ndarray,
    cum: np.ndarray,
    s_target: float,
) -> Tuple[float, float]:
    """Continuous position at arc coordinate ``s_target`` on the polyline.

    Linear interpolation between the two vertices bracketing the target.
    """
    if s_target <= 0.0:
        return tuple(points[0])
    if s_target >= cum[-1]:
        return tuple(points[-1])
    j = int(np.searchsorted(cum, s_target))
    if j <= 0:
        return tuple(points[0])
    if j >= len(points):
        return tuple(points[-1])
    c0, c1 = cum[j - 1], cum[j]
    w = 0.0 if c1 == c0 else (s_target - c0) / (c1 - c0)
    return tuple(points[j - 1] + w * (points[j] - points[j - 1]))


def _forward_rise(pts: np.ndarray, i: int, span: float = 1.0,
                  ahead: int = 8) -> float:
    """Total upward rise of the contour walking forward from vertex i.

    Distinguishes the incisor LINE (a ~1 cm tall vertical wall) from
    the rounded lip bulge (a 0.2-0.4 cm local hump whose two-vertex
    wall can look equally steep): on JD3 "bonjour" the protruded lip
    face develops a steep local wall that is MORE ANTERIOR than the
    incisor line and captured the most-anterior-wall rule six times
    per phrase. The total rise separates the two structures
    (incisor 0.67-0.91 cm vs lip bulge 0.23 cm, measured).
    """
    y0, x0 = float(pts[i, 1]), float(pts[i, 0])
    best = -1e9
    for j in range(i + 1, min(i + 1 + ahead, len(pts))):
        if float(pts[j, 0]) > x0 + span:
            break
        best = max(best, float(pts[j, 1]))
    return (best - y0) if best > -1e8 else 0.0


def _incisor_extremum(
    pts: np.ndarray,
    tip_idx: int,
    mode: str = 'min_y',
    min_wall: float = 0.30,
    x_near: float = 0.25,
    x_far: float = 2.6,
    min_rise: float = 0.50,
) -> Optional[int]:
    """Index of the incisor-line extremum in the anterior window.

    The lower outline ends with: mentum/floor, the near-VERTICAL line
    of the lower incisor whose bottom is a sharp min-y extremum, then
    the outer lower-lip surface rising to the lip tip. Symmetrically
    the upper outline carries the upper-incisor tip as a max-y
    extremum between the teeth zigzag and the upper lip.

    Detection is STRUCTURAL and two-stage: among the vertices whose
    wall towards the lip rises (lower incisor, mode='min_y') or
    descends (upper incisor, mode='max_y') by at least ``min_wall``
    cm over their two forward vertices — the incisor vertical line —
    the MOST ANTERIOR one is the line's bottom / tip (posterior steep
    walls belong to the hyoid/thyroid region and are excluded). For
    the lower incisor an additional TALLNESS filter (``min_rise``)
    keeps only walls whose total forward rise reaches the tooth-line
    height: a protruded, rounded lower lip exposes a locally steep
    but short bulge that is more anterior than the incisor line and
    would otherwise capture the rule (measured on JD3: lip bulge rise
    0.23 cm vs incisor line 0.67-0.91 cm). When no vertex has a steep
    tall wall (e.g. lips protruded AND open: the lip surface
    flattens), the extremum falls back to the plain min/max-y vertex
    of the window (the flat floor behind the chin is at incisor
    height on most speakers), guarded by a residual wall >= 0.15 cm.
    The wide window tolerates lip protrusion (the tip moves, the
    incisor line does not).

    Returns the extremum index, or None when no valid extremum exists
    (the caller falls back to the tip-referenced placement).
    """
    pts = np.asarray(pts, dtype=np.float64)
    n = len(pts)
    x_tip = float(pts[tip_idx, 0])
    lo_x, hi_x = x_tip - x_far, x_tip - x_near

    def _wall(i: int) -> float:
        j1 = i + 1
        if j1 >= n:
            return -1e9
        if i + 2 >= n:
            y_fwd = float(pts[j1, 1])
        elif mode == 'max_y':
            y_fwd = float(min(pts[j1, 1], pts[i + 2, 1]))
        else:
            y_fwd = float(max(pts[j1, 1], pts[i + 2, 1]))
        return (y_fwd - float(pts[i, 1])) if mode == 'min_y' \
            else (float(pts[i, 1]) - y_fwd)

    win = [i for i in range(n) if lo_x <= float(pts[i, 0]) <= hi_x]
    if not win:
        return None

    # stage 1: most anterior steep wall; for the lower incisor the
    # wall must moreover be TALL (tooth line, not a lip bulge)
    steep = [i for i in win if _wall(i) >= min_wall]
    if mode == 'min_y':
        tall = [i for i in steep if _forward_rise(pts, i) >= min_rise]
        if tall:
            return int(max(tall, key=lambda i: float(pts[i, 0])))
    elif steep:
        return int(max(steep, key=lambda i: float(pts[i, 0])))

    # stage 2: plain extremum of the window, guarded by a residual
    # wall. The window is NARROWED to the anterior 1.6 cm for the
    # lower incisor: with an open jaw the mouth FLOOR can hang lower
    # than the incisor bottom (JD3 valence start: floor vertex at
    # x=4.39 wins the wide-window min-y and the reference jumps onto
    # the floor); the incisor line is always within 1.6 cm of the tip.
    ys_win = ([i for i in win
               if float(pts[i, 0]) >= x_tip - 1.6] if mode == 'min_y'
              else win)
    if not ys_win:
        ys_win = win
    ys = [float(pts[i, 1]) for i in ys_win]
    y_ext = min(ys) if mode == 'min_y' else max(ys)
    tied = [i for i in ys_win if abs(float(pts[i, 1]) - y_ext) <= 0.05]
    i_ext = int(max(tied, key=lambda i: float(pts[i, 0])))
    return i_ext if _wall(i_ext) >= 0.15 else None


def _pick_anterior(
    points: np.ndarray,
    tie: str = 'max_y',
    win_cm: float = 0.15,
    prev_idx: Optional[int] = None,
    hysteresis: int = 8,
    allowed: Optional[np.ndarray] = None,
) -> int:
    """Index of the anterior-most contour point, with stable tie-breaks.

    The VTL outlines carry several tissue layers (tongue apex AND its
    under-surface, lip AND incisor). A plain ``argmax(x)`` flips between
    two near-equal-x regions frame-to-frame, producing 2-3 cm jumps in
    the coil trajectories. Three stabilisers are applied:

    - **allowed mask**: restrict the search to plausible tissue points
      (e.g. the upper mucosal half of the tongue contour), so a
      different layer can never win.
    - **tie-break**: among the points within ``win_cm`` of max-x, select
      the ``max_y`` one (upper mucosal / vermillion surface) or the
      ``min_y`` one (incisor edge / under-surface), per ``tie``.
    - **hysteresis**: when ``prev_idx`` is given, restrict the argmax
      search to ``[prev-hysteresis, prev+hysteresis]`` so the anchor
      tracks one tissue point instead of re-selecting globally.

    Returns the selected index (falling back to the global argmax when
    the candidate set is degenerate).
    """
    if allowed is not None and len(allowed):
        pool = np.asarray(allowed)
    else:
        pool = np.arange(len(points))
    if prev_idx is not None and 0 <= prev_idx < len(points):
        near = pool[(pool >= prev_idx - hysteresis) & (pool <= prev_idx + hysteresis)]
        if len(near):
            pool = near
    if not len(pool):
        pool = np.arange(len(points))
    i_max = int(pool[int(np.argmax(points[pool, 0]))])
    win = pool[points[pool, 0] > points[i_max, 0] - win_cm]
    if not len(win):
        return i_max
    ys = points[win, 1]
    return int(win[int(np.argmax(ys) if tie == 'max_y' else np.argmin(ys))])


def _landmarks_from_chains(chains: Dict[str, _Chain],
                           prev: Optional[Dict[str, int]] = None,
                           ) -> Dict[str, Tuple[float, float]]:
    """Anatomical initialisation of every coil on segmented chains.

    This is the frame-0 / re-initialisation heuristic. Per coil:

    - **T1 (tongue tip)**: on the ``tongue.surface`` chain only (the
      sublingual base is not even a candidate): max-x point; if a
      point within 0.3 cm in x lies > 0.5 cm HIGHER, that upper one
      is the apex (mucosal top surface above the rim).
    - **T2 / T3**: 1.5 / 3.0 cm back along the surface-chain arc from
      T1 (laminal / dorsal sites, Carstens AG500 standard).
    - **UL (upper lip)**: 0.5 cm forward along the arc from the
      **upper-incisor tip** (max-y extremum of the teeth zigzag) —
      the lip tissue referenced to the rigid incisor, as in real
      EMA setups. Tip-referenced fallback when the extremum is not
      detectable.
    - **JAW**: attached on the **bottom extremum of the lower-
      incisor vertical line** (min-y extremum of the full lower
      outline, searched 0.9 cm behind the lip tip) — rigid, jaw-
      driven only, impossible for the lip to capture in protrusion.
      Tip-referenced fallback.
    - **LL (lower lip)**: at a fixed FRACTION of the lip arc from
      the **lower-incisor bottom extremity** towards the lip tip
      (:data:`LL_LIP_FRAC` = 0.65, mid-outer face / vermillion) —
      the initialisation sits on tissue that moves with the lip
      gestures (a constant distance to the incisor made LL a rigid
      twin of JAW, blind to LP/LD).

    ``prev`` (optional, updated in place) carries chain-local anchor
    indices between calls for temporal hysteresis (legacy callers).
    """
    out: Dict[str, Tuple[float, float]] = {}
    if prev is None:
        prev = {}

    surf = chains.get('tongue.surface')
    if surf is not None and len(surf.pts) >= 3:
        tongue = surf.pts
        # T1: anterior-most point of the UPPER mucosal surface. The
        # chain itself excludes the sublingual base; the tie-break
        # below additionally prefers the mucosal top over the under-
        # rim vertices that curve down behind the apex.
        i0 = _pick_anterior(tongue, tie='max_y',
                            prev_idx=prev.get('tongue'))
        i_t1 = i0
        win = np.flatnonzero(np.abs(tongue[:, 0] - tongue[i0, 0]) < 0.3)
        if len(win):
            i_top = int(win[int(np.argmax(tongue[win, 1]))])
            if tongue[i_top, 1] - tongue[i0, 1] > 0.5:
                i_t1 = i_top
        prev['tongue'] = i_t1
        out['T1'] = _refine_maxx_subvertex(tongue, i_t1)
        # T2, T3: arc-length parametrisation from T1 backwards along
        # the tongue surface (towards the root), with continuous
        # interpolation between contour vertices.
        seg = np.linalg.norm(np.diff(tongue, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        out['T2'] = _point_at_arc_back(tongue, cum, i_t1, 1.5)
        out['T3'] = _point_at_arc_back(tongue, cum, i_t1, 3.0)

    upper = chains.get('upper.anterior')
    if upper is not None and len(upper.pts) >= 2:
        pts = upper.pts
        seg_u = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        cum_u = np.concatenate([[0.0], np.cumsum(seg_u)])
        i_tip = int(np.argmax(pts[:, 0]))
        # UL on the upper lip at a fixed FRACTION (mid-lip) of the
        # upper-incisor-tip -> lip-tip arc — symmetric with LL. (The
        # earlier absolute 0.5 cm from the incisor tip hugs the
        # tooth/lip junction on short-lip speakers, where small real
        # motions are then invisible.) Falls back to a 0.5 cm arc
        # offset when the incisor extremum is not detectable (e.g.
        # smooth synthetic contours without teeth).
        i_up = _incisor_extremum(pts, i_tip, mode='max_y')
        if i_up is not None:
            s_up, s_tt = float(cum_u[i_up]), float(cum_u[i_tip])
            out['UL'] = _point_at_arc(
                pts, cum_u, s_up + UL_LIP_FRAC * (s_tt - s_up))
        else:
            i_ul = _pick_anterior(pts, tie='max_y',
                                  prev_idx=prev.get('upper'))
            out['UL'] = _refine_maxx_subvertex(pts, i_ul)
        prev['upper'] = i_up if i_up is not None else i_tip

    lower_full = chains.get('lower.full')
    lower = chains.get('lower.anterior')
    if lower_full is not None and len(lower_full.pts) >= 2:
        pts = lower_full.pts
        seg_l = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        cum_l = np.concatenate([[0.0], np.cumsum(seg_l)])
        i_tip = int(np.argmax(pts[:, 0]))
        # JAW on the BOTTOM extremum of the lower-incisor vertical
        # line (min-y extremum of the FULL lower outline; the 0.9 cm
        # window behind the lip tip excludes the mentum): a rigid,
        # jaw-driven landmark the lip can never capture in
        # protrusion. LL at a fixed FRACTION of the incisor-to-tip lip
        # arc (mid-outer face, the vermillion site of a real LL coil):
        # a fixed distance to the incisor makes LL a rigid twin of JAW
        # (v2.2 regression: the two coils covaried, LL blind to LP/LD)
        # — as a fraction of the lip arc the initialisation sits on
        # tissue that MOVES with the lip. Tip-referenced fallbacks
        # when the extremum is not detectable.
        i_lo = _incisor_extremum(pts, i_tip, mode='min_y')
        if i_lo is not None:
            out['JAW'] = tuple(pts[i_lo])
            s_lo, s_tt = float(cum_l[i_lo]), float(cum_l[i_tip])
            out['LL'] = _point_at_arc(
                pts, cum_l, s_lo + LL_LIP_FRAC * (s_tt - s_lo))
        else:
            i_inc = _pick_anterior(pts, tie='min_y',
                                   prev_idx=prev.get('lower'))
            out['JAW'] = _refine_maxx_subvertex(pts, i_inc)
            out['LL'] = _point_at_arc_back(pts, cum_l, i_inc, 0.6)
        prev['lower'] = i_lo if i_lo is not None else i_tip

    return out


def _identify_landmarks_from_outlines(
    outlines: Dict[str, np.ndarray],
    prev: Optional[Dict[str, int]] = None,
) -> Dict[str, Tuple[float, float]]:
    """Identify EMA coil landmarks from VTL ``get_outlines`` contours.

    Segments each outline into anatomical chains
    (:func:`_segment_contour`) then applies the classical placement
    heuristics on the chains (:func:`_landmarks_from_chains`). This
    function initialises the material-point tracker; per-frame
    tracking is handled by :class:`_CoilTracker`.

    Parameters
    ----------
    outlines : dict
        Output of ``vocaltractlab_cython.get_outlines(tract_state)``,
        with keys among 'upper', 'lower', 'tongue', 'epiglottis'.
        Each value is an ``(n, 2)`` array of (x, y) contour points in
        VTL sagittal coordinates (cm, origin at the glottis, +x anterior,
        +y superior).
    prev : dict, optional
        Outline-name -> last anchor index (chain-local). Updated in
        place; pass the same dict on the next call for temporal
        hysteresis (legacy per-frame callers).

    Returns
    -------
    dict
        Maps each available coil name to its ``(x, y)`` position.
    """
    chains = _segment_outlines(outlines)
    return _landmarks_from_chains(chains, prev=prev)


# ========================================================================== #
# Material-point tracking                                                    #
# ========================================================================== #

#: Chain on which each contour-tracked coil lives. Layer changes are
#: impossible by construction: the per-frame search never leaves the
#: coil's own chain.
_COIL_CHAIN: Dict[str, str] = {
    'T1': 'tongue.surface',
    'T2': 'tongue.surface',
    'T3': 'tongue.surface',
    'UL': 'upper.anterior',
    # LL and JAW live on the FULL lower outline: the incisor-line
    # bottom extremum lies beyond the lip chain's smoothness
    # boundary (the lip-to-incisor step exceeds the chain's max
    # step), and LL is referenced to that extremity.
    'LL': 'lower.full',
    'JAW': 'lower.full',
}

#: Initial LL placement: fraction of the incisor-bottom -> lip-tip arc
#: (0.65 = mid-outer face of the lower lip, the vermillion site of a
#: real LL coil). Measured on JD3 (v3 probes): 0.5 mutes the LP
#: sensitivity on some phrases (corr 0.68), 0.8 follows the lip best
#: (0.97-0.99) but sits close to the unstable tip zone; 0.65 is the
#: balanced choice (corr(LL_x, LP) 0.89-0.98 on the three phrases).
LL_LIP_FRAC: float = 0.65

#: Initial UL placement: fraction of the upper-incisor-tip -> lip-tip
#: arc (0.5 = mid-lip, symmetric with LL). v3.1 replaced the absolute
#: 0.5 cm arc offset: on short-lip speakers/postures it hugged the
#: tooth/lip junction, making the small real lip motions invisible.
UL_LIP_FRAC: float = 0.5


@dataclass
class _CoilAnchor:
    """Material point of one coil on its anatomical chain."""
    coil: str
    chain: str
    s: float                      # memory arc coordinate (root-origin
                                  # for the tongue surface, tip-referenced
                                  # for the inciso-labial chains)
    pos: Tuple[float, float]      # last accepted (x, y) in cm
    lost: int = 0                 # consecutive held/rejected frames
    s_start: float = 0.0          # memory arc at (re-)initialisation
    vx: float = 0.0               # filtered per-frame velocity (cm),
    vy: float = 0.0               # used by the short-motion prediction


class _CoilTracker:
    """Tracks each coil as a material point glued to its chain.

    Per frame and per coil the new position is the point of the
    coil's chain minimising::

        cost(p) = |p - pos_{t-1}|^2  +  lambda * (s(p) - s_{t-1})^2

    restricted to an arc window of +/-'arc_window_cm' around the
    previous arc coordinate. The first term makes the coil follow
    the moving tissue; the second resists sliding along the surface
    (the "patinage" of a per-frame argmax anchor). Because the
    search happens on one anatomical chain, a layer change (tongue
    surface <-> sublingual base, lip <-> incisor zigzag) cannot
    occur.
    """

    #: weight of the slide-penalty term (cost in cm^2); with 4.0 a
    #: 0.5 cm slide costs 1.0, i.e. as much as a 1 cm position error
    LAMBDA_SLIDE: float = 4.0
    #: max arc motion per frame considered for candidates (cm) —
    #: ~10x the fastest articulatory surface speed at 400 Hz
    ARC_WINDOW_CM: float = 0.5
    #: guardrail: per-frame positional steps above this are rejected
    MAX_STEP_CM: float = 1.0
    #: output speed cap (cm/frame): the tracked point may not move
    #: faster than a physical articulator. Only engages on discrete
    #: contour reshaping (e.g. TS3 shape-parameter steps of the
    #: synthesis engine, which rebuild the outline instantaneously);
    #: the capped position is re-projected onto the chain so the coil
    #: always stays on the tissue surface and catches up over the
    #: next frames.
    OUTPUT_SPEED_CAP_CM: float = 0.14
    #: consecutive lost frames after which a coil is re-initialised
    REINIT_AFTER: int = 40
    #: resampling step of the chain candidates (cm). v3: 0.01 (was
    #: 0.05) — an ANCHORED memory (see '_lip' below) must be able to
    #: follow per-frame reference motions of ~0.002-0.02 cm; with a
    #: 0.05 grid the argmin stays trapped between candidates and the
    #: anchor force never engages (measured: the coil then sits at a
    #: constant raw arc and ignores lip protrusion entirely).
    RESAMPLE_DS: float = 0.01
    #: temporal gate on the incisor reference s_V (cm of arc): the
    #: true incisor bottom moves slowly (<= ~0.01 cm/frame); a jump
    #: larger than the gate is a detector flip (protruded lip bulge
    #: winning the most-anterior-wall rule despite the tallness
    #: filter) and is rejected — the previous reference is held.
    SV_GATE_CM: float = 0.5
    #: minimum incisor-bottom -> lip-tip arc for the '_lip' memory to
    #: apply (below it the fraction is ill-conditioned; raw arc used)
    LIP_ARC_MIN_CM: float = 0.3
    #: Short-motion prediction: with alpha > 0 the positional term of
    #: the cost targets ``pos_pred = pos + v`` where ``v`` is the
    #: EMA-filtered per-frame velocity, instead of the plain previous
    #: position (persistence). MEASURED AND REJECTED (JD3, v3 probe):
    #: alpha=0.3 erases the valence T1 caps (13 -> 1) but degrades
    #: this_is_easy T1 (4 -> 6) and makes the anchored JAW coil drift
    #: (0.11 -> 0.42 cm; 0.96 at alpha=0.15 — the coil's velocity is
    #: mostly reference jitter, so the prediction pushes it off the
    #: incisor bottom); alpha >= 0.7 fails outright (drift 0.50,
    #: repeatability 0.67). No alpha improves every phrase without
    #: degrading another: keep 0.0 (strict persistence). The residual
    #: T1/T2 caps are bounded catch-ups of the engine's discrete TS3
    #: contour-rebuild steps (output speed capped at 0.14 cm/frame by
    #: construction) — an engine artifact, not a tracking defect.
    VEL_ALPHA: float = 0.0
    #: Per-coil memory-origin class for the anti-slide coordinate:
    #:
    #:   'extremum' — arc distance to the chain's max-x vertex,
    #:     recomputed each frame (T1 lives AT the apex, m=0: immune to
    #:     the pharyngeal re-tessellation of the root side);
    #:
    #:   'tip' — arc from the chain's last vertex (UL on the upper-lip
    #:     chain: the anterior tip is the stable end);
    #:
    #:   'incisor' — arc distance to the lower-incisor-line bottom
    #:     s_V(t), recomputed each frame under the SV gate (JAW lives
    #:     AT the incisor bottom, m=0), PLUS a vertical pin to the
    #:     incisor CORNER (the right angle at the bottom of the tooth
    #:     line): the positional cost targets y = corner_y(t) + dy0
    #:     with dy0 fixed at initialisation. The arc reference alone
    #:     lets the coil slide ALONG the (vertical) incisor line when
    #:     the detected reference drifts — measured up to 0.32 cm on
    #:     JD3; the y-pin removes the slide while the arc term keeps
    #:     the coil on the line horizontally.
    #:
    #:   'lip' — ANCHORED setpoint: fraction of the lip arc measured
    #:     from the lip tip towards the incisor reference (lower
    #:     outline: incisor bottom; upper outline: upper-incisor tip),
    #:     scaled to the phrase-initial arc length L0 (memory stays in
    #:     cm units: m = (s_tip(t) - s)/(s_tip(t) - s_V(t)) * L0). The
    #:     setpoint m0 is FIXED at initialisation — the spring pulls
    #:     towards the geometric lip point, not towards the coil's own
    #:     last coordinate. A differential (self-referenced) memory is
    #:     a pure damper: any affine function of the arc coordinate
    #:     has no anchor, so the coil cannot follow the quasi-uniform
    #:     lip stretch (measured: corr(LL_x, LP) stays negative); an
    #:     absolute distance to the lip tip over-follows and ratchets
    #:     (measured on the vtl-native phrases: UL drift 0.39 cm and
    #:     UL-to-incisor distance swinging 0.24-0.99 cm with the 'tip'
    #:     origin; 0.86 cm on valence with the historical lower-lip
    #:     tip origin); the fixed-fraction setpoint follows the lip
    #:     with zero net drift and exact return on rest->rest ramps.
    #:
    #:   'root' (default) — outline-start arc (T2/T3: the dorsal arc
    #:     from the tongue root is stable).
    #:
    #: The failed variants (tip-origin on either lip chain,
    #: per-frame redetected V-origin, root-origin for JAW/LL) are
    #: documented in the README "Known limits" — do not reintroduce
    #: them.
    _COIL_ORIGIN: Dict[str, str] = {
        'T1': 'extremum',
        'UL': 'lip',
        'JAW': 'incisor',
        'LL': 'lip',
    }

    def __init__(self, coils: Sequence[str]) -> None:
        self.coils: List[str] = [c for c in coils if c in _COIL_CHAIN]
        self.anchors: Dict[str, _CoilAnchor] = {}
        self.rejects: Dict[str, int] = {c: 0 for c in self.coils}
        self.holds: Dict[str, int] = {c: 0 for c in self.coils}
        self.reinits: Dict[str, int] = {c: 0 for c in self.coils}
        self.speed_caps: Dict[str, int] = {c: 0 for c in self.coils}
        self.max_step: Dict[str, float] = {c: 0.0 for c in self.coils}
        self._s_t: Dict[str, List[float]] = {c: [] for c in self.coils}
        #: current arc coordinate of the extremum origin per chain
        self._ext_origin_s: Dict[str, float] = {}
        #: per-chain incisor reference s_V (last accepted; lower
        #: outline: incisor-line bottom, upper: upper-incisor tip)
        self._incisor_s: Dict[str, float] = {}
        #: per-chain "genuine corner detected THIS frame" flag — a
        #: False value means the reference is stale and the '_lip'
        #: fraction memory must fall back to the tip-absolute anchor
        self._corner_ok: Dict[str, bool] = {}
        #: per-chain refined incisor-corner position (for the JAW
        #: vertical pin)
        self._corner_pos: Dict[str, Tuple[float, float]] = {}
        #: per-chain lip-tip reference s_tip (argmax-x vertex)
        self._lip_tip_s: Dict[str, float] = {}
        #: phrase-initial incisor->tip arc length per chain ('_lip')
        self._lip_len0: Dict[str, float] = {}
        #: per-coil vertical offset to the incisor corner ('incisor')
        self._jaw_dy: Dict[str, float] = {}
        #: per-chain count of references rejected by the SV gate
        self.sv_gated: Dict[str, int] = {}
        #: frames where the '_lip' memory fell back to the tip anchor
        self.lip_fallback: int = 0

    # -- lifecycle -------------------------------------------------------- #

    @property
    def initialized(self) -> bool:
        return bool(self.anchors)

    def _chain_refs(self, chains: Dict[str, _Chain]) -> None:
        """Recompute the incisor-corner / lip-tip references of
        anatomically anchored coils ('incisor', 'lip').

        The incisor reference comes from the (tallness-filtered)
        structural detector — min-y wall bottom on the lower outline,
        max-y tip on the upper outline — refined to sub-vertex
        precision, and passes through the SV_GATE_CM temporal gate (a
        detector flip is held off; a true incisor corner never
        teleports). The lip-tip reference is the chain's max-x vertex.
        Chains whose references are missing keep their last known
        values (the memory falls back to the raw arc only when no
        reference has ever been found).
        """
        need = {o for o in ('incisor', 'lip')
                if any(self._COIL_ORIGIN.get(c, 'root') == o
                       for c in self.coils)}
        if not need:
            return
        for key in {a.chain for a in self.anchors.values()
                    if self._COIL_ORIGIN.get(a.coil, 'root') in need} \
                | {_COIL_CHAIN[c] for c in self.coils
                   if self._COIL_ORIGIN.get(c, 'root') in need}:
            chain = chains.get(key)
            if chain is None or len(chain.pts) < 3:
                continue
            pts = chain.pts
            i_tip = int(np.argmax(pts[:, 0]))
            mode = 'max_y' if key.startswith('upper') else 'min_y'
            i_v = _incisor_extremum(pts, i_tip, mode=mode)
            if i_v is not None and mode == 'max_y':
                # tooth guard: the upper-incisor tip DOMINATES the lip
                # tip vertically. When lip protrusion/closure detaches
                # the teeth from the anterior chain, the max-y extremum
                # degenerates to a lip vertex — reject that detection
                # (the setpoint must not be re-referenced to lip
                # tissue). A genuine tooth detection UPDATES the
                # reference WITHOUT the temporal gate: the teeth are
                # rigid bone, the outline's arc coordinates are not —
                # gating on s froze a stale reference on bonjour_m01
                # and the fraction mapping silently re-targeted the
                # coil onto the tooth corner.
                if float(pts[i_v, 1]) < float(pts[i_tip, 1]) + 0.25:
                    i_v = None
            self._corner_ok[key] = i_v is not None
            if i_v is not None:
                sv_new = float(chain.s[i_v])
                sv_old = self._incisor_s.get(key)
                if (sv_old is None or mode == 'max_y'
                        or abs(sv_new - sv_old) <= self.SV_GATE_CM):
                    self._incisor_s[key] = sv_new
                    self._corner_pos[key] = _refine_extremum_subvertex(
                        pts, i_v, mode=mode)
                else:
                    self.sv_gated[key] = self.sv_gated.get(key, 0) + 1
            self._lip_tip_s[key] = float(chain.s[i_tip])

    def _memory_coord(self, coil: str, chain: _Chain, s: float) -> float:
        """Anchor memory coordinate for an outline-origin arc value."""
        origin = self._COIL_ORIGIN.get(coil, 'root')
        if origin == 'extremum':
            ext = self._ext_origin_s.get(chain.key)
            if ext is not None:
                return abs(s - ext)
        elif origin == 'tip':
            return float(chain.s[-1]) - s
        elif origin == 'incisor':
            sv = self._incisor_s.get(chain.key)
            if sv is not None:
                return abs(s - sv)
        elif origin == 'lip':
            sv = self._incisor_s.get(chain.key)
            st = self._lip_tip_s.get(chain.key)
            L0 = self._lip_len0.get(chain.key)
            if (sv is not None and st is not None and L0 is not None
                    and self._corner_ok.get(chain.key, False)
                    and st - sv >= self.LIP_ARC_MIN_CM):
                return (st - s) / (st - sv) * L0
            if st is not None:
                # corner not detected in the CURRENT chain (protrusion
                # sheds the teeth): fall back to the tip-absolute arc
                # so the coil stays with the lip instead of being
                # re-targeted by a stale-fraction mapping
                self.lip_fallback += 1
                return st - s
        return s

    def initialize(self, outlines: Dict[str, np.ndarray]
                   ) -> Dict[str, Tuple[float, float]]:
        """Frame-0 (or recovery) anatomical placement of every coil."""
        chains = _segment_outlines(outlines)
        lm = _landmarks_from_chains(chains)
        # extremum-origin references (per coil with origin='extremum')
        for coil in self.coils:
            if self._COIL_ORIGIN.get(coil) != 'extremum':
                continue
            chain = chains.get(_COIL_CHAIN[coil])
            if chain is None or len(chain.pts) < 3:
                continue
            self._ext_origin_s[chain.key] = float(
                chain.s[int(np.argmax(chain.pts[:, 0]))])
        # incisor/lip references MUST be computed before the anchors
        # below (the '_lip' memory needs the initial arc length L0,
        # the JAW pin needs the initial corner position)
        self._chain_refs(chains)
        for key, sv in self._incisor_s.items():
            st = self._lip_tip_s.get(key)
            if st is not None and st - sv >= self.LIP_ARC_MIN_CM:
                self._lip_len0[key] = st - sv
        for coil in self.coils:
            key = _COIL_CHAIN[coil]
            chain = chains.get(key)
            if coil not in lm or chain is None or len(chain.pts) < 1:
                continue
            s, pos = _project_onto_chain(chain, lm[coil],
                                         ds=self.RESAMPLE_DS)
            m = self._memory_coord(coil, chain, s)
            a = _CoilAnchor(coil=coil, chain=key, s=m, pos=pos, s_start=m)
            self.anchors[coil] = a
            self._s_t[coil] = [m]
            if self._COIL_ORIGIN.get(coil) == 'incisor':
                corner = self._corner_pos.get(key)
                if corner is not None:
                    self._jaw_dy[coil] = pos[1] - corner[1]
        missing = [c for c in self.coils if c not in self.anchors]
        if missing:
            logger.warning(
                'EMA tracker: no contour chain for coil(s) %s at '
                'initialisation — they fall back to the affine mapping',
                missing)
        return {c: a.pos for c, a in self.anchors.items()}

    # -- per-frame update -------------------------------------------------- #

    def update(self, outlines: Dict[str, np.ndarray]
               ) -> Dict[str, Tuple[float, float]]:
        """Track every anchored coil one frame further."""
        chains = _segment_outlines(outlines)
        out: Dict[str, Tuple[float, float]] = {}

        # Extremum-origin references (per coil with origin='extremum'):
        # recomputed each frame, no re-basing (the extremum hops only
        # between adjacent vertices — the positional term absorbs it).
        for coil, a in self.anchors.items():
            if self._COIL_ORIGIN.get(coil) != 'extremum':
                continue
            chain = chains.get(a.chain)
            if chain is None or len(chain.pts) < 3:
                continue
            self._ext_origin_s[a.chain] = float(
                chain.s[int(np.argmax(chain.pts[:, 0]))])
        # Incisor/lip references (origins 'incisor'/'lip'), SV-gated.
        self._chain_refs(chains)

        # Re-initialise coils lost for too long (anatomical heuristic
        # on the CURRENT frame, then resume tracking).
        lm_lazy: Optional[Dict[str, Tuple[float, float]]] = None
        for coil, a in list(self.anchors.items()):
            if a.lost >= self.REINIT_AFTER:
                chain = chains.get(a.chain)
                if chain is not None and len(chain.pts) >= 1:
                    if lm_lazy is None:
                        lm_lazy = _landmarks_from_chains(chains)
                    if coil in lm_lazy:
                        s, pos = _project_onto_chain(
                            chain, lm_lazy[coil], ds=self.RESAMPLE_DS)
                        m = self._memory_coord(coil, chain, s)
                        a.s, a.pos, a.s_start = m, pos, m
                        a.lost = 0
                        a.vx = a.vy = 0.0
                        if self._COIL_ORIGIN.get(coil) == 'incisor':
                            corner = self._corner_pos.get(a.chain)
                            if corner is not None:
                                self._jaw_dy[coil] = pos[1] - corner[1]
                        self.reinits[coil] += 1
                        logger.info(
                            'EMA tracker: coil %s re-initialised at '
                            '(%.2f, %.2f)', coil, pos[0], pos[1])

        for coil, a in self.anchors.items():
            chain = chains.get(a.chain)
            if chain is None or len(chain.pts) < 1:
                # Chain vanished (degenerate contour): hold position.
                a.lost += 1
                self.holds[coil] += 1
                a.vx *= 0.5
                a.vy *= 0.5
                out[coil] = a.pos
                self._s_t[coil].append(a.s)
                continue

            P, S = _chain_candidates(chain, ds=self.RESAMPLE_DS)
            # Memory coordinate of the candidates — per-coil origin
            # class (see _COIL_ORIGIN). 'lip' coils keep a FIXED
            # setpoint (a.s is never moved by the update below): the
            # spring targets the geometric lip point, which is what
            # makes the coil follow the lip's quasi-uniform stretch.
            origin = self._COIL_ORIGIN.get(coil, 'root')
            fixed_setpoint = (origin == 'lip')
            if origin == 'extremum':
                s_ext = self._ext_origin_s.get(a.chain)
                M = S if s_ext is None else np.abs(S - s_ext)
            elif origin == 'tip':
                M = float(S[-1]) - S
            elif origin == 'incisor':
                sv = self._incisor_s.get(a.chain)
                M = S if sv is None else np.abs(S - sv)
            elif origin == 'lip':
                sv = self._incisor_s.get(a.chain)
                st = self._lip_tip_s.get(a.chain)
                L0 = self._lip_len0.get(a.chain)
                if (sv is not None and st is not None and L0 is not None
                        and self._corner_ok.get(a.chain, False)
                        and st - sv >= self.LIP_ARC_MIN_CM):
                    M = (st - S) / (st - sv) * L0
                elif st is not None:
                    # corner absent from the current chain: anchor to
                    # the lip tip (raw arc) — keeps the coil on the
                    # protruded lip instead of a stale-fraction yank
                    M = st - S
                    self.lip_fallback += 1
                else:
                    M = S
            else:
                M = S
            in_win = np.abs(M - a.s) <= self.ARC_WINDOW_CM
            if not in_win.any():
                # No candidate in the arc window (chain boundaries
                # moved more than the window): search the whole chain,
                # still layer-safe.
                in_win = np.ones(len(S), dtype=bool)
            pred = (a.pos if self.VEL_ALPHA <= 0.0
                    else (a.pos[0] + a.vx, a.pos[1] + a.vy))
            if origin == 'incisor':
                # vertical pin to the incisor CORNER (fixed dy0): the
                # positional cost targets the point of the chain at
                # the corner's height — the coil can no longer slide
                # along the (vertical) incisor line when the arc
                # reference drifts; x is left to the arc term.
                corner = self._corner_pos.get(a.chain)
                if corner is not None:
                    pred = (pred[0],
                            corner[1] + self._jaw_dy.get(coil, 0.0))
            d2 = ((P[in_win, 0] - pred[0]) ** 2 +
                  (P[in_win, 1] - pred[1]) ** 2)
            slide2 = self.LAMBDA_SLIDE * (M[in_win] - a.s) ** 2
            j = int(np.argmin(d2 + slide2))
            cand = P[in_win][j]
            m_new = float(M[in_win][j])
            step = float(np.hypot(cand[0] - a.pos[0], cand[1] - a.pos[1]))
            prev_pos = a.pos
            if step > self.MAX_STEP_CM:
                # Physically impossible step: reject, hold the previous
                # position, count the event.
                a.lost += 1
                self.rejects[coil] += 1
                a.vx *= 0.5
                a.vy *= 0.5
                out[coil] = a.pos
                self._s_t[coil].append(a.s)
                continue
            if step > self.OUTPUT_SPEED_CAP_CM:
                # Discrete contour reshaping (shape-parameter steps of
                # the engine rebuild the surface instantaneously): the
                # material point itself cannot teleport, so cap the
                # output speed and let the coil catch up over the next
                # frames. The capped position is re-projected LOCALLY
                # onto the chain (within ±0.4 cm of arc of the true
                # candidate — unambiguous even on folded chains), so
                # the coil stays ON the tissue while catching up; the
                # projection is discarded when it would exceed the
                # speed cap itself.
                w = self.OUTPUT_SPEED_CAP_CM / step
                target = (a.pos[0] + w * (cand[0] - a.pos[0]),
                          a.pos[1] + w * (cand[1] - a.pos[1]))
                local = np.abs(M - m_new) <= 0.4
                projected = False
                if local.any():
                    jj = int(np.argmin(
                        (P[local, 0] - target[0]) ** 2 +
                        (P[local, 1] - target[1]) ** 2))
                    proj = (float(P[local][jj, 0]),
                            float(P[local][jj, 1]))
                    if float(np.hypot(proj[0] - a.pos[0],
                                      proj[1] - a.pos[1])) \
                            <= self.OUTPUT_SPEED_CAP_CM:
                        a.pos = proj
                        if not fixed_setpoint:
                            a.s = float(M[local][jj])
                        projected = True
                if not projected:
                    a.pos = target
                    if not fixed_setpoint:
                        a.s = m_new
                self.speed_caps[coil] += 1
            else:
                a.pos = (float(cand[0]), float(cand[1]))
                if not fixed_setpoint:
                    a.s = m_new
            if self.VEL_ALPHA > 0.0:
                a.vx = (self.VEL_ALPHA * (a.pos[0] - prev_pos[0])
                        + (1.0 - self.VEL_ALPHA) * a.vx)
                a.vy = (self.VEL_ALPHA * (a.pos[1] - prev_pos[1])
                        + (1.0 - self.VEL_ALPHA) * a.vy)
            a.lost = 0
            self.max_step[coil] = max(
                self.max_step[coil],
                float(np.hypot(a.pos[0] - prev_pos[0],
                               a.pos[1] - prev_pos[1])))
            out[coil] = a.pos
            self._s_t[coil].append(a.s)
        return out

    def hold_all(self) -> Dict[str, Tuple[float, float]]:
        """Outlines unavailable this frame: hold every anchored coil."""
        for coil, a in self.anchors.items():
            a.lost += 1
            self.holds[coil] += 1
            self._s_t[coil].append(a.s)
        return {c: a.pos for c, a in self.anchors.items()}

    # -- reporting ---------------------------------------------------------- #

    def stats(self) -> Dict:
        """Per-coil tracking statistics (guardrail events, drift)."""
        coils: Dict[str, Dict] = {}
        for coil, a in self.anchors.items():
            s_hist = self._s_t.get(coil, [])
            coils[coil] = {
                'chain': a.chain,
                'origin': self._COIL_ORIGIN.get(coil, 'root'),
                'rejected_steps': self.rejects[coil],
                'held_frames': self.holds[coil],
                'reinitialisations': self.reinits[coil],
                'speed_capped_frames': self.speed_caps[coil],
                'max_step_cm': round(self.max_step[coil], 4),
                's_start_cm': round(a.s_start, 3),
                's_end_cm': round(a.s, 3),
                'net_drift_cm': round(abs(a.s - a.s_start), 3),
            }
            if len(s_hist) > 1:
                ds = np.abs(np.diff(s_hist))
                coils[coil]['max_arc_step_cm'] = round(float(ds.max()), 4)
        return {
            'lambda_slide': self.LAMBDA_SLIDE,
            'arc_window_cm': self.ARC_WINDOW_CM,
            'max_step_cm': self.MAX_STEP_CM,
            'reinit_after_frames': self.REINIT_AFTER,
            'sv_gated_refs': dict(self.sv_gated),
            'lip_fallback_frames': self.lip_fallback,
            'coils': coils,
        }


# ========================================================================== #
# Approximate (no-VTL) coil mapping                                          #
# ========================================================================== #

# Resting (neutral) coil positions in the VTL sagittal plane (cm, origin
# at the glottis, +x anterior, +y superior). These numbers are coarse
# anatomical references, not a calibrated speaker model — the accurate
# path always uses mode='vtl' with the .speaker file.
_REST_POS: Dict[str, Tuple[float, float]] = {
    'T1':  (5.20, -0.50),
    'T2':  (4.40,  0.80),
    'T3':  (3.40,  1.60),
    'UL':  (6.80,  0.60),
    'LL':  (6.80, -0.60),
    'JAW': (5.60, -2.80),
    'VEL': (3.80,  1.90),
    'TR':  (2.20, -0.40),
    'HX':  (1.00, -1.60),
}

# Per-coil affine sensitivity to the relevant VTL parameters. Each entry
# is (param_name, weight_x, weight_y). The total coil position is
#   pos = rest_pos + sum_k weight * (param[k] - param_rest[k])
# The rest values of the VTL parameters are not stored in the catalogue
# (they are speaker-specific); we use the VTL neutral defaults from the
# ``_NEUTRAL_VTL`` dict below as a reference offset.
_COIL_SENSITIVITY: Dict[str, List[Tuple[str, float, float]]] = {
    'T1':  [('TTX', 1.0, 0.0), ('TTY', 0.0, 1.0), ('JX', 0.4, 0.0),
            ('JA',  0.0, -0.3)],
    'T2':  [('TBX', 1.0, 0.0), ('TBY', 0.0, 1.0), ('JX', 0.4, 0.0),
            ('JA',  0.0, -0.3)],
    'T3':  [('TCX', 1.0, 0.0), ('TCY', 0.0, 1.0), ('JX', 0.3, 0.0)],
    'UL':  [('LP',  1.0, 0.0), ('LD',  0.0, 0.5), ('JX', 0.3, 0.0),
            ('JA',  0.0, -0.4)],
    'LL':  [('LP',  1.0, 0.0), ('LD',  0.0, -0.5), ('JX', 0.3, 0.0),
            ('JA',  0.0, -0.6)],
    'JAW': [('JX',  0.6, 0.0), ('JA',  0.0, -0.8)],
    'VEL': [('VO',  0.0, -1.0), ('VS', 0.0, 0.3)],
    'TR':  [('TRX', 1.0, 0.0), ('TRY', 0.0, 1.0)],
    'HX':  [('HX',  1.0, 0.0), ('HY',  0.0, 1.0)],
}

# Neutral VTL parameter values used as the offset reference for the
# affine approximation. These match the rest values listed in
# VocalTractLab's documentation (Birkholz 2010+, speaker JD3).
_NEUTRAL_VTL: Dict[str, float] = {
    'HX': 0.30, 'HY': -3.50, 'JX': 0.00, 'JA': 0.00,
    'LP': 0.00, 'LD': 0.30, 'VS': 0.00, 'VO': 0.00,
    'TCX': 2.00, 'TCY': 2.00, 'TTX': 2.50, 'TTY': 1.50,
    'TBX': 2.50, 'TBY': 1.50, 'TRX': 2.20, 'TRY': 0.00,
}


def _approx_coil_pos(
    coil: str,
    tract_state: np.ndarray,
) -> Tuple[float, float]:
    """Approximate (x, y) of a single coil from the VTL params.

    Affine model: ``pos = rest + sum_k w * (param - neutral)``.
    """
    rx0, ry0 = _REST_POS[coil]
    x, y = rx0, ry0
    for pname, wx, wy in _COIL_SENSITIVITY.get(coil, []):
        idx = _PARAM_INDEX.get(pname)
        if idx is None or idx >= len(tract_state):
            continue
        delta = float(tract_state[idx]) - _NEUTRAL_VTL.get(pname, 0.0)
        x += wx * delta
        y += wy * delta
    return x, y


# ========================================================================== #
# Data structures                                                            #
# ========================================================================== #

@dataclass
class EmaResult:
    """Container for an EMA extraction result.

    Attributes
    ----------
    data : ndarray, shape (n_frames, n_coils, 2)
        (x, y) coordinates of each coil at each frame, in cm in the
        VTL sagittal plane (origin at the glottis, +x anterior,
        +y superior).
    sample_rate : float
        Sampling rate of the EMA frames (Hz). Equals the .tract
        sample rate (default 400 Hz) unless explicit decimation was
        requested.
    coils : list of str
        Coil names in the same order as ``data[:, k, :]``.
    mode : str
        Extraction mode actually used ('vtl' or 'approx').
    tract_path : str or None
        Source .tract file path, when applicable.
    duration_s : float
        Total duration in seconds (``n_frames / sample_rate``).
    anchor_stats : dict or None
        Material-point tracking statistics (mode='vtl' only): per
        coil the guardrail events (rejected steps, held frames,
        re-initialisations), the maximum per-frame step and the net
        arc-length drift. Informational — the writers ignore it.
    """
    data: np.ndarray
    sample_rate: float
    coils: List[str]
    mode: str
    tract_path: Optional[str] = None
    anchor_stats: Optional[Dict] = None

    @property
    def n_frames(self) -> int:
        return int(self.data.shape[0])

    @property
    def n_coils(self) -> int:
        return len(self.coils)

    @property
    def duration_s(self) -> float:
        return float(self.n_frames / self.sample_rate)

    def to_dict(self) -> Dict:
        return {
            'n_frames': self.n_frames,
            'n_coils': self.n_coils,
            'sample_rate': float(self.sample_rate),
            'duration_s': float(self.duration_s),
            'coils': list(self.coils),
            'mode': self.mode,
            'tract_path': self.tract_path,
        }


# ========================================================================== #
# Extractor                                                                   #
# ========================================================================== #

class EmaExtractor:
    """EMA coil-trajectory extractor from VTL .tract files or arrays.

    Parameters
    ----------
    coils : sequence of str, optional
        Coil names to extract. Defaults to
        :data:`EMA_COILS_DEFAULT` (T1, T2, T3, UL, LL, JAW).
        Unknown coils raise ``ValueError`` at construction time.
    mode : {'vtl', 'approx'}
        - ``'vtl'``: use ``vocaltractlab_cython.get_outlines`` for an
          anatomically accurate extraction (material-point tracking,
          see module docstring). Falls back to ``'approx'``
          automatically when the VTL wheel is not available.
        - ``'approx'``: use the affine parameter-only mapping (no VTL
          wheel required, less accurate).
    sample_rate : float, optional
        Output sample rate in Hz. Defaults to ``TRACT_SR`` (400 Hz).
        Pass a lower value (e.g. 100 or 200) to decimate — typical EMA
        hardware samples at 100-500 Hz.
    """

    def __init__(
        self,
        coils: Optional[Sequence[str]] = None,
        mode: str = 'vtl',
        sample_rate: Optional[float] = None,
    ) -> None:
        if mode not in ('vtl', 'approx'):
            raise ValueError(
                f"mode must be 'vtl' or 'approx', got {mode!r}")
        coils = list(coils) if coils is not None else list(EMA_COILS_DEFAULT)
        bad = [c for c in coils if c not in EMA_COIL_CATALOG]
        if bad:
            raise ValueError(
                f'unknown coil name(s): {bad}. '
                f'supported: {sorted(EMA_COIL_CATALOG)}')
        if not coils:
            raise ValueError(
                'coils must contain at least one name from '
                f'{sorted(EMA_COIL_CATALOG)}')
        self.coils: List[str] = coils
        self.mode: str = mode
        self.sample_rate: float = (float(sample_rate) if sample_rate
                                    else float(TRACT_SR))
        self._vtl_available = self._check_vtl()
        #: Tracking statistics of the last ``mode='vtl'`` extraction
        #: (mirror of :attr:`EmaResult.anchor_stats`).
        self.last_anchor_stats: Optional[Dict] = None

    # -- public API ------------------------------------------------------- #

    def extract_from_tract(self, tract_path: Union[str, Path]) -> EmaResult:
        """Extract EMA trajectories from a ``.tract`` file."""
        from vtl_patch_ema.tract_io import read_tract
        data, sr = read_tract(Path(tract_path))
        return self.extract_from_array(data[:, :N_TRACT_PARAMS], sr=sr,
                                       tract_path=str(tract_path))

    def extract_from_array(
        self,
        tract_states: np.ndarray,
        sr: float = float(TRACT_SR),
        tract_path: Optional[str] = None,
    ) -> EmaResult:
        """Extract EMA trajectories from a tract-state array.

        Parameters
        ----------
        tract_states : ndarray, shape (n_frames, 19)
            VTL tract parameters at 400 Hz (or any rate given by ``sr``).
        sr : float
            Sample rate of the input tract states (Hz).
        tract_path : str, optional
            Source .tract path, stored in the result for traceability.
        """
        tract_states = np.asarray(tract_states, dtype=np.float64)
        if tract_states.ndim != 2 or tract_states.shape[1] < N_TRACT_PARAMS:
            raise ValueError(
                f'expected (n, {N_TRACT_PARAMS}) tract states, got '
                f'{tract_states.shape}')
        tract = tract_states[:, :N_TRACT_PARAMS]
        n = tract.shape[0]
        if n == 0:
            return EmaResult(data=np.zeros((0, len(self.coils), 2)),
                             sample_rate=self.sample_rate,
                             coils=list(self.coils),
                             mode=self.mode, tract_path=tract_path)

        out = np.zeros((n, len(self.coils), 2), dtype=np.float64)
        active_mode = self.mode
        if self.mode == 'vtl' and not self._vtl_available:
            logger.warning(
                'vocaltractlab-cython not available — falling back to '
                "the affine approximation (mode='approx'). Install the "
                'wheel for anatomically accurate EMA extraction.')
            active_mode = 'approx'

        anchor_stats: Optional[Dict] = None
        if active_mode == 'vtl':
            anchor_stats = self._extract_tracked(tract, out)
        else:
            for i in range(n):
                for k, name in enumerate(self.coils):
                    out[i, k, :] = _approx_coil_pos(name, tract[i])
        self.last_anchor_stats = anchor_stats

        # Decimation if a non-default output rate was requested
        if self.sample_rate != sr and sr > 0:
            step = max(1, int(round(sr / self.sample_rate)))
            out = out[::step]
            final_sr = sr / step
        else:
            final_sr = sr

        return EmaResult(data=out,
                         sample_rate=float(final_sr),
                         coils=list(self.coils),
                         mode=active_mode,
                         tract_path=tract_path,
                         anchor_stats=anchor_stats)

    # -- internals -------------------------------------------------------- #

    def _extract_tracked(self, tract: np.ndarray,
                         out: np.ndarray) -> Optional[Dict]:
        """mode='vtl' main loop: outline segmentation + coil tracking.

        ``get_outlines`` is called once per frame; the tracker carries
        the material-point state across frames. Coils without a
        contour chain (e.g. VEL, or chains missing at frame 0) use the
        affine mapping for those frames.
        """
        get_outlines = None
        if self._vtl_available:
            try:
                from vtl_patch_ema.wheel import get_outlines
            except Exception as e:
                logger.warning('get_outlines import failed: %s', e)

        tracker = _CoilTracker(self.coils)
        failed_frames = 0
        first_failure: Optional[int] = None
        for i in range(tract.shape[0]):
            outlines = None
            if get_outlines is not None:
                try:
                    outlines = get_outlines(tract[i])
                except Exception as e:
                    if first_failure is None:
                        first_failure = i
                        logger.warning(
                            'get_outlines() failed at frame %d (%s); '
                            'holding coil positions', i, e)
                    failed_frames += 1
                    outlines = None
            if outlines is None:
                frame_pos = tracker.hold_all()
            elif not tracker.initialized:
                frame_pos = tracker.initialize(outlines)
            else:
                frame_pos = tracker.update(outlines)
            for k, name in enumerate(self.coils):
                pos = frame_pos.get(name)
                if pos is None:
                    out[i, k, :] = _approx_coil_pos(name, tract[i])
                else:
                    out[i, k, :] = pos

        if failed_frames:
            logger.warning(
                'get_outlines() failed on %d frame(s) (first at frame '
                '%s) — coils held on those frames',
                failed_frames, first_failure)
        if not tracker.initialized:
            return None
        stats = tracker.stats()
        logger.info('EMA material-point tracking stats: %s', stats)
        return stats

    def _check_vtl(self) -> bool:
        try:
            from vtl_patch_ema.wheel import is_vtl_available
            return bool(is_vtl_available())
        except Exception:
            return False

    def _one_frame_one_coil(
        self,
        coil: str,
        tract_state: np.ndarray,
        active_mode: str,
        outlines: Optional[Dict[str, np.ndarray]] = None,
        prev: Optional[Dict[str, int]] = None,
    ) -> Tuple[float, float]:
        """Single-frame coil position (legacy per-frame interface).

        Kept for backward compatibility with external callers. The
        main extraction path (:meth:`_extract_tracked`) uses the
        material-point tracker instead; this per-frame heuristic path
        remains the anatomical initialiser.
        """
        if active_mode == 'vtl':
            try:
                if outlines is None:
                    from vtl_patch_ema.wheel import get_outlines
                    outlines = get_outlines(tract_state)
                landmarks = _identify_landmarks_from_outlines(
                    outlines, prev=prev)
                if coil in landmarks:
                    return landmarks[coil]
                # VEL is not in get_outlines; fall back to the affine
                # mapping for that specific coil.
                if coil == 'VEL':
                    return _approx_coil_pos(coil, tract_state)
                logger.warning(
                    f'coil {coil!r} not found in get_outlines() — '
                    'using the affine approximation for this coil')
                return _approx_coil_pos(coil, tract_state)
            except Exception as e:
                logger.warning(
                    f'get_outlines() failed for one frame ({e}); '
                    'using the affine approximation for this coil')
                return _approx_coil_pos(coil, tract_state)
        return _approx_coil_pos(coil, tract_state)


# ========================================================================== #
# Convenience functions                                                       #
# ========================================================================== #

def extract_ema_from_tract(
    tract_path: Union[str, Path],
    coils: Optional[Sequence[str]] = None,
    mode: str = 'vtl',
    sample_rate: Optional[float] = None,
) -> EmaResult:
    """One-shot extraction of EMA trajectories from a ``.tract`` file.

    Parameters
    ----------
    tract_path : path
        Input ``.tract`` file (400 Hz, 19 tract + 11 glottis columns).
    coils : sequence of str, optional
        Coil names to extract (default: 6-coil set
        :data:`EMA_COILS_DEFAULT`).
    mode : {'vtl', 'approx'}
        See :class:`EmaExtractor`.
    sample_rate : float, optional
        Output sample rate in Hz (default: same as the .tract = 400 Hz).

    Returns
    -------
    EmaResult
    """
    ext = EmaExtractor(coils=coils, mode=mode, sample_rate=sample_rate)
    return ext.extract_from_tract(tract_path)


def extract_ema_from_array(
    tract_states: np.ndarray,
    sr: float = float(TRACT_SR),
    coils: Optional[Sequence[str]] = None,
    mode: str = 'vtl',
    sample_rate: Optional[float] = None,
) -> EmaResult:
    """One-shot extraction of EMA trajectories from a tract-state array."""
    ext = EmaExtractor(coils=coils, mode=mode, sample_rate=sample_rate)
    return ext.extract_from_array(tract_states, sr=sr)


__all__ = [
    'EmaExtractor',
    'EmaResult',
    'extract_ema_from_tract',
    'extract_ema_from_array',
    'EMA_COIL_CATALOG',
    'EMA_COILS_DEFAULT',
]
