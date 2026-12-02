# SPDX-FileCopyrightText: 2026 Frédéric Berthommier
# SPDX-License-Identifier: GPL-3.0-or-later
# -*- coding: utf-8 -*-
"""
ema_overlay.py
==============
Sagittal video with EMA coil overlays.

Given a ``.tract`` file (400 Hz, 19 tract + 11 glottis parameters per
frame), render the sagittal cross-section of the vocal tract at video
frame rate (default 100 fps) and overlay the EMA coil positions as
colored dots with labels.

Single source of truth (v2): the drawn coil positions are **exactly**
the trajectories computed by :class:`~vtl_synth.core.ema.EmaExtractor`
(material-point tracking — segmentation into anatomical chains,
glued-coil tracking, speed cap). The CSV/JSON output and the video
thus show the same coil positions by construction; the renderer adds
no per-frame landmark selection, no snap-to-polyline and no rate
limiting of its own (those legacy stages produced one-frame spikes
and quantised "coil follows the polyline vertex" artefacts — removed
in v2.1).

Coordinate transform
--------------------
The VTL outlines are in **cm** in the mid-sagittal plane (origin at
the glottis, +x anterior, +y superior). The VTL SVG uses an arbitrary
viewBox coordinate system; the affine cm -> SVG transform is constant
across frames for a given speaker/build and is calibrated ONCE (on
the first rendered frame) by least-squares matching of the three
tongue coils to the 37-point tongue polyline of the SVG, falling back
to the ``EMA_OVERLAY_TRANSFORM`` constants.

    SVG_x = SCALE_X * VTL_x + OFFSET_X
    SVG_y = -SCALE_Y * VTL_y + OFFSET_Y   (y mirrored: SVG y-down)

References
----------
- Birkholz, P. (2010+). VocalTractLab 2.4. https://www.vocaltractlab.de/
- Berthommier, F. (2021). arXiv:2111.00868.
- Berthommier, F. (2023). arXiv:2307.02299.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vtl_patch_ema.constants import TRACT_SR, N_TRACT_PARAMS
from vtl_patch_ema.ema import (
    EmaExtractor, EMA_COILS_DEFAULT,
)
from vtl_patch_ema.tract_io import read_tract
from vtl_patch_ema.svgrender import render_svg_png

logger = logging.getLogger(__name__)


# ========================================================================== #
# Calibrated cm -> SVG transform (derived from the tongue 37-pt match)        #
# ========================================================================== #

@dataclass
class EmaOverlayTransform:
    """Affine cm-to-SVG coordinate transform.

    The transform is: SVG = (scale_x * VTL_x + offset_x,
                              -scale_y * VTL_y + offset_y). The y-axis is
    mirrored because SVG y increases downward while VTL y increases
    superiorly.
    """
    scale_x: float = 34.166
    scale_y: float = 37.068
    offset_x: float = 12.017
    offset_y: float = 3.277

    def cm_to_svg(self, x: float, y: float) -> Tuple[float, float]:
        return (self.scale_x * x + self.offset_x,
                -self.scale_y * y + self.offset_y)


#: Default transform calibrated against JD3.speaker / VTL 2.4.
EMA_OVERLAY_TRANSFORM = EmaOverlayTransform()


# ========================================================================== #
# Coil colors                                                                #
# ========================================================================== #

#: Distinct colors for the coil set. UL/LL share a hue (lips) with
#: different brightness; T1/T2/T3 form a tongue gradient.
EMA_COIL_COLORS: Dict[str, Tuple[int, int, int]] = {
    'T1':  (255,  60,  60),    # red — tongue tip
    'T2':  (255, 140,  60),    # orange — tongue blade
    'T3':  (255, 210,  60),    # yellow — tongue dorsum
    'UL':  ( 60, 200, 255),    # cyan — upper lip
    'LL':  ( 60, 130, 255),    # blue — lower lip
    'JAW': (180,  60, 255),    # purple — jaw (incisor bottom)
    'VEL': ( 60, 255, 120),    # green — velum
    'TR':  (200, 200, 200),    # gray — tongue root (optional)
    'HX':  (160, 160,  80),    # olive — hyoid (optional)
}


# ========================================================================== #
# Tracked coil positions (single source of truth: the v2 extractor)          #
# ========================================================================== #

def tracked_coil_positions(
    data: np.ndarray,
    sr: float,
    coils: Sequence[str],
    frame_indices: Sequence[int],
) -> List[Dict[str, Tuple[float, float]]]:
    """Material-point tracking over the tract, sampled at video frames.

    Runs the v2 :class:`EmaExtractor` ONCE over the whole tract (the
    tracker carries the glued-coil state across frames) and returns the
    coil (x, y) positions in cm for each requested tract frame. These
    are exactly the positions the CSV/JSON writers emit — the video
    cannot disagree with the data files.
    """
    ext = EmaExtractor(coils=list(coils), mode='vtl')
    res = ext.extract_from_array(np.asarray(data)[:, :N_TRACT_PARAMS],
                                 sr=float(sr))
    if res.mode != 'vtl':
        raise RuntimeError(
            'EMA overlay needs the VTL wheel (mode=vtl); the extraction '
            'fell back to the affine approximation')
    traj = res.data
    idx = {c: res.coils.index(c) for c in coils if c in res.coils}
    out: List[Dict[str, Tuple[float, float]]] = []
    for f in frame_indices:
        if f >= traj.shape[0]:      # decimated output guard
            f = traj.shape[0] - 1
        out.append({c: (float(traj[f, k, 0]), float(traj[f, k, 1]))
                    for c, k in idx.items()})
    return out


# ========================================================================== #
# cm -> SVG calibration (fit ONCE on the first frame)                         #
# ========================================================================== #

def _svg_polylines(svg_path: Path) -> List[np.ndarray]:
    """All <polyline> point arrays of an SVG (rasterisation input)."""
    root = ET.parse(svg_path).getroot()
    ns = '{http://www.w3.org/2000/svg}'
    polys: List[np.ndarray] = []
    for el in root.iter():
        if el.tag.replace(ns, '') != 'polyline':
            continue
        nums = el.get('points', '').split()
        if len(nums) < 4:
            continue
        polys.append(np.array([(float(nums[i]), float(nums[i + 1]))
                               for i in range(0, len(nums) - 1, 2)]))
    return polys


def fit_tongue_transform(
    svg_path: Path,
    outlines_cm: Sequence[np.ndarray],
    base: EmaOverlayTransform,
) -> EmaOverlayTransform:
    """Calibrate the cm -> SVG affine on ONE frame (outline match).

    ``outlines_cm`` is a list of (n, 2) contour arrays in cm (tongue,
    upper, lower — from ``get_outlines``). Every contour vertex is
    matched to its nearest vertex among ALL SVG polyline points
    (the polylines ARE the rasterised contours), then a global
    least-squares affine is solved, iterated 3 times for convergence.
    Using all three contours (~99 correspondences spread over the
    whole tract) removes the tongue-only extrapolation drift at the
    lips. Returns ``base`` when too few points match. Called once per
    video, never per frame (the per-frame recalibration of the legacy
    renderer was the source of one-frame spikes).
    """
    cm_pts = np.vstack([np.asarray(o, dtype=np.float64)
                        for o in outlines_cm if len(o)])
    all_poly = _svg_polylines(svg_path)
    if not all_poly or len(cm_pts) < 3:
        return base
    poly_pts = np.vstack(all_poly)

    def _match(pred):
        matches = np.zeros_like(pred)
        for i, p in enumerate(pred):
            dists = ((poly_pts[:, 0] - p[0]) ** 2 +
                     (poly_pts[:, 1] - p[1]) ** 2)
            matches[i] = poly_pts[int(np.argmin(dists))]
        return matches

    a, b = base.scale_x, base.offset_x
    c, d = -base.scale_y, base.offset_y
    ok = False
    for _ in range(3):
        pred = np.column_stack([a * cm_pts[:, 0] + b,
                                c * cm_pts[:, 1] + d])
        matches = _match(pred)
        A = np.column_stack([cm_pts[:, 0], np.ones(len(cm_pts))])
        B = np.column_stack([cm_pts[:, 1], np.ones(len(cm_pts))])
        try:
            sol_x, *_ = np.linalg.lstsq(A, matches[:, 0], rcond=None)
            sol_y, *_ = np.linalg.lstsq(B, matches[:, 1], rcond=None)
        except Exception:
            break
        a, b = float(sol_x[0]), float(sol_x[1])
        c, d = float(sol_y[0]), float(sol_y[1])
        ok = True
    if not ok:
        return base
    pred = np.column_stack([a * cm_pts[:, 0] + b,
                            c * cm_pts[:, 1] + d])
    resid = float(np.mean(np.linalg.norm(pred - _match(pred), axis=1)))
    if resid < 20:
        return EmaOverlayTransform(scale_x=a, scale_y=-c,
                                   offset_x=b, offset_y=d)
    return base


# ========================================================================== #
# PNG overlay (direct PIL drawing)                                            #
# ========================================================================== #

def _draw_ema_on_png(
    png_path: Path,
    coil_positions: Dict[str, Tuple[float, float]],
    transform: EmaOverlayTransform,
    scale: int = 2,
    radius_px: int = 8,
) -> None:
    """Draw EMA coil dots + labels directly on a PNG (PIL ImageDraw).

    The PNG is modified in place. Positions are the tracked cm values
    mapped through the (frame-invariant) calibrated transform — no
    snapping, no rate limiting: what is drawn IS the extracted
    trajectory.
    """
    # PNG origin: the SVG viewBox origin is constant across frames and
    # builds ("-160 -90 480 420"); the fitted transform maps cm to
    # viewBox units, so only this origin and the rasterisation scale
    # remain.
    vx, vy = -160.0, -90.0
    img = Image.open(png_path).convert('RGB')
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/'
                                  'DejaVuSans-Bold.ttf', 14)
    except Exception:
        font = ImageFont.load_default()

    # PNG origin: the SVG viewBox origin (constant across frames) is
    # baked into the fitted offsets, so only the rasterisation scale
    # applies. The viewBox min is (vx, vy); SVG -> px = (s - v) * scale.
    # fit_tongue_transform fits cm -> SVG units INCLUDING the viewBox
    # offset convention of the default constants, so subtract the
    # default viewBox min here.
    vx, vy = -160.0, -90.0
    for name, (cx, cy) in coil_positions.items():
        sx, sy = transform.cm_to_svg(cx, cy)
        px = int((sx - vx) * scale)
        py = int((sy - vy) * scale)
        color = EMA_COIL_COLORS.get(name, (200, 200, 200))
        # White ring (outline for contrast)
        draw.ellipse(
            [px - radius_px - 2, py - radius_px - 2,
             px + radius_px + 2, py + radius_px + 2],
            fill='white', outline='white')
        # Filled colored dot
        draw.ellipse(
            [px - radius_px, py - radius_px,
             px + radius_px, py + radius_px],
            fill=color, outline='black')
        # Label, upper-right of the dot
        label_x = px + radius_px + 3
        label_y = py - radius_px - 14
        draw.text((label_x, label_y), name, fill='black', font=font)

    img.save(png_path)


# ========================================================================== #
# Main overlay renderer                                                       #
# ========================================================================== #

def render_ema_overlay_video(
    tract_path: Union[str, Path],
    out_path: Union[str, Path],
    wav_path: Optional[Union[str, Path]] = None,
    coils: Optional[Sequence[str]] = None,
    fps: int = 100,
    scale: int = 2,
    work_dir: Optional[Union[str, Path]] = None,
    transform: Optional[EmaOverlayTransform] = None,
) -> Path:
    """Render an MP4 of the sagittal tract + EMA coil overlay.

    The coil positions are computed by the v2 material-point tracker
    (:func:`tracked_coil_positions`) — identical to the CSV/JSON
    trajectories — and drawn through a cm -> SVG transform calibrated
    once on the first frame.

    Parameters
    ----------
    tract_path : path
        Input ``.tract`` file (400 Hz, 19 tract + 11 glottis columns).
    out_path : path
        Output ``.mp4`` file.
    wav_path : path, optional
        Audio track to mux in. If None, the video is silent.
    coils : sequence of str, optional
        Coil names to overlay. Default: :data:`EMA_COILS_DEFAULT`
        (T1, T2, T3, UL, LL, JAW).
    fps : int
        Output video frame rate (default 100 — smooth coil motion;
        the tract is sampled at 400 Hz, so each video frame uses a
        distinct tract state up to 100 fps without interpolation).
    scale : int
        Pixels per SVG unit (default 2 → 960×840).
    work_dir : path, optional
        Working directory for intermediate SVG/PNG frames (purged and
        recreated; default ``./temp_ema_video``).
    transform : EmaOverlayTransform, optional
        Base cm-to-SVG coordinate transform. Defaults to
        :data:`EMA_OVERLAY_TRANSFORM`; refined by a one-time tongue
        fit on the first rendered frame.

    Returns
    -------
    Path
        Absolute path of the produced MP4.
    """
    try:
        from vocaltractlab_cython import tract_state_to_svg, get_outlines
    except ImportError as e:
        raise ImportError(
            'vocaltractlab-cython is required for EMA overlay rendering. '
            'Install with: pip install vocaltractlab-cython>=0.0.16'
        ) from e

    tract_path = Path(tract_path)
    out_path = Path(out_path)
    if transform is None:
        transform = EMA_OVERLAY_TRANSFORM
    if coils is None:
        coils = EMA_COILS_DEFAULT

    work = Path(work_dir) if work_dir is not None else \
        Path(out_path).parent / 'temp_ema_video'
    if work.exists():
        shutil.rmtree(work)
    svg_dir = work / 'svg'
    png_dir = work / 'png'
    svg_dir.mkdir(parents=True)
    png_dir.mkdir(parents=True)

    # Read the tract and run the v2 material-point tracker ONCE
    data, sr = read_tract(tract_path)
    step = max(1, round(sr / fps))
    frame_indices = list(range(0, data.shape[0], step))
    n_frames = len(frame_indices)
    logger.info('rendering %d frames (step=%d, sr=%d Hz, fps=%d)',
                n_frames, step, sr, fps)
    positions = tracked_coil_positions(data, sr, coils, frame_indices)

    calib: Optional[EmaOverlayTransform] = None
    for k, f in enumerate(frame_indices):
        state = data[f, :N_TRACT_PARAMS]
        # 1. Render the sagittal SVG
        svg_path = svg_dir / f'frame_{k:05d}.svg'
        tract_state_to_svg(state, str(svg_path))
        # 2. Render SVG -> PNG (this only renders <polyline> elements)
        png_path = png_dir / f'frame_{k:05d}.png'
        render_svg_png(svg_path, png_path, scale)
        # 3. Calibrate the cm -> SVG transform ONCE (first frame), by
        #    matching ALL contours (tongue + upper + lower, ~99 cm
        #    points) to their SVG polylines
        if calib is None:
            try:
                o = get_outlines(state)
                outlines_cm = [o[k] for k in ('tongue', 'upper', 'lower')
                               if k in o]
                calib = fit_tongue_transform(svg_path, outlines_cm,
                                             transform)
            except Exception as e:
                logger.warning('outline calibration failed (%s); using '
                               'the default transform', e)
                calib = transform
            logger.info('EMA overlay transform calibrated on frame 0: '
                        '%s', calib)
        # 4. Draw the tracked coil positions (no snap, no rate limit)
        if positions[k]:
            _draw_ema_on_png(png_path, positions[k], calib or transform,
                             scale=scale)

    # Encode the PNG sequence to MP4 with ffmpeg
    return _encode_mp4(png_dir, out_path, fps=fps,
                       wav_path=wav_path, scale=scale)


# ========================================================================== #
# ffmpeg encoding                                                             #
# ========================================================================== #

def _encode_mp4(
    png_dir: Path,
    out_path: Path,
    fps: int,
    wav_path: Optional[Path] = None,
    scale: int = 2,
) -> Path:
    """Encode the PNG sequence into an MP4 (H.264 + AAC if WAV provided)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_png = len(list(png_dir.glob('*.png')))
    if n_png == 0:
        raise RuntimeError(f'no PNG frames in {png_dir}')

    cmd = [
        'ffmpeg', '-y',
        '-framerate', str(fps),
        '-i', str(png_dir / 'frame_%05d.png'),
    ]
    if wav_path is not None:
        wav_path = Path(wav_path)
        cmd += ['-i', str(wav_path)]
    cmd += [
        '-c:v', 'libx264',
        '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart',
    ]
    if wav_path is not None:
        cmd += ['-c:a', 'aac', '-b:a', '192k', '-shortest']
    cmd += [str(out_path)]

    logger.info('ffmpeg: %s', ' '.join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(
            f'ffmpeg failed (code {r.returncode}):\n{r.stderr[:1500]}')
    logger.info('MP4 written: %s (%d frames, %d fps)',
                out_path, n_png, fps)
    return out_path.resolve()


__all__ = [
    'EmaOverlayTransform',
    'EMA_OVERLAY_TRANSFORM',
    'EMA_COIL_COLORS',
    'tracked_coil_positions',
    'fit_tongue_transform',
    'render_ema_overlay_video',
]
