# SPDX-FileCopyrightText: 2026 Frédéric Berthommier
# SPDX-License-Identifier: GPL-3.0-or-later
# -*- coding: utf-8 -*-
"""
ema_report.py
=============
Self-contained HTML report generator for EMA simulations.

Produces a single ``.html`` file that bundles:
  - A PNG figure of the EMA trajectories (2D sagittal + time-series)
  - Optionally the MP4 video with coil overlays
  - An auto-generated textual description (statistics computed from
    the actual data — no hardcoded values)

All assets are embedded as base64 data URIs, so the HTML works
offline (e.g. opened directly in Safari on iPhone).

The PNG figure is generated on the fly by :func:`plot_trajectories`,
which is also exposed for standalone use.

Public API
----------
- :func:`plot_trajectories` — render the trajectory figure to a PNG file
- :func:`generate_html_report` — produce the self-contained HTML
- :func:`describe_trajectories` — auto-generate the textual description
"""

from __future__ import annotations

import base64
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)


# ========================================================================== #
# 1. Trajectory plot (PNG)                                                   #
# ========================================================================== #

def plot_trajectories(
    result,
    out_png: Union[str, Path],
    title: Optional[str] = None,
) -> Path:
    """Render the trajectory figure (2D + time-series) to a PNG file.

    Parameters
    ----------
    result : EmaResult
        Output of :class:`vtl_synth.core.ema.EmaExtractor.extract_from_tract`.
    out_png : path
        Output PNG path.
    title : str, optional
        Figure title. Defaults to the source tract file name.

    Returns
    -------
    Path
        Absolute path of the written PNG.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from vtl_patch_ema.overlay import EMA_COIL_COLORS

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    n_frames = result.n_frames
    n_coils = result.n_coils
    t = np.arange(n_frames) / result.sample_rate
    data = result.data   # (n, k, 2)
    coils = result.coils
    colors = {c: tuple(np.array(EMA_COIL_COLORS[c]) / 255.0) for c in coils}

    # Source label
    src_label = (Path(result.tract_path).stem.replace('_', ' ')
                 if result.tract_path else 'tract')

    fig = plt.figure(figsize=(14, 10), constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.1, 1.4], hspace=0.08)

    # ---- Top: 2D sagittal trajectories ----
    ax2d = fig.add_subplot(gs[0, 0])
    ax2d.set_aspect('equal')
    ax2d.set_facecolor('#fafafa')
    ax2d.set_title(
        'EMA coil trajectories in the VTL sagittal plane\n'
        f'"{src_label}"  ({result.duration_s:.2f} s, {result.mode} mode)',
        fontsize=12, fontweight='bold')

    for k, coil in enumerate(coils):
        xy = data[:, k, :]
        x, y = xy[:, 0], xy[:, 1]
        base = colors[coil]
        points = np.column_stack([x, y]).reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        n_seg = len(segments)
        alphas = np.linspace(0.15, 1.0, n_seg)
        rgba = np.tile(np.array(base), (n_seg, 1))
        rgba = np.column_stack([rgba, alphas])
        lc = LineCollection(segments, colors=rgba, linewidths=2.2)
        ax2d.add_collection(lc)
        ax2d.plot(x[0], y[0], 'o', color=base, markersize=7,
                  markerfacecolor='white', markeredgewidth=1.5)
        ax2d.plot(x[-1], y[-1], 'o', color=base, markersize=8)
        ax2d.annotate(coil, xy=(x[-1], y[-1]),
                      xytext=(6, 4), textcoords='offset points',
                      fontsize=10, fontweight='bold', color=base)

    ax2d.set_xlabel('x (cm, anterior →)')
    ax2d.set_ylabel('y (cm, superior ↑)')
    ax2d.grid(True, alpha=0.3, linestyle=':')
    all_x = data[:, :, 0].flatten()
    all_y = data[:, :, 1].flatten()
    ax2d.set_xlim(all_x.min() - 0.5, all_x.max() + 1.0)
    ax2d.set_ylim(all_y.min() - 0.5, all_y.max() + 0.5)
    legend_text = '  '.join([f'● {c}' for c in coils])
    ax2d.text(0.02, 0.98, 'Coils: ' + legend_text,
              transform=ax2d.transAxes, fontsize=9, va='top', ha='left',
              bbox=dict(boxstyle='round,pad=0.4', fc='white',
                        ec='gray', alpha=0.85))

    # ---- Bottom: time-series (one subplot per coil) ----
    gs_ts = gs[1, 0].subgridspec(n_coils, 1, hspace=0.05)
    axs = [fig.add_subplot(gs_ts[k, 0]) for k in range(n_coils)]
    for k, coil in enumerate(coils):
        ax = axs[k]
        base = colors[coil]
        ax.plot(t, data[:, k, 0], color=base, linewidth=1.6,
                linestyle='-', label='x (antero-posterior)')
        ax.plot(t, data[:, k, 1], color=base, linewidth=1.4,
                linestyle='--', alpha=0.65,
                label='y (supero-inferior)')
        ax.set_ylabel(coil, fontsize=10, fontweight='bold',
                      color=base, rotation=0, labelpad=22, va='center')
        ax.grid(True, alpha=0.25, linestyle=':')
        ax.tick_params(labelsize=8)
        if k == 0:
            ax.legend(loc='upper right', fontsize=8, ncol=2,
                      framealpha=0.9)
        if k < n_coils - 1:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel('time (s)', fontsize=10)
    for ax in axs:
        ax.set_xlim(0, t[-1])

    if title:
        fig.suptitle(title, fontsize=13, fontweight='bold', y=0.995)
    else:
        fig.suptitle('Classical EMA representation — VTL → EMA simulation',
                     fontsize=13, fontweight='bold', y=0.995)

    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    logger.info('trajectory PNG: %s', out_png)
    return out_png.resolve()


# ========================================================================== #
# 2. Auto-generated description                                              #
# ========================================================================== #

@dataclass
class CoilStats:
    """Per-coil trajectory statistics, used by the auto-describer."""
    name: str
    x_mean: float
    x_range: float
    y_mean: float
    y_range: float
    excursion_cm: float   # total path length in cm
    n_samples: int

    def as_dict(self) -> Dict[str, float]:
        return {
            'x_mean_cm': round(self.x_mean, 3),
            'x_range_cm': round(self.x_range, 3),
            'y_mean_cm': round(self.y_mean, 3),
            'y_range_cm': round(self.y_range, 3),
            'excursion_cm': round(self.excursion_cm, 3),
            'n_samples': self.n_samples,
        }


def compute_coil_stats(result) -> List[CoilStats]:
    """Compute per-coil trajectory statistics from an EmaResult."""
    data = result.data   # (n, k, 2)
    stats: List[CoilStats] = []
    for k, name in enumerate(result.coils):
        xy = data[:, k, :]
        x = xy[:, 0]
        y = xy[:, 1]
        # Path length = sum of Euclidean distances between consecutive samples
        if len(xy) >= 2:
            seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
            excursion = float(seg.sum())
        else:
            excursion = 0.0
        stats.append(CoilStats(
            name=name,
            x_mean=float(np.mean(x)),
            x_range=float(x.max() - x.min()),
            y_mean=float(np.mean(y)),
            y_range=float(y.max() - y.min()),
            excursion_cm=excursion,
            n_samples=len(xy),
        ))
    return stats


def describe_trajectories(
    result,
    sampa: Optional[str] = None,
) -> Dict[str, str]:
    """Auto-generate a textual description of the trajectories.

    The description is **purely data-driven**: it computes statistics
    from the actual EmaResult (means, ranges, excursions) and
    references the SAMPA transcript if provided.

    Returns
    -------
    dict
        Keys: 'overview', 'per_coil', 'summary_table_rows'
    """
    stats = compute_coil_stats(result)
    n_syl = (sampa.count('.') + 1) if sampa else None

    # Overview
    overview_parts = [
        f'The synthesis produced {result.n_frames} frames at '
        f'{result.sample_rate:.0f} Hz ({result.duration_s:.2f} s total).',
    ]
    if sampa:
        overview_parts.append(
            f'The phonetic sequence in SAMPA notation is '
            f'`{sampa}` ({n_syl} syllables).')
    overview_parts.append(
        f'Extraction mode: `{result.mode}` '
        f'({"VTL outlines (anatomically accurate)" if result.mode == "vtl"
          else "affine fallback (no VTL wheel)"}).')
    overview_parts.append(
        f'The default {result.n_coils}-coil set '
        f'({", ".join(result.coils)}) was used, '
        f'following the standard Carstens AG500 placement.')
    overview = ' '.join(overview_parts)

    # Per-coil description: order coils by excursion (descending)
    sorted_stats = sorted(stats, key=lambda s: -s.excursion_cm)
    per_coil_lines = []
    for s in sorted_stats:
        per_coil_lines.append(
            f'**{s.name}** — mean position '
            f'({s.x_mean:+.2f}, {s.y_mean:+.2f}) cm, '
            f'x range {s.x_range:.2f} cm, y range {s.y_range:.2f} cm, '
            f'total excursion {s.excursion_cm:.2f} cm.')
    per_coil = '\n'.join(per_coil_lines)

    # Summary table rows (HTML)
    summary_rows = []
    for s in stats:
        summary_rows.append(
            f'<tr><td>{s.name}</td>'
            f'<td>{s.x_mean:+.2f}</td><td>{s.y_mean:+.2f}</td>'
            f'<td>{s.x_range:.2f}</td><td>{s.y_range:.2f}</td>'
            f'<td>{s.excursion_cm:.2f}</td></tr>')

    return {
        'overview': overview,
        'per_coil': per_coil,
        'summary_table_rows': ''.join(summary_rows),
        'n_syllables': str(n_syl) if n_syl else 'N/A',
    }


# ========================================================================== #
# 3. HTML report                                                              #
# ========================================================================== #

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Rapport EMA — {source_label}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
         background: #f8f8f8; color: #2a2a2a; margin: 0; padding: 20px;
         line-height: 1.5; max-width: 1000px; margin: 0 auto; }}
  h1 {{ color: #2c3e50; border-bottom: 3px solid #2c3e50; padding-bottom: 10px; }}
  h2 {{ color: #34495e; margin-top: 32px; }}
  .figure {{ text-align: center; margin: 20px 0; background: white;
            padding: 12px; border-radius: 8px; box-shadow: 0 2px 6px rgba(0,0,0,0.08); }}
  .figure img {{ max-width: 100%; height: auto; }}
  .info {{ background: white; padding: 16px; border-radius: 8px;
           margin: 16px 0; box-shadow: 0 2px 6px rgba(0,0,0,0.08); }}
  .video-wrap {{ text-align: center; margin: 20px 0; background: white;
                padding: 12px; border-radius: 8px;
                box-shadow: 0 2px 6px rgba(0,0,0,0.08); }}
  video {{ max-width: 100%; }}
  table {{ border-collapse: collapse; width: 100%; margin: 16px 0;
           background: white; box-shadow: 0 2px 6px rgba(0,0,0,0.08); }}
  th, td {{ border: 1px solid #ddd; padding: 10px 8px; text-align: center;
           font-size: 13px; }}
  th {{ background: #2c3e50; color: white; }}
  tr:nth-child(even) {{ background: #f2f2f2; }}
  code {{ background: #eef; padding: 1px 4px; border-radius: 3px;
          font-family: monospace; font-size: 13px; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 12px; justify-content: center;
             margin: 12px 0; font-size: 14px; }}
  .legend span {{ padding: 4px 10px; border-radius: 14px; color: white;
                  font-weight: bold; }}
  .c-T1 {{ background: #ff3c3c; }}
  .c-T2 {{ background: #ff8c3c; }}
  .c-T3 {{ background: #ffd23c; color: #222; }}
  .c-UL {{ background: #3cc8ff; }}
  .c-LL {{ background: #3c82ff; }}
  .c-JAW {{ background: #b43cff; }}
</style>
</head>
<body>
<h1>Rapport EMA — "{source_label}"</h1>

<div class="info">
<strong>Synthèse VTL :</strong> {n_frames} frames à {sample_rate:.0f} Hz, durée {duration:.2f} s.<br>
<strong>Phrase SAMPA :</strong> <code>{sampa}</code> ({n_syl} syllabes).<br>
<strong>Mode d'extraction :</strong> {mode_desc}.<br>
<strong>Bobines :</strong> {n_coils} ({coils_list}) — placement standard Carstens AG500.
</div>

<h2>Figure — Trajectoires EMA</h2>
<div class="legend">{legend_html}</div>
<div class="figure">
  <img src="data:image/png;base64,{png_b64}" alt="Trajectoires EMA">
</div>

{video_block}

<h2>Description of the observed movement</h2>
<div class="info">
<p>{overview}</p>
<p><strong>Statistiques par bobine (triées par excursion totale décroissante) :</strong></p>
<ul>
{per_coil_html}
</ul>
</div>

<h2>Tableau récapitulatif</h2>
<table>
<tr><th>Bobine</th><th>x moyen (cm)</th><th>y moyen (cm)</th>
<th>amplitude x (cm)</th><th>amplitude y (cm)</th>
<th>excursion totale (cm)</th></tr>
{summary_rows}
</table>

<p style="text-align:center; margin-top:40px; color:#888; font-size:12px;">
Auto-generated by vtl-patch-ema (virtual-EMA coil tracking on VocalTractLab contours).<br>
Sources : Birkholz VocalTractLab 2.4 ; Berthommier arXiv:2111.00868, 2307.02299,
JEP 2024, Interspeech 2025.
</p>

</body>
</html>
"""


def _try_read_sampa(tract_path: Path) -> Optional[str]:
    """Try to read the SAMPA transcript from a companion .txt file."""
    txt_path = tract_path.with_suffix('.txt')
    if not txt_path.exists():
        return None
    try:
        return txt_path.read_text(encoding='utf-8').strip()
    except Exception:
        return None


def _embed_png(png_path: Path) -> str:
    """Read a PNG and return its base64-encoded payload."""
    return base64.b64encode(png_path.read_bytes()).decode('ascii')


def _embed_mp4(mp4_path: Path) -> str:
    """Read an MP4 and return its base64-encoded payload."""
    return base64.b64encode(mp4_path.read_bytes()).decode('ascii')


def _build_legend_html(coils: List[str]) -> str:
    """Build the colored legend chips HTML for the given coils."""
    label_map = {
        'T1': 'T1 (pointe)', 'T2': 'T2 (lame)', 'T3': 'T3 (corps)',
        'UL': 'UL (lèvre sup.)', 'LL': 'LL (lèvre inf.)',
        'JAW': 'JAW (mâchoire)', 'VEL': 'VEL (voile)',
        'TR': 'TR (racine)', 'HX': 'HX (os hyoïde)',
    }
    parts = []
    for c in coils:
        cls = f'c-{c}'
        label = label_map.get(c, c)
        parts.append(f'<span class="{cls}">{label}</span>')
    return ''.join(parts)


def _build_per_coil_html(per_coil_text: str) -> str:
    """Convert the per-coil description (markdown-ish) to HTML <li> items."""
    lines = [ln.strip() for ln in per_coil_text.splitlines() if ln.strip()]
    # Convert **bold** markers
    items = []
    for ln in lines:
        ln = ln.replace('**', '<strong>', 1).replace('**', '</strong>', 1)
        items.append(f'<li>{ln}</li>')
    return '\n'.join(items)


def generate_html_report(
    tract_path: Union[str, Path],
    out_html: Union[str, Path],
    mp4_path: Optional[Union[str, Path]] = None,
    work_dir: Optional[Union[str, Path]] = None,
    mode: str = 'vtl',
    coils: Optional[List[str]] = None,
) -> Path:
    """Generate a self-contained HTML report from a .tract file.

    Parameters
    ----------
    tract_path : path
        Input .tract file (400 Hz, 19 tract + 11 glottis columns).
    out_html : path
        Output HTML file path. All assets (PNG, MP4) are embedded
        as base64 inside the HTML, so it works offline.
    mp4_path : path, optional
        MP4 video to embed (typically the EMA overlay video produced
        by ``vtl-synth tract-to-ema-video``). If None, no video block.
    work_dir : path, optional
        Working directory for the intermediate PNG. Default: a
        sibling directory next to ``out_html``.
    mode : str
        Extraction mode ('vtl' or 'approx'). See :class:`EmaExtractor`.
    coils : list of str, optional
        Coil names to extract. Default: 6-coil set.

    Returns
    -------
    Path
        Absolute path of the written HTML.
    """
    from vtl_patch_ema.ema import EmaExtractor

    tract_path = Path(tract_path)
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)

    work = Path(work_dir) if work_dir is not None else \
        out_html.parent / f'.{out_html.stem}_work'
    work.mkdir(parents=True, exist_ok=True)
    png_path = work / 'trajectories.png'

    # 1. Extract EMA + plot
    ext = EmaExtractor(coils=coils, mode=mode)
    result = ext.extract_from_tract(tract_path)
    plot_trajectories(result, png_path)

    # 2. Auto-generated description
    sampa = _try_read_sampa(tract_path)
    desc = describe_trajectories(result, sampa=sampa)

    # 3. Build HTML
    source_label = tract_path.stem.replace('_', ' ')
    mode_desc = (f'<code>{result.mode}</code> — contours VTL '
                 f'(<code>get_outlines</code>), précision anatomique'
                 if result.mode == 'vtl'
                 else f'<code>{result.mode}</code> — mapping affine '
                 f'(sans wheel VTL)')

    video_block = ''
    if mp4_path is not None and Path(mp4_path).exists():
        mp4_b64 = _embed_mp4(Path(mp4_path))
        video_block = (
            f'<h2>Video with coil overlay</h2>\n'
            f'<div class="video-wrap">\n'
            f'  <video controls width="480">\n'
            f'    <source src="data:video/mp4;base64,{mp4_b64}" '
            f'type="video/mp4">\n'
            f'    Your browser does not support embedded MP4 video.\n'
            f'  </video>\n'
            f'</div>')

    html = HTML_TEMPLATE.format(
        source_label=source_label,
        n_frames=result.n_frames,
        sample_rate=result.sample_rate,
        duration=result.duration_s,
        sampa=sampa if sampa else '(non disponible)',
        n_syl=desc['n_syllables'],
        mode_desc=mode_desc,
        n_coils=result.n_coils,
        coils_list=', '.join(result.coils),
        legend_html=_build_legend_html(result.coils),
        png_b64=_embed_png(png_path),
        video_block=video_block,
        overview=desc['overview'],
        per_coil_html=_build_per_coil_html(desc['per_coil']),
        summary_rows=desc['summary_table_rows'],
    )

    out_html.write_text(html, encoding='utf-8')
    logger.info('HTML report: %s (%d bytes)', out_html,
                out_html.stat().st_size)
    return out_html.resolve()


__all__ = [
    'plot_trajectories',
    'compute_coil_stats',
    'CoilStats',
    'describe_trajectories',
    'generate_html_report',
]
