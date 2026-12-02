# SPDX-FileCopyrightText: 2026 Frédéric Berthommier
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pillow rasteriser for VTL sagittal SVG files (no cairo required).

Extracted from the covtl-pipeline renderer; the VTL SVG contains only a
background <rect> and <polyline> elements, which are drawn directly with
PIL.ImageDraw.
"""
from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image, ImageDraw

SVG_NS = '{http://www.w3.org/2000/svg}'


def _parse_svg_retry(svg_path: Path, tries: int = 4) -> ET.ElementTree:
    for k in range(tries):
        try:
            return ET.parse(svg_path)
        except ET.ParseError:
            if svg_path.stat().st_size == 0:
                raise
            time.sleep(0.05 * (k + 1))   # immediate re-read on network share
    return ET.parse(svg_path)


def render_svg_png(svg_path, png_path, scale: int) -> None:
    """Rasterise one VTL sagittal SVG into a PNG (Pillow backend)."""
    svg_path, png_path = Path(svg_path), Path(png_path)
    root = _parse_svg_retry(svg_path).getroot()
    vx, vy, vw, vh = (float(v) for v in root.get('viewBox').split())
    img = Image.new('RGB', (int(vw * scale), int(vh * scale)), 'white')
    draw = ImageDraw.Draw(img)

    def to_px(x: float, y: float):
        return ((x - vx) * scale, (y - vy) * scale)

    for el in root.iter():
        tag = el.tag.replace(SVG_NS, '')
        if tag == 'rect':
            continue                      # background: image already white
        if tag != 'polyline':
            continue
        nums = el.get('points', '').split()
        pix = [to_px(float(nums[i]), float(nums[i + 1]))
               for i in range(0, len(nums) - 1, 2)]
        if len(pix) < 2:
            continue
        stroke = el.get('stroke', 'black')
        width = max(1, round(float(el.get('stroke-width', 1)) * scale))
        fill = el.get('fill', 'none')
        if fill not in (None, 'none'):
            draw.polygon(pix, fill=fill, outline=stroke)
        else:
            draw.line(pix, fill=stroke, width=width, joint='curve')
    img.save(png_path)
