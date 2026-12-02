# Changelog

All notable changes to this project are documented here. Format based on
[Keep a Changelog](https://keepachangelog.com/); versioning: SemVer.

## [0.1.0] — 2026-12-02

First public release of the standalone package (adaptation of the v3.2
EMA patch, previously distributed as in-repo patches for
covtl-pipeline / vtl-pipeline).

### Added
- `ema.py`: material-point coil tracker v3.2 — anatomical-chain
  segmentation (tongue surface/base gutter split; inciso-labial chains
  with structural incisor-extremum detection), per-coil memory origins
  (apex / tip / root), speed cap 0.14 cm/frame with local on-chain
  re-projection, guardrails (reject / hold / re-init), per-extraction
  `anchor_stats`.
- `ema_writer.py`: CSV / JSON / Posit / NPY writers.
- `ema_report.py`: self-contained HTML report (trajectory figure,
  embedded video).
- `overlay.py`: 100 fps coil-overlay MP4 renderer — single source of
  truth with the CSV (no per-frame landmark re-selection, no snap).
- `svgrender.py`: Pillow rasteriser for VTL sagittal SVGs (no cairo).
- `tract_io.py`: reader for both .tract dialects (covtl single-line;
  vtl native glottis/tract pairs).
- `wheel.py`: optional `vocaltractlab-cython` bridge.
- `cli.py`: `vtl-ema tract-to-ema[-video|-report]` console entry point.
- 57 tests (synthetic-contour suite runs without the VTL wheel).

### Attribution
- Virtual-EMA principle: Steiner & Richmond, Interspeech 2009 (prior
  art) — this package is an adaptation by F. Berthommier (GIPSA-Lab)
  for cross-pipeline comparison.
- License: GPL-3.0-or-later.
