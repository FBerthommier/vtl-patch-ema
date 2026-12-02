# vtl-patch-ema

**Virtual-EMA coil trajectories from VocalTractLab `.tract` files.**
A standalone, GPLv3 Python package — an **adaptation by
Frédéric Berthommier (GIPSA-Lab)** of the *virtual EMA* idea for
**cross-pipeline articulatory comparison**: vtl-pipeline, covtl-pipeline,
and recordings from other EMA sources (USC-TIMIT, Kasper corpus…).

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

---

## What it does

Given a VocalTractLab `.tract` parameter file (400 Hz, 19 tract
parameters per frame), the package computes the trajectories of six
**virtual EMA coils** glued to the mid-sagittal tissue contours
(`get_outlines` of the VTL wheel):

| Coil (USC-TIMIT) | Coil (package) | Articulator | Placement |
|---|---|---|---|
| **TT** | T1 | tongue tip | apex of the mucosal surface |
| **TB** | T2 | tongue blade | 1.5 cm back along the surface arc |
| **TD** | T3 | tongue dorsum | 3.0 cm back along the surface arc |
| **UL** | UL | upper lip | mid-lip, incisor-referenced |
| **LL** | LL | lower lip | 0.6 cm of arc above the incisor bottom |
| **JT** | JAW | jaw | bottom extremum of the incisor vertical line |

The coils are tracked as **material points** (v3 tracker): each coil is
initialised anatomically on a segmented contour chain, then followed
frame by frame with a position + anti-slide cost — continuous motion,
bounded by a 0.14 cm/frame articulatory speed cap, and **zero anatomical
layer changes** (tongue mucosa ↔ sublingual base, lip ↔ incisor are
impossible by construction). Outputs: CSV/JSON/Posit/NPY trajectories,
a 100 fps coil-overlay MP4, and a self-contained HTML report.

## Host integration branches (`covtl` / `vtl`)

The package on `main` is **engine-agnostic**: it applies to `.tract`
inputs, i.e. **downstream of any synthesis engine that writes them** —
VocalTractLab **2.3** (vtl-pipeline native tract sequences) and
VocalTractLab **2.4** (covtl-pipeline 30-column files). This is exactly
how the TIMIT-25 matched-pair campaign post-processed its kept `tract/`
dossier: the agent only had the `.tract` inputs and applied the covtl
EMA means.

For host-specific wiring (CLI subcommand names, cairo shim), two
integration branches carry the ready-made host files — **switch with
`git checkout covtl` / `git checkout vtl`**:

| branch | host | `integrations/<host>/` contains |
|--------|------|--------------------------------|
| `covtl` | covtl-pipeline (`vtl_synth`, Berthommier COVTL, VTL 2.4) | `cli_main.py.modified`, `test_ema.py`, `HOST.md` |
| `vtl` | vtl-pipeline (VTL 2.3, cmudict g2p) | `cli_main.py.modified`, `tests/conftest.py` + `_shim/cairosvg.py` (cairo stub), `HOST.md` |

Each `HOST.md` documents the application steps for a fresh clone of that
host. The synthesis engines stay untouched — the patch only adds the
coil stage after the `.tract`.

## Prior art and attribution

The idea of deriving **virtual EMA coil trajectories from the
VocalTractLab model** is not new — it was introduced by:

> **I. Steiner & K. Richmond (2009).** *“Towards unsupervised articulatory
> resynthesis of German utterances using EMA data.”* Proc. Interspeech
> 2009, Brighton, 2055–2058. — samples coordinates of specific vertices
> of the VTL wire-frame mesh while a gestural score is rendered, yielding
> **“virtual” EMA (VEMA) trajectories** compared to real EMA
> (Carstens AG100, coils LI/LL/TT/TB/TD at 200 Hz).

This package is **not a claim to that idea**. It is an independent
**adaptation by Frédéric Berthommier** of the same principle, in a
different context: producing coil trajectories on the *2D contours*
(`get_outlines`) of both the vtl-pipeline and covtl-pipeline synthesis
chains, for **cross-engine comparison** (matched-pair campaigns such as
TIMIT-25) and for interfacing with **other EMA corpora** (USC-TIMIT,
Kasper 7-coil). Related prior work:

- P. Birkholz (2006). *3D-Artikulatorische Sprachsynthese*, Logos — the
  3D model underlying VTL;
- P. Birkholz & B. J. Kröger (2007). *A gesture-based concept for speech
  movement control in articulatory speech synthesis*, Springer;
- I. Steiner & K. Richmond (2008). *Generating gestural timing from EMA
  data using articulatory resynthesis*, Proc. SSP8, 313–316;
- P. J. Jackson & V. D. Singampalli (2009). *Statistical identification
  of articulation constraints in the production of speech*, Speech
  Communication 51(8) — per-phone articulator relevance weighting;
- USC-TIMIT corpus (Byun & Rose, USC SAIL) — the TD/TB/TT/UL/LL/JT
  sensor naming convention adopted here.

If you use this package, please cite Steiner & Richmond (2009) for the
virtual-EMA principle **and** this repository as the adaptation.

## Install

```bash
pip install vtl-patch-ema            # affine 'approx' mode works out of the box
pip install "vtl-patch-ema[vtl]"     # + vocaltractlab-cython: anatomical mode (recommended)
pip install "vtl-patch-ema[report]"  # + matplotlib trajectory figure
```

The `vtl` extra needs the **JD3.speaker** resource shipped with the wheel
to be present (`resources/JD3.speaker`); the coil contours depend on this
speaker anatomy — the TIMIT-25 campaign verified it byte-identical on
both pipelines.

## Usage

### Command line

```bash
vtl-ema tract-to-ema myphrase.tract -o myphrase.ema.csv      # trajectories
vtl-ema tract-to-ema-video myphrase.tract myphrase.wav       # 100 fps coil MP4
vtl-ema tract-to-ema-report myphrase.tract myphrase.ema.mp4  # HTML report
```

### Python

```python
from vtl_patch_ema import extract_ema_from_tract

result = extract_ema_from_tract("myphrase.tract", mode="vtl")
result.data          # (n_frames, 6, 2) coil positions, cm, 400 Hz
result.coils         # ['T1', 'T2', 'T3', 'UL', 'LL', 'JAW']
result.anchor_stats  # tracking events: caps, rejects, drift, holds
```

### Quality metrics

The tracker enforces glued-coil behaviour. Measured on the TIMIT-25
corpus (25 sentences × 2 pipelines, 63 783 frames, see
`docs/audit_timit25_recalcul_ema.pdf` upstream):

- max step ≤ **0.14 cm/frame** on all coils (4×10⁻⁴ of the utterance
  speed budget);
- **zero anatomical layer changes** (min distance to the forbidden
  sublingual base 0.43–0.69 cm);
- posture repeatability ≤ 0.39 cm over 5 s phrases;
- coil MP4s and CSVs are produced from the same trajectories by
  construction (single source of truth).

### Example — one sentence, both `.tract` dialects

*"This was easy for us."* (TIMIT-25, sentence 001) — the same package
renders the coil overlay from **either dialect**, with no conversion:

**vtl dialect** — native tract sequence, VTL 2.3 engine
(vtl-pipeline synthesis):

![EMA coil overlay — vtl dialect (vtl-pipeline synthesis)](docs/img/001_ema_vtl.gif)

**covtl dialect** — 30-column file at 400 Hz, COVTL engine with
expressive prosody (covtl-pipeline synthesis, ×1.7 slower natural pace):

![EMA coil overlay — covtl dialect (covtl-pipeline synthesis)](docs/img/001_ema_covtl.gif)

Both dialects are read natively by `vtl_patch_ema.tract_io` — the coil
stage applies **downstream of the synthesis engines** (VTL 2.3 / 2.4).
Upstream: `vtl_vs_covtl_timit25/` campaign (25 matched pairs, JD3
identical on both sides, full quality audit in the campaign report).

`check_anchor_quality.py`-style audits ship in the upstream patch
repositories; the JSON report of the last extraction is available as
`EmaResult.anchor_stats`.

## Two .tract dialects

The reader (`vtl_patch_ema.tract_io`) accepts both file families:

- **covtl-pipeline**: one state per line — 19 tract + 11 glottis columns,
  optional `# sample_rate:` header;
- **vtl-pipeline native**: `<glottis model>` + `<n_states>` header then
  glottis/tract line pairs.

## Without the VTL wheel

A parametric `approx` mode (affine mapping of the 19 tract parameters to
coil positions) keeps the package testable and exportable without the
binary wheel — useful for CI and writer I/O checks. Accuracy is coarse
(~5 mm).

## Development

```bash
pip install -e ".[dev]"
pytest            # synthetic-contour tests run without the VTL wheel
```

## Release flow (staged)

This package is **not published directly to PyPI**. Releases go through
three stages, in order:

1. **GitHub** — push the tag; CI runs the test suite (57 tests, the
   synthetic subset without the VTL wheel);
2. **TestPyPI** — dry run on the staging index:

   ```bash
   python -m build
   python -m twine upload --repository testpypi dist/*
   # verify: pip install --index-url https://test.pypi.org/simple/ vtl-patch-ema
   # and: pip install --index-url https://test.pypi.org/simple/    #       --extra-index-url https://pypi.org/simple "vtl-patch-ema[vtl]"
   ```

3. **PyPI** — only after the TestPyPI install passes:

   ```bash
   python -m twine upload dist/*
   ```

All three stages distribute the same GPLv3 source; the `vtl` extra
(`vocaltractlab-cython`) is resolved from the normal index at install
time, not embedded.

## License

**GPL-3.0-or-later** — see [LICENSE](LICENSE). The package depends on and
redistributes nothing from the proprietary parts of VocalTractLab; it
requires the separately distributed `vocaltractlab-cython` wheel
(GPL-3.0) at runtime for the anatomical mode.

## References

1. I. Steiner & K. Richmond (2009), Interspeech 2009, 2055–2058 —
   virtual EMA from VTL (prior art).
2. P. Birkholz (2006). *3D-Artikulatorische Sprachsynthese*, Logos.
3. P. Birkholz & B. J. Kröger (2007), Springer (gesture control).
4. USC-TIMIT corpus — sensor naming (Byun & Rose, USC SAIL).
5. F. Berthommier (2021–2025) — COVTL model, vtl-pipeline,
   covtl-pipeline, cross-pipeline comparison campaigns.
