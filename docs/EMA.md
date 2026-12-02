# VTL → EMA simulation — package documentation

> **Add-on 5** — EMA (Electromagnetic Articulography) coil trajectories
> simulated from the VTL `.tract` anchor points.

This document describes the **VTL → EMA** patch for `the host pipeline (covtl-pipeline)`.
The patch adds a new module `vtl_synth/core/ema.py`, an output-writer
module `vtl_synth/core/ema_writer.py`, a CLI subcommand
`vtl-synth tract-to-ema`, and a 43-test pytest suite. No existing
code path is modified — the patch is purely additive.

> **v2 — material-point tracking.** Since v2 the coils are *glued* to
> tissue points: each contour is segmented into anatomical chains
> (tongue surface vs sublingual base, inciso-labial complex) and each
> coil is tracked on its own chain instead of being re-selected as
> the per-frame argmax. Layer changes are impossible by construction
> and the output speed is capped at 0.14 cm/frame. The algorithm,
> parameters and quality metrics are documented in the patch README
> ("Coil anchoring (material-point tracking)"); the placement
> heuristics below now serve as the *initialiser* (frame 0).

## 1. Purpose

Given a `.tract` file produced by `vtl-synth run` (400 Hz, 19 tract
+ 11 glottis parameters per frame), the patch produces a coil-
trajectory file that mimics the data a Carstens AG500 / NDI Wavefront
EMA system would have recorded if a real speaker had articulated the
same sequence.

Standard coil set (7 coils):

| Coil | Articulator             | VTL params used           |
|------|-------------------------|----------------------------|
| `T1` | Tongue tip (apex)       | TTX, TTY (+ JX, JA)        |
| `T2` | Tongue blade (laminal)  | TBX, TBY (+ JX, JA)        |
| `T3` | Tongue dorsum (dorsal)  | TCX, TCY (+ JX)            |
| `UL` | Upper lip               | LP, LD/2, JX (from outline)|
| `LL` | Lower lip               | LP, -LD/2, JX (from outline)|
| `JAW`| Jaw (mentum)            | JX, JA (from outline)      |
| `VEL`| Velum (soft palate)     | VS, VO                     |

Optional coils `TR` (tongue root) and `HX` (hyoid) are also available
for research use.

## 2. Quick start

### CLI

```bash
# Default extraction (mode='vtl' if the VTL wheel is installed, else 'approx')
vtl-synth tract-to-ema out/x.tract -o out/x.ema

# Force the affine fallback (no VTL wheel required)
vtl-synth tract-to-ema out/x.tract --mode approx -o out/x.csv

# Decimate to 100 Hz (standard EMA rate) and select 5 coils only
vtl-synth tract-to-ema out/x.tract --sample-rate 100 \
    --coils T1,T2,T3,UL,LL -o out/x.csv

# Other formats
vtl-synth tract-to-ema out/x.tract --format .json -o out/x.json
vtl-synth tract-to-ema out/x.tract --format .pos  -o out/x.pos
vtl-synth tract-to-ema out/x.tract --format .npy  -o out/x.npy
```

### Python API

```python
from vtl_synth.core.ema import EmaExtractor
from vtl_synth.core.ema_writer import write_ema

ext = EmaExtractor(coils=['T1', 'T2', 'T3', 'UL', 'LL', 'JAW', 'VEL'],
                   mode='vtl',          # 'vtl' or 'approx'
                   sample_rate=100.0)   # decimate to 100 Hz
result = ext.extract_from_tract('out/x.tract')
print(result.n_frames, result.coils, result.duration_s)

write_ema(result, 'out/x.csv')
write_ema(result, 'out/x.json')
```

The result is an `EmaResult` dataclass with `data` (shape
`(n_frames, n_coils, 2)`), `sample_rate`, `coils`, `mode`, and
`tract_path` fields.

## 3. Two extraction modes

### 3.1 `mode='vtl'` (default, anatomically accurate)

Calls `vocaltractlab_cython.get_outlines(tract_state)` on each frame
to obtain the mid-sagittal contour of the vocal tract. Anatomical
landmarks are identified on the contour:

- **T1**: anterior-most point of the `tongue` outline (`argmax(x)`)
- **T2, T3**: arc-length parametrisation backwards along the tongue
  surface from T1, at 1/3 and 2/3 of the arc length to T1
- **UL**: anterior-most point of the `upper` outline
- **LL**: anterior-most point of the `lower` outline
- **JAW**: inferior-most point of the anterior third of the `lower`
  outline
- **VEL**: not exposed by `get_outlines` — falls back to the affine
  mapping from `VS`, `VO`

Requires `vocaltractlab-cython >= 0.0.16` and an active `.speaker`
file (JD3 by default; s1/s2/m01/w02 also supported via
`install_speaker.py`). If the wheel is not installed, the patch
**silently degrades to `mode='approx'`** with a warning log.

### 3.2 `mode='approx'` (fallback, no VTL wheel)

Computes `(x, y)` for each coil directly from the 19 VTL parameters
using a documented affine mapping:

```
pos[coil] = REST_POS[coil] + sum_k w_k * (param[k] - NEUTRAL_VTL[k])
```

The sensitivities `w_k` (one per `(coil, VTL_param)` pair) are
derived from the COVTL parameter semantics: e.g. `JX` (jaw advance)
shifts the jaw, lips, and tongue coils anteriorly with weight `0.3`
to `0.6`; `JA` (jaw opening) lowers the jaw and lower lip; `LD`
(lip aperture) raises the upper lip and lowers the lower lip; etc.
The full table is in `_COIL_SENSITIVITY` inside `ema.py`.

This mode is **less accurate** than `mode='vtl'` (no anatomical
contour, no speaker-specific geometry), but it is sufficient for
testing the I/O, writers, and downstream analysis pipelines in
environments where the VTL wheel is not available. It is also the
mode used by the test suite (`tests/test_ema.py`, 31 tests).

## 4. Output formats

| Format | Extension | Description |
|--------|-----------|-------------|
| CSV    | `.csv`    | Header `t_ms,x_T1,y_T1,x_T2,y_T2,...`; one row per frame. Easy pandas/R/Excel load. |
| JSON   | `.json`   | Structured payload with metadata (`n_frames`, `coils`, `sample_rate_hz`, `mode`) + the trajectory array. |
| Posit  | `.pos`    | Header `# n_coils sample_rate_hz coil1 coil2 ...`; then `x1 y1 x2 y2 ...` per frame. |
| NumPy  | `.npy`    | Raw `(n, k, 2)` array. No metadata; reload with `np.load`. |

The format is selected by the file extension when calling
`write_ema(result, path)`.

## 5. CLI reference

```
vtl-synth tract-to-ema [-h] tract [options]

positional:
  tract                input .tract file (400 Hz)

options:
  -o, --output PATH    output file (default: stem of the .tract + .csv)
  --format EXT         .csv / .json / .pos / .npy (default: .csv)
  --mode MODE          'vtl' (accurate, default) or 'approx' (no VTL)
  --sample-rate HZ     output rate in Hz (default: 400; pass 100 or
                       200 to decimate to standard EMA rate)
  --coils LIST         comma-separated coil names
                       (default: T1,T2,T3,UL,LL,JAW,VEL)
```

## 6. Tests

The patch ships with 31 pytest tests in `tests/test_ema.py` covering:

- Coil catalogue and validation (`test_default_coil_set`,
  `test_unknown_coil_rejected`, ...)
- Affine fallback shape and decimation
  (`test_approx_extraction_shape`, `test_decimation_to_100hz`, ...)
- Anatomical sanity (`test_approx_neutral_state_matches_rest_pos`,
  `test_approx_jaw_moves_with_JA`, `test_anatomical_bounds_approx_mode`)
- Contour landmark identification on simulated outlines
  (`test_landmarks_pick_anterior_tongue_tip`,
  `test_landmarks_pick_t2_t3_along_arc`, ...)
- Writer round-trips (CSV, JSON, Posit, NPY)
- CLI integration

Run them with:

```bash
pytest tests/test_ema.py -v
```

All 31 tests pass without `vocaltractlab-cython` installed — the
affine fallback is exercised throughout.

## 7. Files added / modified by this patch

| File | Status | Purpose |
|------|--------|---------|
| `vtl_synth/core/ema.py` | NEW | EMA extractor (vtl + approx modes) |
| `vtl_synth/core/ema_writer.py` | NEW | Multi-format writers |
| `vtl_synth/cli/main.py` | MODIFIED | New `tract-to-ema` subcommand |
| `tests/test_ema.py` | NEW | 31 pytest tests |
| `docs/EMA.md` | NEW | This document |

## 8. References

1. F. Berthommier, "A mathematical model of the vowel space",
   arXiv:2111.00868, 2021. https://arxiv.org/abs/2111.00868
2. F. Berthommier, "Why can big.bi be changed to bi.gbi?",
   arXiv:2307.02299, 2023. https://arxiv.org/abs/2307.02299
3. F. Berthommier, "Synthèse de syllabes avec un modèle de Maeda
   piloté par une représentation complexe", JEP 2024.
   https://aclanthology.org/2024.jeptalnrecital-jep.55/
4. F. Berthommier, "Articulatory modeling of the S-shaped F2
   trajectories observed in Öhman's spectrographic analysis of VCV
   syllables", Interspeech 2025. HAL: hal-05233039.
5. P. Birkholz, VocalTractLab 2.4. https://www.vocaltractlab.de/

## 9. Open questions / future work

The patch is designed to be **extendable** as the state-of-the-art
document `etat_art_vtl_ema.pdf` becomes available:

- **Standard EMA format**: the current `.pos` writer uses a generic
  Posit-style text format. If the PDF mandates the Carstens AG500
  `.pos` binary format or the NDI Wavefront `.wav`-style container,
  a new writer `write_carstens` or `write_ndi` can be added without
  touching the extractor.
- **Coil set**: 7 coils by default; the catalogue already supports
  `TR` (tongue root) and `HX` (hyoid). If the PDF mandates 12 coils
  (e.g. with bilateral sensors or extra tongue coils T4/T5), extend
  `EMA_COIL_CATALOG` and `_COIL_SENSITIVITY`.
- **Speaker calibration**: the affine fallback uses generic rest
  positions. Speaker-specific rest positions could be loaded from
  the `*_constants.py` files in `data/speakers/` for a per-speaker
  approximation.
- **Contour-based velum**: `get_outlines` does not currently expose
  the velum. If a future VTL wheel version exposes a `velum` outline
  key, the `_identify_landmarks_from_outlines` function will pick it
  up automatically (just add the coil to the catalogue and adjust
  the function).
