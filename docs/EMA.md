# Virtual-EMA coil tracking — package documentation

`vtl-patch-ema` computes **virtual-EMA coil trajectories** on the
mid-sagittal contours of a VocalTractLab `.tract` file (400 Hz, 19 tract
parameters per frame). It is an adaptation of the virtual-EMA principle
of Steiner & Richmond (Interspeech 2009): instead of recording fleshpoint
movements with an electromagnetic articulograph, coil positions are
computed frame by frame on the synthesised vocal-tract contours.

## Principle

A real EMA coil is *glued to one tissue point*. The package therefore
works in two stages:

1. **Segmentation** — each contour is split into anatomical chains
   (tongue mucosal surface vs sublingual base: dominant vertical gutter;
   inciso-labial complexes: structural incisor-line detection).
2. **Material-point tracking** — every coil is initialised anatomically
   on its chain (apex, incisor bottom, lip walls) then followed frame by
   frame with a position + anti-slide cost, an articulatory speed cap
   (0.14 cm/frame at 400 Hz) and guardrails (reject / hold /
   re-initialisation). A layer change is impossible by construction.

Coils follow the USC-TIMIT naming: **TT, TB, TD** (tongue tip, blade,
dorsum), **UL, LL** (lips), **JT** (jaw, at the incisor-line bottom).

## Scope: downstream of the synthesis engines

The package applies to **`.tract` inputs** and is therefore downstream of
any engine that produces them — VocalTractLab 2.3 (vtl-pipeline native
tract sequences) and VocalTractLab 2.4 (covtl-pipeline 30-column files)
alike. Both dialects are read by `tract_io.read_tract`; no conversion and
no engine run is needed. This is how the TIMIT-25 matched-pair campaign
(25 sentences, JD3 identical on both sides) was post-processed: the kept
`tract/` dossier is the only input.

## Coil set

| Coil | Articulator | Anchor |
|---|---|---|
| TT | tongue tip | apex of the mucosal surface |
| TB | tongue blade | 1.5 cm back along the surface arc |
| TD | tongue dorsum | 3.0 cm back along the surface arc |
| UL | upper lip | mid-lip, upper-incisor referenced |
| LL | lower lip | 0.6 cm of arc above the incisor bottom |
| JT | jaw | bottom extremum of the incisor vertical line |

## CLI

```
vtl-ema tract-to-ema myphrase.tract -o myphrase.ema.csv
vtl-ema tract-to-ema-video myphrase.tract myphrase.wav   # 100 fps MP4
vtl-ema tract-to-ema-report myphrase.tract myphrase.ema.mp4
```

`--mode approx` (affine mapping, no VTL wheel required) is available for
CI and writer checks.

## Known limits

- The engine may rebuild contour shapes in discrete steps (shape
  parameters move 0.25 per frame); coils catch up within the 0.14
  cm/frame cap, leaving 1-2 frames of <= 0.35 cm off-surface transient.
- The video overlay and the CSV share the same trajectories (single
  source of truth) — the drawn coils cannot disagree with the data.
