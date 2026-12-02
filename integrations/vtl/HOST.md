# vtl-pipeline host integration

These files plug the virtual-EMA package into a **vtl-pipeline** clone
(VocalTractLab 2.3 native tract sequences, cmudict g2p).

## Apply to a vtl-pipeline clone

1. Keep the package importable (`pip install vtl-patch-ema` from the
   `main` branch, or copy `src/vtl_patch_ema/` into the clone's
   `vtl_pipeline/core/` as the historical patch did).
2. CLI: merge the three `tract-to-ema*` subcommands from
   `cli_main.py.modified` into `vtl_pipeline/cli/main.py`
   (functions + parser wiring). On a fresh vanilla clone the file can be
   copied as-is.
3. Cairo: `vtl_pipeline/__init__` imports a cairosvg-dependent renderer.
   Linux: `apt install libcairo2`. Windows without the GTK runtime: copy
   `conftest.py` + `_shim/` into the clone's `tests/` (import-only stub;
   the EMA overlay renders with Pillow) or set
   `PYTHONPATH=<this dir>/_shim`.

Native tract sequences (glottis/tract line pairs) are read directly by
`vtl_patch_ema.tract_io.read_tract` — the coil stage applies
**downstream of the 2.3 engine** without conversion.
