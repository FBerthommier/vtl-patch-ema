# covtl-pipeline host integration

These files plug the virtual-EMA package into a **covtl-pipeline** clone
(the `vtl_synth` package, Berthommier COVTL model, VTL 2.4 via
vocaltractlab-cython).

## Apply to a covtl-pipeline clone

1. Keep the package importable (`pip install vtl-patch-ema` from the
   `main` branch, or copy `src/vtl_patch_ema/` into the clone's
   `vtl_synth/core/` as the historical patch did).
2. CLI: merge the three `tract-to-ema*` subcommands from
   `cli_main.py.modified` into `vtl_synth/cli/main.py`
   (functions + parser wiring). On a fresh vanilla clone the file can be
   copied as-is.
3. Tests: `test_ema.py` expects `vtl_patch_ema` importable — keep the
   package installed (`pip install -e <this repo>`).

The synthesis engines are untouched: the patch only adds the coil
extraction / rendering stage **downstream of the 400 Hz .tract**.
