#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""
demo_ema.py — end-to-end demonstration of the VTL → EMA patch
==============================================================

Run after installing the patch on covtl-pipeline. Produces:
  - out/demo.tract  + out/demo.wav + out/demo.mp4  (synthesis)
  - out/demo.ema.csv + out/demo.ema.json           (EMA trajectories)
  - out/demo.ema.mp4                                 (overlay video)
  - out/demo.report.html                            (self-contained HTML)

Usage:
    python examples/demo_ema.py
    python examples/demo_ema.py --text "this is easy for us"
    python examples/demo_ema.py --text "bonjour" --lang fr --speaker m01
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description='VTL -> EMA end-to-end demo')
    ap.add_argument('--text', default='this is easy for us',
                    help='text to synthesize (default: "this is easy for us")')
    ap.add_argument('--lang', default=None,
                    help='language (default: active language in constants.py)')
    ap.add_argument('--speaker', default=None,
                    help='speaker name (default: active speaker)')
    ap.add_argument('--output-dir', default='./out',
                    help='output directory (default: ./out)')
    ap.add_argument('--mode', default='vtl', choices=['vtl', 'approx'],
                    help='EMA extraction mode (default: vtl)')
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    label = args.text.lower().replace(' ', '_').replace("'", '')[:40]

    # Step 1: synthesis (text -> .tract + .wav + .mp4)
    print(f'\n[1/4] synthesis: "{args.text}"')
    from vtl_synth import Pipeline
    pipe_kwargs = {}
    if args.lang:
        pipe_kwargs['lang'] = args.lang
    if args.speaker:
        pipe_kwargs['speaker'] = args.speaker
    pipe = Pipeline(**pipe_kwargs)
    result = pipe.run(args.text, output_dir=str(out_dir), label=label,
                      use_g2p=True, video=True)
    tract_path = Path(result.tract_path)
    wav_path = Path(result.wav_path)
    print(f'  tract : {tract_path} ({result.n_frames} frames)')
    print(f'  wav   : {wav_path} ({result.duration_s:.2f} s)')
    print(f'  SAMPA : {result.sampa}')

    # Step 2: EMA extraction
    print(f'\n[2/4] EMA extraction ({args.mode} mode)')
    from vtl_patch_ema.ema import EmaExtractor
    from vtl_patch_ema.ema_writer import write_ema
    ext = EmaExtractor(mode=args.mode)
    ema_result = ext.extract_from_tract(tract_path)
    csv_path = out_dir / f'{label}.ema.csv'
    json_path = out_dir / f'{label}.ema.json'
    write_ema(ema_result, csv_path)
    write_ema(ema_result, json_path)
    print(f'  csv  : {csv_path}')
    print(f'  json : {json_path}')
    print(f'  coils: {ema_result.coils}')

    # Step 3: EMA overlay video
    print(f'\n[3/4] EMA overlay video')
    from vtl_synth.video.ema_overlay import render_ema_overlay_video
    mp4_path = out_dir / f'{label}.ema.mp4'
    render_ema_overlay_video(
        tract_path=tract_path, out_path=mp4_path, wav_path=wav_path)
    print(f'  mp4  : {mp4_path}')

    # Step 4: HTML report
    print(f'\n[4/4] self-contained HTML report')
    from vtl_synth.core.ema_report import generate_html_report
    html_path = out_dir / f'{label}.report.html'
    generate_html_report(tract_path=tract_path, out_html=html_path,
                         mp4_path=mp4_path, mode=args.mode)
    print(f'  html : {html_path} ({html_path.stat().st_size:,} bytes)')

    print(f'\n[+] DONE. Open {html_path} in a browser to view the full report.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
