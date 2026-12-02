# SPDX-FileCopyrightText: 2026 Frédéric Berthommier
# SPDX-License-Identifier: GPL-3.0-or-later
"""Command-line interface: vtl-ema tract-to-ema[-video|-report]."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def cmd_tract_to_ema(args: argparse.Namespace) -> int:
    from vtl_patch_ema.ema import extract_ema_from_tract
    from vtl_patch_ema.ema_writer import write_ema
    tract = Path(args.tract)
    if not tract.exists():
        print(f'not found: {tract}')
        return 1
    out = Path(args.output) if args.output else \
        tract.with_suffix('.ema' + args.format)
    res = extract_ema_from_tract(tract, mode=args.mode,
                                 sample_rate=args.sample_rate)
    write_ema(res, out)
    print(f'EMA trajectories written: {out} '
          f'({res.n_frames} frames, mode={res.mode})')
    return 0


def cmd_tract_to_ema_video(args: argparse.Namespace) -> int:
    from vtl_patch_ema.overlay import render_ema_overlay_video
    tract = Path(args.tract)
    if not tract.exists():
        print(f'not found: {tract}')
        return 1
    wav = Path(args.wav) if args.wav else None
    if wav is not None and not wav.exists():
        print(f'not found: {wav}')
        return 1
    out = Path(args.output) if args.output else \
        tract.with_suffix('.ema.mp4')
    written = render_ema_overlay_video(tract_path=tract, out_path=out,
                                       wav_path=wav, fps=args.fps,
                                       scale=args.scale)
    print(f'EMA overlay video written: {written}')
    return 0


def cmd_tract_to_ema_report(args: argparse.Namespace) -> int:
    from vtl_patch_ema.ema_report import generate_html_report
    tract = Path(args.tract)
    if not tract.exists():
        print(f'not found: {tract}')
        return 1
    mp4 = Path(args.mp4) if args.mp4 else None
    out = Path(args.output) if args.output else \
        tract.with_suffix('.ema.html')
    written = generate_html_report(tract_path=tract, mp4_path=mp4,
                                   out_path=out)
    print(f'HTML report written: {written}')
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog='vtl-ema',
        description='Virtual-EMA coil trajectories from VocalTractLab '
                    '.tract files (material-point tracking)')
    sub = ap.add_subparsers(dest='command', required=True)

    p = sub.add_parser('tract-to-ema',
                       help='.tract -> EMA coil trajectories')
    p.add_argument('tract')
    p.add_argument('-o', '--output')
    p.add_argument('--format', default='.csv',
                   choices=['.csv', '.json', '.pos', '.npy'])
    p.add_argument('--mode', default='vtl', choices=['vtl', 'approx'])
    p.add_argument('--sample-rate', type=float, default=None)
    p.set_defaults(func=cmd_tract_to_ema)

    p = sub.add_parser('tract-to-ema-video',
                       help='.tract (+ .wav) -> MP4 with coil overlays')
    p.add_argument('tract')
    p.add_argument('wav', nargs='?', default=None)
    p.add_argument('-o', '--output')
    p.add_argument('--fps', type=int, default=100)
    p.add_argument('--scale', type=int, default=2)
    p.set_defaults(func=cmd_tract_to_ema_video)

    p = sub.add_parser('tract-to-ema-report',
                       help='.tract (+ .mp4) -> self-contained HTML')
    p.add_argument('tract')
    p.add_argument('mp4', nargs='?', default=None)
    p.add_argument('-o', '--output')
    p.set_defaults(func=cmd_tract_to_ema_report)

    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
