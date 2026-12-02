# SPDX-FileCopyrightText: 2026 Frédéric Berthommier
# SPDX-License-Identifier: GPL-3.0-or-later
# -*- coding: utf-8 -*-
"""
test_ema.py
===========
Tests for the VTL -> EMA simulation patch.

Three groups of tests:

  1. **Pure-Python tests** of the affine fallback (mode='approx'):
     synthetic tract arrays, no VTL wheel required.
  2. **Contour landmark identification**: feed simulated
     ``get_outlines``-style dicts to the heuristic identifier and
     check that the right coil is picked.
  3. **Writer tests**: round-trip EMA results through CSV / JSON /
     Posit / NPY and check the formats are readable back.

Run::

    pytest tests/test_ema.py -v
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vtl_synth.core.constants import (
    TRACT_PARAM_NAMES, N_TRACT_PARAMS, TRACT_SR,
)
from vtl_synth.core.ema import (
    EmaExtractor, EmaResult,
    extract_ema_from_array,
    EMA_COILS_DEFAULT, EMA_COIL_CATALOG,
    _identify_landmarks_from_outlines,   # private but tested
    _approx_coil_pos,                    # private but tested
    _segment_contour,                    # private but tested
    _segment_outlines,                   # private but tested
    _CoilTracker,                        # private but tested
)
from vtl_synth.core.ema_writer import (
    write_csv, write_json, write_posit, write_npy, write_ema,
)


# --------------------------------------------------------------------------- #
# Fixtures                                                                    #
# --------------------------------------------------------------------------- #

def _neutral_tract_state() -> np.ndarray:
    """A 19-vector tract state at the VTL neutral (rest) position."""
    s = np.zeros(N_TRACT_PARAMS, dtype=np.float64)
    # match the _NEUTRAL_VTL defaults used by the affine mapping
    for i, name in enumerate(TRACT_PARAM_NAMES):
        if name == 'HX':  s[i] = 0.30
        elif name == 'HY': s[i] = -3.50
        elif name == 'TCX': s[i] = 2.00
        elif name == 'TCY': s[i] = 2.00
        elif name == 'TTX': s[i] = 2.50
        elif name == 'TTY': s[i] = 1.50
        elif name == 'TBX': s[i] = 2.50
        elif name == 'TBY': s[i] = 1.50
        elif name == 'TRX': s[i] = 2.20
        elif name == 'LD': s[i] = 0.30
        # other params remain 0.0 (matches _NEUTRAL_VTL)
    return s


def _synthetic_tract(n_frames: int = 400, sr: float = 400.0) -> np.ndarray:
    """A tract matrix (n_frames, 19) varying the jaw and tongue tip.

    Simulates a slow jaw-open + tongue-tip-raise gesture over 1 s.
    """
    t = np.arange(n_frames) / sr
    s = np.tile(_neutral_tract_state(), (n_frames, 1))
    s[:, TRACT_PARAM_NAMES.index('JA')]  = 0.5 * np.sin(2 * np.pi * t)
    s[:, TRACT_PARAM_NAMES.index('TTY')] = 1.5 + 0.5 * np.sin(2 * np.pi * t)
    s[:, TRACT_PARAM_NAMES.index('LD')]  = 0.3 + 0.4 * (1 + np.sin(2 * np.pi * t)) / 2
    return s


# --------------------------------------------------------------------------- #
# 1. Affine-fallback extractor (no VTL wheel)                               #
# --------------------------------------------------------------------------- #

def test_default_coil_set():
    assert EMA_COILS_DEFAULT == ('T1', 'T2', 'T3', 'UL', 'LL', 'JAW')


def test_catalog_lists_all_coils():
    for c in EMA_COILS_DEFAULT:
        assert c in EMA_COIL_CATALOG
    # plus optional coils kept in the catalogue for research use
    assert 'TR' in EMA_COIL_CATALOG
    assert 'HX' in EMA_COIL_CATALOG
    assert 'VEL' in EMA_COIL_CATALOG   # available on demand, not in default


def test_unknown_coil_rejected():
    with pytest.raises(ValueError, match='unknown coil'):
        EmaExtractor(coils=['T1', 'T2', 'NOPE'])
    with pytest.raises(ValueError, match='unknown coil'):
        EmaExtractor(coils=['unknown'])
    with pytest.raises(ValueError, match='must contain at least one'):
        EmaExtractor(coils=[])


def test_unknown_mode_rejected():
    with pytest.raises(ValueError, match='mode'):
        EmaExtractor(mode='custom')


def test_approx_extraction_shape():
    tract = _synthetic_tract(n_frames=100)
    result = extract_ema_from_array(tract, sr=400.0, mode='approx')
    assert isinstance(result, EmaResult)
    assert result.n_frames == 100
    assert result.n_coils == 6
    assert result.data.shape == (100, 6, 2)
    assert result.sample_rate == 400.0
    assert result.mode == 'approx'   # forced fallback explicitly


def test_vtl_mode_falls_back_to_approx_without_wheel():
    """If the VTL wheel is unavailable, mode='vtl' degrades to 'approx'."""
    tract = _synthetic_tract(n_frames=20)
    ext = EmaExtractor(mode='vtl')   # may or may not have VTL
    result = ext.extract_from_array(tract, sr=400.0)
    # The mode actually used is recorded in the result
    assert result.mode in ('vtl', 'approx')
    assert result.data.shape == (20, 6, 2)


def test_subset_of_coils():
    tract = _synthetic_tract(n_frames=10)
    result = extract_ema_from_array(tract, mode='approx',
                                    coils=['T1', 'JAW'])
    assert result.n_coils == 2
    assert result.coils == ['T1', 'JAW']
    assert result.data.shape == (10, 2, 2)


def test_optional_coils_work():
    tract = _synthetic_tract(n_frames=10)
    result = extract_ema_from_array(tract, mode='approx',
                                    coils=['TR', 'HX', 'VEL'])
    assert result.coils == ['TR', 'HX', 'VEL']
    assert result.data.shape == (10, 3, 2)


def test_decimation_to_100hz():
    tract = _synthetic_tract(n_frames=400, sr=400.0)
    result = extract_ema_from_array(tract, mode='approx',
                                    sample_rate=100.0)
    assert result.sample_rate == 100.0
    assert result.n_frames == 100  # 400 / 4
    assert result.duration_s == pytest.approx(1.0, abs=1e-6)


def test_empty_tract_returns_empty_result():
    tract = np.zeros((0, N_TRACT_PARAMS), dtype=np.float64)
    result = extract_ema_from_array(tract, mode='approx')
    assert result.n_frames == 0
    assert result.data.shape == (0, 6, 2)


def test_wrong_input_shape_rejected():
    bad = np.zeros((10, 5), dtype=np.float64)  # too few columns
    with pytest.raises(ValueError, match='tract states'):
        extract_ema_from_array(bad, mode='approx')


def test_approx_neutral_state_matches_rest_pos():
    """At the neutral VTL state, the affine coils sit at their rest pos."""
    import vtl_synth.core.ema as ema_mod
    s = _neutral_tract_state()
    for coil in EMA_COILS_DEFAULT:
        x, y = _approx_coil_pos(coil, s)
        rest = ema_mod._REST_POS[coil]
        assert abs(x - rest[0]) < 1e-6, f'{coil}: x mismatch'
        assert abs(y - rest[1]) < 1e-6, f'{coil}: y mismatch'


def test_approx_jaw_moves_with_JA():
    """Opening the jaw (JA > 0) lowers the JAW coil."""
    s = _neutral_tract_state().copy()
    s[TRACT_PARAM_NAMES.index('JA')] = 1.0   # 1 cm jaw opening
    x0, y0 = _approx_coil_pos('JAW', _neutral_tract_state())
    x1, y1 = _approx_coil_pos('JAW', s)
    # x is essentially unchanged (JX sensitivity small)
    assert abs(x1 - x0) < 0.2
    # y must decrease (jaw lowers)
    assert y1 < y0


def test_approx_lip_aperture_drives_UL_LL_apart():
    """Increasing LD moves UL up and LL down."""
    s = _neutral_tract_state().copy()
    s[TRACT_PARAM_NAMES.index('LD')] = 1.0   # 1 cm lip aperture
    ul0 = _approx_coil_pos('UL', _neutral_tract_state())[1]
    ul1 = _approx_coil_pos('UL', s)[1]
    ll0 = _approx_coil_pos('LL', _neutral_tract_state())[1]
    ll1 = _approx_coil_pos('LL', s)[1]
    assert ul1 > ul0   # upper lip moves up
    assert ll1 < ll0   # lower lip moves down


def test_approx_tongue_tip_moves_with_TTX_TTY():
    s = _neutral_tract_state().copy()
    s[TRACT_PARAM_NAMES.index('TTX')] = 3.5   # tongue tip advanced by 1 cm
    s[TRACT_PARAM_NAMES.index('TTY')] = 2.5   # tongue tip raised by 1 cm
    x0, y0 = _approx_coil_pos('T1', _neutral_tract_state())
    x1, y1 = _approx_coil_pos('T1', s)
    assert x1 > x0   # anterior shift
    assert y1 > y0   # superior shift


# --------------------------------------------------------------------------- #
# 2. Contour landmark identification                                          #
# --------------------------------------------------------------------------- #

def _fake_tongue_outline():
    """A simple tongue contour going from root to tip (anterior = +x)."""
    # 30 points, x from 1 to 6 cm, y = 1 + 0.3*(6-x) (tongue tip raised)
    x = np.linspace(1.0, 6.0, 30)
    y = 1.0 + 0.3 * (6.0 - x)
    return np.column_stack([x, y])


def _fake_upper_outline():
    """Upper lip / hard palate contour: anterior at x≈6.8."""
    x = np.linspace(0.5, 6.8, 20)
    y = 2.5 - 0.2 * x   # palate slopes down towards the front
    return np.column_stack([x, y])


def _fake_lower_outline():
    """Lower contour: lip anterior at x≈6.8, jaw mentum around x≈5, y≈-2.8."""
    # 40 points; the anterior third (first ~13 points) goes from lip to chin
    x_front = np.linspace(6.8, 5.0, 13)
    y_front = np.linspace(0.5, -2.8, 13)
    x_back  = np.linspace(5.0, 1.0, 27)
    y_back  = np.linspace(-2.8, -1.0, 27)
    return np.column_stack([np.concatenate([x_front, x_back]),
                            np.concatenate([y_front, y_back])])


def test_landmarks_pick_anterior_tongue_tip():
    outlines = {'tongue': _fake_tongue_outline()}
    lm = _identify_landmarks_from_outlines(outlines)
    assert 'T1' in lm
    x_t1, _ = lm['T1']
    # T1 is the anterior-most point of the tongue outline
    assert abs(x_t1 - 6.0) < 0.1


def test_landmarks_pick_t2_t3_along_arc():
    outlines = {'tongue': _fake_tongue_outline()}
    lm = _identify_landmarks_from_outlines(outlines)
    assert 'T2' in lm
    assert 'T3' in lm
    # Along the arc from T1 backwards, T2 should be between T1 and T3 in x
    x1, _ = lm['T1']
    x2, _ = lm['T2']
    x3, _ = lm['T3']
    assert x1 > x2 > x3


def test_landmarks_pick_anterior_lips():
    outlines = {
        'upper': _fake_upper_outline(),
        'lower': _fake_lower_outline(),
    }
    lm = _identify_landmarks_from_outlines(outlines)
    assert 'UL' in lm
    assert 'LL' in lm
    # UL/LL are placed on the vermillion border: 0.5 cm back along the
    # arc from the anterior-most point. With the fake outline's
    # near-linear shape, that translates to x ≈ 6.3 (not the anterior
    # extreme 6.8).
    assert 6.0 < lm['UL'][0] <= 6.8 + 0.1
    assert 6.0 < lm['LL'][0] <= 6.8 + 0.1


def test_landmarks_pick_jaw_on_lower_incisor():
    outlines = {'lower': _fake_lower_outline()}
    lm = _identify_landmarks_from_outlines(outlines)
    assert 'JAW' in lm
    # JAW is attached on the lower incisor edge: within the max-x
    # window, the min_y candidate (the tooth edge sits BELOW the lip
    # tissue; rigid bony landmark, stabilised).
    x_jaw, y_jaw = lm['JAW']
    assert abs(x_jaw - 6.8) < 0.2
    assert y_jaw <= 0.5 + 1e-9
    # LL rides 0.5 cm back along the arc from the leading edge —
    # strictly behind and below the tip on this contour.
    assert 'LL' in lm
    x_ll, y_ll = lm['LL']
    assert x_ll < x_jaw and y_ll < y_jaw


def test_landmarks_no_velum_from_outlines():
    """VEL is intentionally NOT in the outlines dict — left to the
    affine fallback. Ensure _identify_landmarks_from_outlines does not
    invent it."""
    outlines = {'tongue': _fake_tongue_outline(),
                'upper': _fake_upper_outline(),
                'lower': _fake_lower_outline()}
    lm = _identify_landmarks_from_outlines(outlines)
    assert 'VEL' not in lm


def test_landmarks_empty_outlines():
    lm = _identify_landmarks_from_outlines({})
    assert lm == {}


# --------------------------------------------------------------------------- #
# 3. Writers                                                                  #
# --------------------------------------------------------------------------- #

@pytest.fixture
def result_100hz():
    tract = _synthetic_tract(n_frames=400, sr=400.0)
    return extract_ema_from_array(tract, mode='approx',
                                   sample_rate=100.0)


def test_csv_writer_round_trip(tmp_path, result_100hz):
    out = write_csv(result_100hz, tmp_path / 'out.csv')
    assert out.exists()
    lines = out.read_text(encoding='utf-8').splitlines()
    # header + 100 frames
    assert len(lines) == 101
    header = lines[0].split(',')
    assert header[0] == 't_ms'
    # 6 coils * 2 = 12 columns + 1 time = 13
    assert len(header) == 1 + 6 * 2
    # First frame time is 0 ms
    assert float(lines[1].split(',')[0]) == 0.0
    # Last frame time = (100-1)/100 * 1000 = 990 ms
    assert float(lines[-1].split(',')[0]) == pytest.approx(990.0, abs=0.1)


def test_json_writer_round_trip(tmp_path, result_100hz):
    out = write_json(result_100hz, tmp_path / 'out.json')
    assert out.exists()
    payload = json.loads(out.read_text(encoding='utf-8'))
    assert payload['format'] == 'covtl-pipeline.ema.v1'
    assert payload['n_frames'] == 100
    assert payload['n_coils'] == 6
    assert payload['sample_rate_hz'] == 100.0
    assert payload['coils'] == list(EMA_COILS_DEFAULT)
    assert payload['mode'] == 'approx'
    assert len(payload['data']) == 100
    assert len(payload['data'][0]) == 6
    assert len(payload['data'][0][0]) == 2


def test_posit_writer_round_trip(tmp_path, result_100hz):
    out = write_posit(result_100hz, tmp_path / 'out.pos')
    assert out.exists()
    lines = out.read_text(encoding='utf-8').splitlines()
    # 1 header + 100 frames
    assert len(lines) == 101
    # Header: # n_coils sample_rate coils...
    parts = lines[0].split()
    assert parts[0] == '#'
    assert int(parts[1]) == 6
    assert float(parts[2]) == 100.0
    assert parts[3:] == list(EMA_COILS_DEFAULT)
    # Each frame has 6 coils * 2 coords = 12 values
    assert len(lines[1].split()) == 6 * 2


def test_npy_writer_round_trip(tmp_path, result_100hz):
    out = write_npy(result_100hz, tmp_path / 'out.npy')
    assert out.exists()
    arr = np.load(out)
    assert arr.shape == (100, 6, 2)
    np.testing.assert_allclose(arr, result_100hz.data)


def test_write_ema_dispatch_by_extension(tmp_path, result_100hz):
    for ext, fn in [('.csv', write_csv), ('.json', write_json),
                    ('.pos', write_posit), ('.npy', write_npy)]:
        out = write_ema(result_100hz, tmp_path / f'out{ext}')
        assert out.exists()
        assert out.suffix == ext


def test_write_ema_unknown_extension(tmp_path, result_100hz):
    with pytest.raises(ValueError, match='unsupported EMA file extension'):
        write_ema(result_100hz, tmp_path / 'out.txt')


# --------------------------------------------------------------------------- #
# 4. Anatomical sanity checks on synthetic data                               #
# --------------------------------------------------------------------------- #

def test_anatomical_bounds_approx_mode(result_100hz):
    """Approx-mode coils stay within plausible anatomical bounds.

    Even with extreme synthetic gestures, the affine mapping keeps
    coils within a 10 cm x 10 cm sagittal window centered on the
    vocal tract.
    """
    x = result_100hz.data[:, :, 0]
    y = result_100hz.data[:, :, 1]
    assert np.all(np.isfinite(x)) and np.all(np.isfinite(y))
    assert np.all(x > -5.0) and np.all(x < 10.0), \
        f'x out of bounds: [{x.min()}, {x.max()}]'
    assert np.all(y > -6.0) and np.all(y < 6.0), \
        f'y out of bounds: [{y.min()}, {y.max()}]'


def test_trajectory_varying_in_time(result_100hz):
    """At least one coil moves over time (the synthetic tract has motion)."""
    var = result_100hz.data.var(axis=0)   # (n_coils, 2)
    # At least one coil has > 1e-4 cm^2 variance in x or y
    assert var.max() > 1e-4


def test_duration_field_consistent(result_100hz):
    assert result_100hz.duration_s == pytest.approx(1.0, abs=1e-3)
    assert result_100hz.n_frames == result_100hz.duration_s * \
        result_100hz.sample_rate


# --------------------------------------------------------------------------- #
# 5. CLI integration                                                          #
# --------------------------------------------------------------------------- #

def test_cli_tract_to_ema_help():
    """The tract-to-ema subcommand is registered and has a help text."""
    import subprocess
    repo = Path(__file__).resolve().parent.parent
    # Run with -h to confirm the parser accepts it
    r = subprocess.run(
        [sys.executable, '-m', 'vtl_synth.cli.main', 'tract-to-ema', '-h'],
        cwd=str(repo), capture_output=True, text=True, timeout=10)
    # The CLI may not be importable (vocaltractlab-cython missing), but
    # argparse -h should at least show the subcommand
    assert r.returncode in (0, 1, 2)
    assert ('tract-to-ema' in (r.stdout + r.stderr)
            or 'usage' in (r.stdout + r.stderr).lower())


# --------------------------------------------------------------------------- #
# 6. Contour segmentation into anatomical chains                              #
# --------------------------------------------------------------------------- #

def _fake_tongue_outline_with_base(apex_up: bool = True):
    """Tongue contour WITH a sublingual base behind a vertical gutter.

    The surface goes root -> apex like :func:`_fake_tongue_outline`,
    then turns under the rim and drops almost vertically to the
    base/jaw floor — reproducing the V-shaped gutter of the real
    ``get_outlines`` tongue contour (37 pts).
    """
    if apex_up:
        x = np.linspace(1.0, 6.0, 30)
        y = 1.0 + 0.3 * (6.0 - x)
        surface = np.column_stack([x, y])
        rim = np.array([[5.85, 0.65], [5.70, 0.35]])
        base = np.array([[5.70, -2.0], [6.10, -2.0]])
    else:
        # apex-down posture: a GRADUAL front face (0.3-0.5 cm steps)
        # slopes below the dorsum plane before reaching the gutter
        x = np.linspace(1.0, 4.8, 24)
        y = 1.0 + 0.3 * (4.8 - x)
        surface = np.column_stack([x, y])
        fx = np.linspace(4.95, 5.85, 5)
        fy = np.interp(fx, [4.8, 5.85], [0.7, -1.3])
        rim = np.column_stack([fx, fy])
        base = np.array([[5.85, -2.6], [6.20, -2.6]])
    return np.vstack([surface, rim, base])


def _fake_upper_outline_with_teeth():
    """Upper contour ending with an incisor zigzag then the lip."""
    x = np.linspace(0.5, 5.0, 18)
    y = 2.5 - 0.2 * x
    palate = np.column_stack([x, y])
    teeth = np.array([[5.5, 0.0], [5.0, 0.0], [5.5, 0.0]])
    lip = np.array([[5.9, -0.15], [6.4, -0.35], [6.8, -0.30]])
    return np.vstack([palate, teeth, lip])


def _fake_lower_outline_with_teeth():
    """Lower contour ending with an incisor zigzag then the lip."""
    x = np.linspace(0.5, 4.9, 16)
    y = -2.0 + 0.1 * x
    floor = np.column_stack([x, y])
    teeth = np.array([[5.4, -1.4], [4.9, -1.6], [5.45, -1.85]])
    lip = np.array([[5.8, -1.9], [6.3, -1.75], [6.7, -1.55]])
    return np.vstack([floor, teeth, lip])


def test_segment_tongue_two_chains_apex_up():
    pts = _fake_tongue_outline_with_base(apex_up=True)
    chains = _segment_contour(pts, 'tongue')
    assert 'surface' in chains and 'base' in chains
    surf, base = pts[chains['surface']], pts[chains['base']]
    # the surface keeps the apex (max x on the surface layer)
    assert surf[:, 0].max() == pytest.approx(6.0, abs=0.05)
    # the base sits well below the surface
    assert base[:, 1].max() < surf[:, 1].min() - 1.0
    # the gutter step is the boundary: last surface point is the rim
    assert len(chains['base']) == 2


def test_segment_tongue_two_chains_apex_down():
    """Apex BELOW the dorsum plane: the y-threshold would fail, the
    gutter rule must not."""
    pts = _fake_tongue_outline_with_base(apex_up=False)
    chains = _segment_contour(pts, 'tongue')
    surf, base = pts[chains['surface']], pts[chains['base']]
    # the base (jaw floor) must be separated from the surface
    assert base[:, 1].max() < surf[:, 1].min() - 1.0
    # the surface keeps the whole front face down to the gutter
    assert surf[:, 0].max() == pytest.approx(5.85, abs=0.05)


def test_segment_tongue_no_gutter_single_chain():
    """Smooth contour without gutter: everything is surface."""
    chains = _segment_contour(_fake_tongue_outline(), 'tongue')
    assert list(chains.keys()) == ['surface']
    assert len(chains['surface']) == 30


def test_segment_upper_lower_isolate_lip_from_teeth():
    up = _segment_contour(_fake_upper_outline_with_teeth(), 'upper')
    assert 'anterior' in up
    lo = _segment_contour(_fake_lower_outline_with_teeth(), 'lower')
    assert 'anterior' in lo


def test_segment_outlines_keys():
    outlines = {
        'tongue': _fake_tongue_outline_with_base(),
        'upper': _fake_upper_outline_with_teeth(),
        'lower': _fake_lower_outline_with_teeth(),
    }
    chains = _segment_outlines(outlines)
    for key in ('tongue.surface', 'tongue.base',
                'upper.anterior', 'lower.anterior'):
        assert key in chains, key
        ch = chains[key]
        assert len(ch.pts) >= 1
        # arc coordinates are increasing along the chain
        assert np.all(np.diff(ch.s) > 0)


def test_landmarks_tongue_tip_never_on_base_layer():
    """Regression: with a base point MORE anterior than the apex, the
    tongue tip must still be picked on the mucosal surface (layer
    confusion of the pre-tracking per-frame argmax)."""
    outlines = {'tongue': _fake_tongue_outline_with_base(apex_up=True)}
    # make the base sneak forward of the apex (real contours do this
    # when the apex is raised: jaw-side vertices reach further +x)
    outlines['tongue'][-1, 0] = 6.35   # base tip beyond the 6.0 apex
    lm = _identify_landmarks_from_outlines(outlines)
    x_t1, y_t1 = lm['T1']
    assert x_t1 < 6.2          # on the surface apex, not the base tip
    assert y_t1 > 0.5          # mucosal top, not the jaw floor


# --------------------------------------------------------------------------- #
# 7. Material-point tracking                                                  #
# --------------------------------------------------------------------------- #

def _outline_seq_translation(n=50, dx=0.02, dy=0.005, base=None):
    """A contour translating smoothly (like an articulator gesture)."""
    if base is None:
        base = _fake_tongue_outline_with_base()
    seq = []
    for t in range(n):
        pts = base.copy()
        pts[:, 0] += dx * t
        pts[:, 1] += dy * t
        seq.append({'tongue': pts})
    return seq


def test_tracker_follows_smooth_translation_without_slide():
    """A glued coil follows the translating surface continuously and
    does not slide along it (arc coordinate constant)."""
    seq = _outline_seq_translation(n=50)
    tracker = _CoilTracker(['T1', 'T2'])
    pos0 = tracker.initialize(seq[0])
    s_start = dict(tracker.anchors['T1'].__dict__)['s']
    positions = [pos0['T1']]
    for outlines in seq[1:]:
        positions.append(tracker.update(outlines)['T1'])
    steps = [float(np.hypot(positions[i + 1][0] - positions[i][0],
                            positions[i + 1][1] - positions[i][1]))
             for i in range(len(positions) - 1)]
    # continuous: every step is bounded by the surface motion + ds
    assert max(steps) < 0.1
    # follows the tissue: total displacement ~ the translation
    total = np.hypot(positions[-1][0] - positions[0][0],
                     positions[-1][1] - positions[0][1])
    assert total == pytest.approx(49 * np.hypot(0.02, 0.005), abs=0.15)
    # no slide: the arc coordinate is preserved
    assert abs(tracker.anchors['T1'].s - s_start) < 0.05
    # no guardrail events
    stats = tracker.stats()
    assert stats['coils']['T1']['rejected_steps'] == 0
    assert stats['coils']['T1']['held_frames'] == 0


def test_tracker_speed_cap_on_contour_jump():
    """When the contour teleports (engine shape step), the output speed
    is capped and the coil catches up over the next frames."""
    seq = _outline_seq_translation(n=10, dx=0.01)
    # frame 5: instantaneous 0.4 cm reshaping jump
    for outlines in seq[5:]:
        outlines['tongue'] = outlines['tongue'].copy()
        outlines['tongue'][:, 1] -= 0.4
    tracker = _CoilTracker(['T1'])
    pos = [tracker.initialize(seq[0])['T1']]
    for outlines in seq[1:]:
        pos.append(tracker.update(outlines)['T1'])
    steps = [float(np.hypot(pos[i + 1][0] - pos[i][0],
                            pos[i + 1][1] - pos[i][1]))
             for i in range(len(pos) - 1)]
    cap = _CoilTracker.OUTPUT_SPEED_CAP_CM
    assert max(steps) <= cap + 1e-9, f'step exceeded cap: {max(steps)}'
    # the catch-up is flagged in the stats
    assert tracker.stats()['coils']['T1']['speed_capped_frames'] >= 1


def test_tracker_guardrail_hold_on_degenerate_contour():
    """A degenerate contour (chain vanished) holds the position."""
    seq = _outline_seq_translation(n=20)
    tracker = _CoilTracker(['T1'])
    tracker.initialize(seq[0])
    pos_before = tracker.anchors['T1'].pos
    degenerate = {'tongue': np.array([[1.0, 0.0], [6.0, 1.0]])}
    out = tracker.update(degenerate)
    assert out['T1'] == pos_before
    assert tracker.stats()['coils']['T1']['held_frames'] == 1


def test_tracker_reinit_after_lost_frames():
    """After REINIT_AFTER lost frames the coil re-initialises on the
    next healthy contour (anatomical heuristic)."""
    seq = _outline_seq_translation(n=5)
    tracker = _CoilTracker(['T1'])
    tracker.initialize(seq[0])
    degenerate = {'tongue': np.array([[1.0, 0.0], [6.0, 1.0]])}
    for _ in range(_CoilTracker.REINIT_AFTER + 1):
        tracker.update(degenerate)
    # a healthy contour arrives: the coil must be re-anchored
    out = tracker.update(seq[1])
    assert tracker.stats()['coils']['T1']['reinitialisations'] == 1
    lm = _identify_landmarks_from_outlines(seq[1])
    assert abs(out['T1'][0] - lm['T1'][0]) < 0.15


def test_tracker_layer_never_changes():
    """The coil stays on its chain: a translating/deforming base layer
    can never capture the tongue coil."""
    seq = _outline_seq_translation(n=30, dx=0.03)
    # the base tip sneaks slightly forward of the apex on every frame
    # (this is what happens on real raised-apex postures, where the
    # jaw-side vertices reach beyond the mucosal apex)
    for outlines in seq:
        outlines['tongue'] = outlines['tongue'].copy()
        outlines['tongue'][-1, 0] += 0.30
        outlines['tongue'][-2, 0] += 0.25
    tracker = _CoilTracker(['T1'])
    tracker.initialize(seq[0])
    for outlines in seq[1:]:
        pos = tracker.update(outlines)['T1']
        # T1 follows the surface translation, never the base tip
        assert pos[0] < 6.9
    assert tracker.anchors['T1'].chain == 'tongue.surface'


def test_extract_anchor_stats_populated_in_vtl_mode():
    """extract_from_array reports the tracking stats when the VTL
    wheel contours are available (skipped otherwise)."""
    ext = EmaExtractor(mode='vtl')
    if not ext._vtl_available:
        pytest.skip('vocaltractlab-cython not available')
    tract = _synthetic_tract(n_frames=30)
    result = ext.extract_from_array(tract, sr=400.0)
    if result.mode != 'vtl':
        pytest.skip('extraction fell back to approx')
    assert result.anchor_stats is not None
    assert 'T1' in result.anchor_stats['coils']
    assert ext.last_anchor_stats is result.anchor_stats


# --------------------------------------------------------------------------- #
# 8. Incisor-anchored JAW / LL / UL (S2 + S3b)                                #
# --------------------------------------------------------------------------- #

def _fake_lower_outline_m01():
    """Realistic M01-like lower outline: floor, incisor V, lip.

    Tail copied from the real M01 contours (tract 0): the incisor
    line's bottom extremum is the vertex at (5.48, -1.84), the lip
    tip at (6.24, -1.23).
    """
    pts = [
        (-0.05, -9.13), (-0.81, -7.25), (-0.80, -7.00), (-0.86, -5.66),
        (0.38, -4.84), (0.38, -4.84), (0.38, -4.84), (0.38, -4.84),
        (0.91, -3.20), (0.91, -3.20), (1.73, -3.24), (2.83, -3.30),
        (3.44, -3.23), (4.15, -2.97), (4.70, -2.10), (4.91, -1.81),
        (4.91, -1.81), (4.91, -1.81), (5.29, -1.40), (5.40, -1.41),
        (5.38, -1.83), (4.91, -1.81), (5.48, -1.84), (5.50, -1.30),
        (5.55, -1.12), (5.71, -1.06), (5.99, -1.11), (6.24, -1.23),
    ]
    return np.array(pts)


def _fake_upper_outline_m01():
    """Realistic M01-like upper outline: palate, teeth zigzag with the
    incisor tip at (5.70, 0.00), upper lip to the tip (6.54, -0.32)."""
    pts = [
        (-2.20, -9.13), (-1.63, -7.25), (-3.60, -7.00), (-3.40, -5.66),
        (-3.28, -4.84), (-3.11, -3.69), (-2.93, -2.55), (-2.76, -1.40),
        (-2.46, 0.60), (-1.65, 0.60), (-1.50, 0.95), (-1.10, 1.20),
        (-0.60, 1.25), (0.00, 1.30), (0.05, 1.30), (0.93, 1.38),
        (1.85, 1.45), (3.02, 1.68), (3.60, 1.50), (4.30, 0.85),
        (4.90, 0.14), (5.10, 0.00), (5.10, 0.00), (5.10, 0.00),
        (5.45, -0.49), (5.57, -0.49), (5.57, 0.00), (5.10, 0.00),
        (5.70, 0.00), (5.72, -0.34), (5.80, -0.46), (6.01, -0.49),
        (6.29, -0.45), (6.54, -0.32),
    ]
    return np.array(pts)


def test_jaw_anchored_on_incisor_bottom():
    """S2: JAW sits on the bottom extremum of the incisor vertical
    line — NOT on the lip tip (the v2.0 anatomical error)."""
    outlines = {'lower': _fake_lower_outline_m01()}
    lm = _identify_landmarks_from_outlines(outlines)
    x_jaw, y_jaw = lm['JAW']
    assert abs(x_jaw - 5.48) < 0.1
    assert abs(y_jaw - (-1.84)) < 0.1
    # clearly below and behind the lip tip
    assert y_jaw < -1.6


def test_ll_referenced_to_incisor():
    """S3b/v3: LL sits at a fixed FRACTION (0.65) of the lip arc from
    the incisor bottom towards the lip tip — on the outer face /
    vermillion, so the initial point moves with the lip gestures (a
    constant arc distance to the incisor made LL a rigid twin of JAW,
    blind to LP/LD)."""
    outlines = {'lower': _fake_lower_outline_m01()}
    lm = _identify_landmarks_from_outlines(outlines)
    x_ll, y_ll = lm['LL']
    # mid outer face: between the lip corner (5.71, -1.06) and the
    # tip (6.24, -1.23), past the gum-side 0.6 cm zone
    assert 5.65 < x_ll < 5.95
    assert -1.35 < y_ll < -0.95
    # above JAW (the incisor bottom), unlike the v2.0 inverted look
    assert y_ll > lm['JAW'][1] + 0.3


def test_ul_referenced_to_upper_incisor():
    """S3b: UL is on the upper lip ~0.5 cm of arc from the upper
    incisor tip."""
    outlines = {'upper': _fake_upper_outline_m01()}
    lm = _identify_landmarks_from_outlines(outlines)
    x_ul, y_ul = lm['UL']
    # on the upper-lip wall below the incisor tip (5.70, 0.00)
    assert 5.70 < x_ul < 6.05
    assert -0.55 < y_ul < -0.15


def test_jaw_insensitive_to_lip_protrusion():
    """Protruding the lip (LP) slides the lip vertices forward while
    the incisor line stays put: JAW must not move."""
    base = _fake_lower_outline_m01()
    moved = base.copy()
    moved[23:, 0] += 0.8          # lip vertices slide +0.8 cm
    lm0 = _identify_landmarks_from_outlines({'lower': base})
    lm1 = _identify_landmarks_from_outlines({'lower': moved})
    assert abs(lm0['JAW'][0] - lm1['JAW'][0]) < 0.05
    assert abs(lm0['JAW'][1] - lm1['JAW'][1]) < 0.05


def test_incisor_fallback_on_smooth_contour():
    """Without a detectable incisor extremum (smooth synthetic lip,
    no teeth), the placement falls back to the tip-referenced
    heuristic instead of failing."""
    outlines = {'lower': _fake_lower_outline()}   # monotone fake
    lm = _identify_landmarks_from_outlines(outlines)
    assert 'JAW' in lm and 'LL' in lm
    x_tip = _fake_lower_outline()[:, 0].max()
    assert abs(lm['JAW'][0] - x_tip) < 0.2


def test_tracked_jaw_stays_glued_to_incisor():
    """Full tracking: with the incisor V fixed and the lip sliding,
    the TRACKED JAW position stays on the incisor bottom."""
    base = _fake_lower_outline_m01()
    seq = []
    for t in range(20):
        pts = base.copy()
        pts[23:, 0] += 0.04 * t   # slow lip protrusion
        seq.append({'lower': pts})
    tracker = _CoilTracker(['JAW'])
    tracker.initialize(seq[0])
    for outlines in seq[1:]:
        pos = tracker.update(outlines)['JAW']
        assert abs(pos[0] - 5.48) < 0.1
        assert abs(pos[1] - (-1.84)) < 0.1


def test_overlay_positions_come_from_the_tracker():
    """S1: the video overlay draws EXACTLY the tracker trajectories
    (single source of truth) — no per-frame landmark re-selection."""
    import vtl_synth.video.ema_overlay  # noqa: F401  (import check)
    from vtl_synth.video.ema_overlay import tracked_coil_positions
    ext = EmaExtractor(mode='vtl')
    if not ext._vtl_available:
        pytest.skip('vocaltractlab-cython not available')
    tract = _synthetic_tract(n_frames=40)
    frame_indices = [0, 4, 8, 20, 39]
    positions = tracked_coil_positions(tract, 400.0,
                                       list(EMA_COILS_DEFAULT),
                                       frame_indices)
    ref = ext.extract_from_array(tract, sr=400.0)
    for pos, f in zip(positions, frame_indices):
        for c, k in ((c, ref.coils.index(c)) for c in EMA_COILS_DEFAULT):
            assert pos[c] == pytest.approx(
                (ref.data[f, k, 0], ref.data[f, k, 1]), abs=1e-9)


# --------------------------------------------------------------------------- #
# 9. v3 anchored memories (incisor / lip)                                     #
# --------------------------------------------------------------------------- #

def _protruded_lower_outline_m01():
    """M01-like outline with a protruded, ROUNDED lower lip: the bulge
    exposes a steep but SHORT wall (0.35 cm rise) anterior to the tall
    incisor line (~1 cm rise) — the "bonjour" JD3 contamination case
    where the v2.2 most-anterior-wall rule jumped onto the lip."""
    pts = _fake_lower_outline_m01().tolist()
    tail = [
        (5.48, -1.84),                    # incisor bottom: TALL wall
        (5.50, -1.30),
        (5.62, -1.18),
        (6.30, -1.20),                    # lip bulge bottom: steep
        (6.38, -0.85),                    #   SHORT rise (0.35 cm)
        (6.55, -1.00),
        (7.00, -1.10),                    # protruded tip
    ]
    return np.array(pts[:22] + tail)


def test_incisor_detector_rejects_lip_bulge():
    """v3 tallness filter: a steep-but-short lip bulge more anterior
    than the incisor line must NOT capture the detector."""
    outlines = {'lower': _protruded_lower_outline_m01()}
    lm = _identify_landmarks_from_outlines(outlines)
    x_jaw, y_jaw = lm['JAW']
    assert abs(x_jaw - 5.48) < 0.1          # the incisor bottom
    assert abs(y_jaw - (-1.84)) < 0.1
    assert x_jaw < 6.0                      # NOT on the bulge (6.30)


def test_sv_gate_rejects_detector_teleport(monkeypatch):
    """The incisor reference s_V is temporally gated: a detection
    proposing a jump > SV_GATE_CM is held off (the true incisor bottom
    never teleports; jumps are detector flips)."""
    from vtl_synth.core import ema as _em
    tr = _CoilTracker(['JAW'])
    tr.initialize({'lower': _fake_lower_outline_m01()})
    sv0 = tr._incisor_s['lower.full']
    chains = _em._segment_outlines({'lower': _fake_lower_outline_m01()})
    ch = chains['lower.full']
    # vertex far away along the chain (towards the outline end)
    far_idx = int(np.argmin(np.abs(ch.s - (sv0 + 2.0))))
    monkeypatch.setattr(_em, '_incisor_extremum',
                        lambda *a, **k: far_idx)
    tr._chain_refs(chains)
    assert tr.sv_gated.get('lower.full', 0) == 1
    assert tr._incisor_s['lower.full'] == pytest.approx(sv0, abs=1e-9)


def test_lip_anchor_follows_protrusion_jaw_stays():
    """v3 'lip' anchored memory: when the lip slides forward (LP
    protrusion) the LL coil follows it while JAW stays glued to the
    incisor; returning the anatomy returns both coils (no ratchet,
    the setpoint memory has zero net drift by construction)."""
    tr = _CoilTracker(['LL', 'JAW'])
    base = _fake_lower_outline_m01()
    pos0 = tr.initialize({'lower': base})
    ll0, jw0 = pos0['LL'], pos0['JAW']
    # progressive protrusion: lip vertices (>= index 23) slide forward
    seq = []
    for k in range(1, 11):
        m = base.copy()
        m[23:, 0] += 0.09 * k
        seq.append(m)
    for m in seq:
        pos = tr.update({'lower': m})
    ll1, jw1 = pos['LL'], pos['JAW']
    assert ll1[0] - ll0[0] > 0.25          # LL follows the lip
    assert abs(jw1[0] - jw0[0]) < 0.05     # JAW rigid on the incisor
    assert abs(jw1[1] - jw0[1]) < 0.05
    # back to rest through the reverse sequence (the 0.14 cm/frame
    # speed cap forbids a one-frame return), both coils come back and
    # the lip setpoint memory has zero net drift by construction
    for m in reversed(seq):
        pos = tr.update({'lower': m})
    pos = tr.update({'lower': base})
    assert abs(pos['LL'][0] - ll0[0]) < 0.15
    assert abs(pos['JAW'][0] - jw0[0]) < 0.05
    assert tr.anchors['LL'].s == pytest.approx(
        tr.anchors['LL'].s_start, abs=1e-9)


def test_wheel_sensitivity_jaw_vs_lip():
    """v3 (wheel, JD3 ranges: JA is NEGATIVE-open, Maeda convention):
    under a pure LP ramp LL follows the lip tip and JAW does not move;
    under a pure HX ramp neither moves (the v2.2 root-memory failure
    made both ride the hyoid)."""
    ext = EmaExtractor(mode='vtl')
    if not ext._vtl_available:
        pytest.skip('vocaltractlab-cython not available')
    P = {n: i for i, n in enumerate(TRACT_PARAM_NAMES)}
    base = _neutral_tract_state()
    base[P['JA']] = -2.5    # realistic open-jaw posture for the wheel

    def ramp(param, delta, n=81):
        s = np.tile(base, (n, 1))
        s[:, P[param]] += np.linspace(0.0, delta, n)
        return s

    def pos_end(tr):
        r = ext.extract_from_array(tr, sr=400.0)
        if r.mode != 'vtl':
            pytest.skip('extraction fell back to approx')
        return {c: (r.data[-1, k, 0], r.data[-1, k, 1])
                for k, c in enumerate(r.coils)}, r

    p_lp, _ = pos_end(ramp('LP', 1.0))
    p_hx, _ = pos_end(ramp('HX', 0.6))
    p0 = ext.extract_from_array(np.tile(base, (2, 1)), sr=400.0)
    q0 = {c: (p0.data[-1, k, 0], p0.data[-1, k, 1])
          for k, c in enumerate(p0.coils)}
    d_ll_lp = np.hypot(*(np.array(p_lp['LL']) - np.array(q0['LL'])))
    d_jaw_lp = np.hypot(*(np.array(p_lp['JAW']) - np.array(q0['JAW'])))
    d_ll_hx = np.hypot(*(np.array(p_hx['LL']) - np.array(q0['LL'])))
    d_jaw_hx = np.hypot(*(np.array(p_hx['JAW']) - np.array(q0['JAW'])))
    assert d_ll_lp > 0.25                  # LL follows protrusion
    assert d_jaw_lp < 0.10                 # JAW ignores the lip
    assert d_ll_hx < 0.10                  # HX immunity (v2.2 failure)
    assert d_jaw_hx < 0.10


def test_jaw_pinned_to_incisor_corner():
    """v3.1: the JAW coil is vertically pinned to the incisor corner
    (fixed dy0) — it cannot slide ALONG the (vertical) incisor line
    when the arc reference drifts; a jaw opening moves it WITH the
    corner, a lip protrusion leaves it in place."""
    base = _fake_lower_outline_m01()
    tr = _CoilTracker(['JAW'])
    pos0 = tr.initialize({'lower': base})
    # jaw opening: the incisor zone (vertices 18-22) drops by 0.3 cm
    opened = base.copy()
    opened[18:23, 1] -= 0.3
    pos = pos0
    for _ in range(4):                      # cap 0.14 cm/frame catch-up
        pos = tr.update({'lower': opened})
    assert pos['JAW'][1] < pos0['JAW'][1] - 0.2     # follows the corner
    for _ in range(4):
        pos = tr.update({'lower': base})
    assert abs(pos['JAW'][1] - pos0['JAW'][1]) < 0.1  # and comes back
    # lip protrusion alone: JAW vertical position unchanged
    moved = base.copy()
    moved[23:, 0] += 0.8
    for _ in range(2):
        pos = tr.update({'lower': moved})
    assert abs(pos['JAW'][1] - pos0['JAW'][1]) < 0.05


def test_ul_anchored_lip_fraction():
    """v3.1: UL uses the same anchored fixed-fraction setpoint as LL
    (referenced to the upper-incisor tip) — no absolute tip-distance
    ratchet: protruding the upper lip moves UL with it and returning
    the anatomy returns UL (zero net drift)."""
    upper = _fake_upper_outline_m01()
    tr = _CoilTracker(['UL'])
    pos0 = tr.initialize({'upper': upper})
    seq = []
    for k in range(1, 8):                   # progressive protrusion
        m = upper.copy()
        m[29:, 0] += 0.09 * k               # lip vertices slide forward
        seq.append(m)
    pos = pos0
    for m in seq:
        pos = tr.update({'upper': m})
    assert pos['UL'][0] - pos0['UL'][0] > 0.2       # follows the lip
    for m in reversed(seq):
        pos = tr.update({'upper': m})
    assert abs(pos['UL'][0] - pos0['UL'][0]) < 0.15  # zero ratchet
    assert tr.anchors['UL'].s == pytest.approx(
        tr.anchors['UL'].s_start, abs=1e-9)


def test_lip_memory_falls_back_when_corner_sheds():
    """v3.2: peak protrusion can shed the teeth from the anterior
    chain (elongated lip -> big inter-vertex steps). The 'lip' memory
    must then anchor to the lip tip instead of a stale-fraction
    mapping — no overshoot-and-yank of the coil."""
    upper = _fake_upper_outline_m01()
    tr = _CoilTracker(['UL'])
    pos0 = tr.initialize({'upper': upper})
    # shed chain: tooth corner removed, lip bridged to 3 vertices
    shed = np.array([upper[29], upper[31], upper[33]])
    pos = tr.update({'upper': shed})
    assert tr._corner_ok.get('upper.anterior') is False
    # the tip (6.54, -0.32) barely moved -> UL must stay close
    assert abs(pos['UL'][0] - pos0['UL'][0]) < 0.3
    assert tr.lip_fallback >= 1
    # corner back -> fraction memory resumes
    pos = tr.update({'upper': upper})
    assert tr._corner_ok.get('upper.anterior') is True


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
