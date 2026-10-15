"""Feature versions (docs/FEATURES.md): the rich 136-value frame, v1 / v2, mirror, canonical hand, Auto."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from trainer import features as F
from trainer import landmarks as L

DOC = Path(__file__).resolve().parent.parent / "docs" / "FEATURES.md"


def hand(label, seed, score=0.9, shift=(0.0, 0.0)):
    rng = np.random.default_rng(seed)
    lm = rng.uniform(0.3, 0.6, (21, 3)).astype(np.float32)
    lm[:, 0] += shift[0]
    lm[:, 1] += shift[1]
    lm[:, 2] = rng.uniform(-0.05, 0.05, 21)
    lm[0, 2] = 0.0
    return L.Hand(label, score, lm)


def rich_window(T=32, left=True, right=True, seed=0, move_left=0.0, move_right=0.0):
    """T rich frames; each present hand drifts along x by move_* per frame (in normalized image units)."""
    frames = []
    for t in range(T):
        hs = []
        if left:
            hs.append(hand("Left", seed, shift=(move_left * t, 0.0)))
        if right:
            hs.append(hand("Right", seed + 1, shift=(move_right * t, 0.01 * t)))
        frames.append(F.frame_vector_rich(hs, 1280, 720)[0])
    return np.stack(frames)


# --- rich frame -----------------------------------------------------------------------------
def test_rich_frame_extends_v1_exactly():
    hs = [hand("Left", 1), hand("Right", 2), hand("Right", 3, score=0.5)]      # duplicate Right: lower score dropped
    v1, dup1 = L.frame_vector(hs, 1280, 720)
    rich, dup2 = F.frame_vector_rich(hs, 1280, 720)
    assert rich.shape == (F.RICH_DIM,) == (136,) and rich.dtype == np.float32
    np.testing.assert_array_equal(rich[:128], v1)
    assert dup1 and dup2


def test_rich_frame_wrist_and_scale():
    h = hand("Right", 4)
    rich, _ = F.frame_vector_rich([h], 1280, 720)
    a = 1280 / 720
    p = h.landmarks.astype(np.float64) * [a, 1, a]
    np.testing.assert_allclose(rich[F.R_WRIST], p[0], rtol=1e-6)
    np.testing.assert_allclose(rich[F.R_SCALE], np.linalg.norm(p[9] - p[0]), rtol=1e-6)
    assert not rich[F.L_WRIST].any() and rich[F.L_SCALE] == 0          # absent Left hand stays zero


# --- v1 / v2 --------------------------------------------------------------------------------
def test_v1_is_the_first_128_values():
    r = rich_window()
    np.testing.assert_array_equal(F.derive(r, 1), r[:, :128])
    assert F.feature_dim(1) == 128 and F.feature_dim(2) == 137


def test_v2_values_by_hand():
    r = rich_window(move_left=0.01, move_right=-0.02)
    v2 = F.derive(r, 2)
    assert v2.shape == (32, 137) and v2.dtype == np.float32
    np.testing.assert_array_equal(v2[:, :128], r[:, :128])
    for wr, sc, off in ((F.L_WRIST, F.L_SCALE, F.V2_LEFT), (F.R_WRIST, F.R_SCALE, F.V2_RIGHT)):
        s = np.median(r[:, sc])
        np.testing.assert_allclose(v2[:, off], (r[:, wr] - r[0, wr]) / s, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(v2[0, off], 0.0)
    s_both = (np.median(r[:, F.L_SCALE]) + np.median(r[:, F.R_SCALE])) / 2
    np.testing.assert_allclose(v2[:, F.V2_BOTH], (r[:, F.R_WRIST] - r[:, F.L_WRIST]) / s_both, rtol=1e-5, atol=1e-6)
    a = 1280 / 720                                    # left wrist moved 0.01 * a per frame in aspect-corrected x
    np.testing.assert_allclose(v2[31, F.V2_LEFT][0], 31 * 0.01 * a / np.median(r[:, F.L_SCALE]), rtol=1e-4)


def test_v2_starts_at_first_present_frame_and_absent_stays_zero():
    r = rich_window(right=False, move_left=0.01)
    r[:5, :64] = 0.0                               # Left absent in the first 5 frames
    r[:5, F.L_WRIST] = 0.0
    r[:5, F.L_SCALE] = 0.0
    v2 = F.derive(r, 2)
    assert not v2[:5, F.V2_LEFT].any()
    np.testing.assert_allclose(v2[5, F.V2_LEFT], 0.0)
    assert v2[6, F.V2_LEFT][0] > 0
    assert not v2[:, F.V2_RIGHT].any() and not v2[:, F.V2_BOTH].any()   # one hand: no both-hands vector


def test_v2_no_hands_is_all_zero_extras():
    r = np.zeros((32, F.RICH_DIM), np.float32)
    assert not F.derive(r, 2).any()


# --- mirror ---------------------------------------------------------------------------------
@pytest.mark.parametrize("version", [None, 1, 2])
def test_mirror_twice_is_identity(version):
    r = rich_window(move_left=0.01, move_right=0.02)
    x = r if version is None else F.derive(r, version)
    np.testing.assert_allclose(F.mirror(F.mirror(x)), x, atol=1e-6)


def test_mirror_flips_x_and_swaps_hands():
    r = rich_window(right=False)
    m = F.mirror(r)
    assert not m[:, :64].any()                     # the Left hand moved to the Right slot
    assert (m[:, L.RIGHT_FLAG] == 1).all()
    lh = r[:, :63].reshape(32, 21, 3)
    rh = m[:, 64:127].reshape(32, 21, 3)
    np.testing.assert_allclose(rh[..., 0], -lh[..., 0])
    np.testing.assert_allclose(rh[..., 1:], lh[..., 1:])
    np.testing.assert_allclose(m[:, F.R_WRIST][:, 0], -r[:, F.L_WRIST][:, 0])
    np.testing.assert_allclose(m[:, F.R_SCALE], r[:, F.L_SCALE])
    assert not m[:, F.L_WRIST].any() and not m[:, F.L_SCALE].any()


def test_mirror_commutes_with_v2():
    r = rich_window(move_left=0.01, move_right=-0.015)
    np.testing.assert_allclose(F.derive(F.mirror(r), 2), F.mirror(F.derive(r, 2)), atol=1e-5)


def test_mirror_both_hands_vector_rule():
    v2 = F.derive(rich_window(move_left=0.01), 2)
    m = F.mirror(v2)
    d, md = v2[:, F.V2_BOTH], m[:, F.V2_BOTH]
    np.testing.assert_allclose(md, d * [1, -1, -1], atol=1e-6)   # new R-L = (x, -y, -z) of the old one


def test_mirror_keeps_absent_hand_zero():
    r = rich_window(left=False)
    for x in (r, F.derive(r, 1), F.derive(r, 2)):
        m = F.mirror(x)
        assert not m[:, 64:128].any()


# --- canonical hand + Auto -------------------------------------------------------------------
def test_canonical_mirrors_only_left():
    r = rich_window(move_left=0.01)
    np.testing.assert_array_equal(F.canonical(r, "right"), r)
    np.testing.assert_allclose(F.canonical(r, "left"), F.mirror(r))
    with pytest.raises(ValueError):
        F.canonical(r, "auto")


@pytest.mark.parametrize("left,right,ml,mr,expected", [
    (True, False, 0.0, 0.0, "left"),          # one hand labelled Left -> left-handed
    (False, True, 0.0, 0.0, "right"),         # one hand labelled Right -> right-handed
    (True, True, 0.02, 0.0, "left"),          # two hands, the left one moves -> left-handed
    (True, True, 0.0, 0.02, "right"),         # two hands, the right one moves -> right-handed
    (False, False, 0.0, 0.0, "right"),        # no hands -> right (the default)
])
def test_auto_hand(left, right, ml, mr, expected):
    assert F.auto_hand(rich_window(left=left, right=right, move_left=ml, move_right=mr)) == expected


def test_auto_hand_mostly_one_hand_with_short_two_hand_overlap():
    r = rich_window(move_left=0.0, move_right=0.0)
    r[:24, 64:128] = 0.0                            # the Right hand only shows up in the last 8 frames
    r[:24, F.R_WRIST] = 0.0
    r[:24, F.R_SCALE] = 0.0
    assert F.auto_hand(r) == "left"


def test_auto_hand_of_a_mirrored_right_handed_window_is_left():
    r = rich_window(move_left=0.0, move_right=0.03)
    assert F.auto_hand(r) == "right"
    assert F.auto_hand(F.mirror(r)) == "left"


def test_resample_rich_keeps_extras_with_their_hand():
    r = rich_window(T=50, move_left=0.01)
    r[10:20, :64] = 0.0
    r[10:20, F.L_WRIST] = 0.0
    r[10:20, F.L_SCALE] = 0.0
    out = L.resample(r)
    assert out.shape == (32, F.RICH_DIM)
    absent = out[:, L.LEFT_FLAG] < 0.5
    assert absent.any()
    assert not out[absent][:, F.L_WRIST].any() and not out[absent][:, F.L_SCALE].any()
    np.testing.assert_allclose(out[:, :128], L.resample(r[:, :128]))


# --- the JavaScript reference in docs/FEATURES.md -------------------------------------------
def js_reference() -> str:
    text = DOC.read_text(encoding="utf-8")
    start = text.index("<!-- js-reference -->")
    block = text[start:].split("```js", 1)[1].split("```", 1)[0]
    return block


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_python_matches_the_js_reference(tmp_path):
    rng = np.random.default_rng(7)
    cases = []
    for k in range(6):
        r = rich_window(T=40, seed=k, left=k != 3, right=k != 4, move_left=0.01 * (k % 3), move_right=0.015 * (k % 2))
        r[rng.random(40) < 0.15, :64] = 0.0                    # some Left dropouts, with their extras zeroed too
        bad = r[:, L.LEFT_FLAG] < 0.5
        r[bad, 128:131] = 0.0
        r[bad, 134] = 0.0
        cases.append(r)
    hands = [[{"label": h.label, "score": h.score, "landmarks": h.landmarks.tolist()}
              for h in (hand("Left", 1), hand("Right", 2), hand("Right", 3, score=0.4))]]
    (tmp_path / "in.json").write_text(json.dumps({"cases": [c.tolist() for c in cases], "hands": hands}))
    script = js_reference() + """
const fs = require('fs');
const inp = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const out = {cases: inp.cases.map(c => {
  const s = resampleRich(c, 32);
  return {resampled: s, v2: toV2(s), mirrored: mirrorFeatures(toV2(s)), mirroredRich: mirrorFeatures(s), hand: autoHand(s)};
}), frames: inp.hands.map(h => frameVectorRich(h, 1280, 720))};
fs.writeFileSync(process.argv[3], JSON.stringify(out));
"""
    (tmp_path / "ref.js").write_text(script, encoding="utf-8")
    subprocess.run(["node", str(tmp_path / "ref.js"), str(tmp_path / "in.json"), str(tmp_path / "out.json")],
                   check=True, capture_output=True, timeout=60)
    out = json.loads((tmp_path / "out.json").read_text())
    for c, o in zip(cases, out["cases"]):
        s = L.resample(c)
        np.testing.assert_allclose(np.array(o["resampled"]), s, atol=1e-5)
        np.testing.assert_allclose(np.array(o["v2"]), F.derive(s, 2), atol=1e-5)
        np.testing.assert_allclose(np.array(o["mirrored"]), F.mirror(F.derive(s, 2)), atol=1e-5)
        np.testing.assert_allclose(np.array(o["mirroredRich"]), F.mirror(s), atol=1e-5)
        assert o["hand"] == F.auto_hand(s)
    hs = [L.Hand(h["label"], h["score"], np.array(h["landmarks"], np.float32)) for h in hands[0]]
    np.testing.assert_allclose(np.array(out["frames"][0]), F.frame_vector_rich(hs, 1280, 720)[0], atol=1e-5)
