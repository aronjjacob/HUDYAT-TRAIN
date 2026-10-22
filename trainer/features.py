"""The model's features, mirroring and the dominant hand (docs/FEATURES.md is the contract; tests pin it).

Extraction stores one RICH sample per clip, (32, 136) float32:

    0-127    the v1 frame of README section 6 (unchanged)
    128-130  Left wrist, raw:  (x * W/H, y, z * W/H) of landmark 0, before the wrist is subtracted
    131-133  Right wrist, raw
    134      Left hand size:  |landmark 9 - landmark 0| in the same coordinates (the 6.3 scale)
    135      Right hand size
    An absent hand's values are all zero.

From it, the model input is derived (`derive`). There is one feature version, v1 (128 values per frame): the
HUDYAT app's "hand-relative-v1" normalization, so a model trained here gets in the app exactly the numbers it was
trained on. Values 0-127 are divided 3D (README 6.3); the app divides by the 2D wrist -> landmark 9 length, so each
present hand is divided once more by the 2D length of its own (already 3D-normalized) landmark 9. A hand whose 2D
length is ~0 counts as absent, as in the app. (The app also stores the hands at other indices; the export reorders
the model's first layer for that, see trainer/app_export.py.)

Samples are stored AS RECORDED (README 6.1: left-handed signers are never flipped). The canonical
dominant hand is applied when a sample is used: `canonical(x, "left")` mirrors it into the right-handed form.
"""

from __future__ import annotations

import numpy as np

from .landmarks import (FRAME_DIM, HAND_DIM, LEFT_FLAG, LEFT_OFFSET, RIGHT_FLAG, RIGHT_OFFSET, SCALE_EPS, Hand,
                        frame_vector, pick_hands)

RICH_DIM = 136
L_WRIST, R_WRIST = slice(128, 131), slice(131, 134)
L_SCALE, R_SCALE = 134, 135

VERSIONS = (1,)
NORMALIZATION = "hand-relative-v1"                 # the name the HUDYAT app gives this normalization
HANDS = ("right", "left")


def feature_dim(version: int = 1) -> int:
    if int(version) not in VERSIONS:
        raise ValueError(f"unknown feature version {version}")
    return FRAME_DIM


# ----------------------------------------------------------------------------
# Rich frame
# ----------------------------------------------------------------------------
def wrist_and_size(lm: np.ndarray, width: int, height: int) -> tuple[np.ndarray, float]:
    """Raw wrist (aspect-corrected) and the wrist-MCP9 distance of one hand (21,3)."""
    p = np.asarray(lm, dtype=np.float64).reshape(21, 3).copy()
    a = width / height
    p[:, 0] *= a
    p[:, 2] *= a
    return p[0], float(np.sqrt(((p[9] - p[0]) ** 2).sum()))


def frame_vector_rich(hands: list[Hand], width: int, height: int) -> tuple[np.ndarray, bool]:
    """(136-vector, duplicate_label_happened): the v1 frame + raw wrist and size per hand."""
    v1, duplicate = frame_vector(hands, width, height)
    out = np.zeros(RICH_DIM, dtype=np.float32)
    out[:FRAME_DIM] = v1
    best, _ = pick_hands(hands)
    for label, wr, sc in (("Left", L_WRIST, L_SCALE), ("Right", R_WRIST, R_SCALE)):
        if label in best:
            w, s = wrist_and_size(best[label].landmarks, width, height)
            out[wr] = w
            out[sc] = s
    return out, duplicate


def photo_frame_rich(hand: Hand | None, width: int, height: int) -> np.ndarray:
    """A photo's frame: its hand always in the Right slot (mirrored if labelled Left), see landmarks.image_frame."""
    from .landmarks import image_frame
    out = np.zeros(RICH_DIM, dtype=np.float32)
    if hand is None:
        return out
    out[:FRAME_DIM] = image_frame([hand], width, height)
    w, s = wrist_and_size(hand.landmarks, width, height)
    if hand.label == "Left":
        w = w * [-1, 1, 1]
    out[R_WRIST] = w
    out[R_SCALE] = s
    return out


# ----------------------------------------------------------------------------
# Model input
# ----------------------------------------------------------------------------
def derive(x: np.ndarray, version: int = 1) -> np.ndarray:
    """Model input from rich samples: (T,136) -> (T,128), or (N,T,136) -> (N,T,128). The app's hand-relative-v1:
    every present hand's 63 values divided by the 2D length of its landmark 9 (wrist -> middle-finger MCP)."""
    feature_dim(version)
    x = np.asarray(x, dtype=np.float32)
    if x.shape[-1] != RICH_DIM:
        raise ValueError(f"expected rich samples with {RICH_DIM} values per frame, got {x.shape[-1]}")
    out = x[..., :FRAME_DIM].astype(np.float64)
    for off, flag in ((LEFT_OFFSET, LEFT_FLAG), (RIGHT_OFFSET, RIGHT_FLAG)):
        hand = out[..., off:off + HAND_DIM]
        k = np.hypot(hand[..., 27], hand[..., 28])                 # landmark 9's x and y
        present = (out[..., flag] > 0.5) & (k > SCALE_EPS)
        hand[...] = np.where(present[..., None], hand / np.where(present, k, 1.0)[..., None], 0.0)
        out[..., flag] = present
    return out.astype(np.float32)


# ----------------------------------------------------------------------------
# Mirror (works on both layouts: 128 or 136 values per frame; any leading shape)
# ----------------------------------------------------------------------------
_X_HAND = np.concatenate([np.arange(LEFT_OFFSET, LEFT_OFFSET + HAND_DIM, 3),
                          np.arange(RIGHT_OFFSET, RIGHT_OFFSET + HAND_DIM, 3)])
_SWAP_HANDS = np.r_[np.arange(64, 128), np.arange(0, 64)]


def mirror(x: np.ndarray) -> np.ndarray:
    """Left-right mirror image: x -> -x everywhere, then the Left and Right parts swap (flags too).

    The raw wrist positions (rich layout) are only ever used as differences, so negating x is the mirror image."""
    x = np.array(x, dtype=np.float32, copy=True)
    d = x.shape[-1]
    if d not in (FRAME_DIM, RICH_DIM):
        raise ValueError(f"unknown frame layout with {d} values")
    x[..., _X_HAND] *= -1
    order = np.arange(d)
    order[:FRAME_DIM] = _SWAP_HANDS
    if d == RICH_DIM:
        x[..., [128, 131]] *= -1
        order[128:131], order[131:134] = np.arange(131, 134), np.arange(128, 131)
        order[134], order[135] = 135, 134
    return x[..., order]


# ----------------------------------------------------------------------------
# Dominant hand
# ----------------------------------------------------------------------------
def canonical(x: np.ndarray, hand: str) -> np.ndarray:
    """The right-dominant form of a sample signed with `hand` ("right" / "left")."""
    if hand == "right":
        return x
    if hand == "left":
        return mirror(x)
    raise ValueError(f"hand must be 'right' or 'left', not {hand!r} (resolve 'auto' with auto_hand first)")


def _path(x: np.ndarray, present: np.ndarray, wrist: slice, size: int) -> float:
    pts = x[present, wrist].astype(np.float64)
    if len(pts) < 2:
        return 0.0
    s = float(np.median(x[present, size]))
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) / (s if s > SCALE_EPS else 1.0)


def auto_hand(x: np.ndarray) -> str:
    """Which hand signs, from one rich window (T,136): "right" or "left".

    Mostly one hand visible -> that hand (labelled Left -> "left"). Mostly two hands -> the hand whose wrist
    travels further (path length / hand size). No hands or a tie -> "right"."""
    x = np.asarray(x)
    lp, rp = x[:, LEFT_FLAG] > 0.5, x[:, RIGHT_FLAG] > 0.5
    anyh = lp | rp
    if not anyh.any():
        return "right"
    one = lp ^ rp
    if one.sum() * 2 > anyh.sum():
        return "left" if (one & lp).sum() > (one & rp).sum() else "right"
    return "left" if _path(x, lp, L_WRIST, L_SCALE) > _path(x, rp, R_WRIST, R_SCALE) else "right"


def resolve_hand(x: np.ndarray, hand: str) -> str:
    """"auto" -> auto_hand(x); "right" / "left" as given."""
    return auto_hand(x) if hand == "auto" else hand
