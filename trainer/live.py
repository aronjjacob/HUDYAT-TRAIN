"""Live sign window (README 6.6) and classification. Shared by the webcam and the --video path."""

from __future__ import annotations

import csv
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from . import settings as cfg
from .landmarks import window_and_sample

PRE_BUFFER_S = 0.1     # ring buffer before the first hand frame (matches the 0.1 s trim margin)
END_ABSENT_S = 0.2     # "hands disappeared" = no hand for this long (recommended in 6.6)
MAX_WINDOW_S = 3.0     # a window never lasts longer than this
LIVE_FIELDS = ["time", "tester", "tester_hand", "target", "prediction", "confidence", "correct", "response_time_ms",
               "model_run_id", "feature_version"]


def _round_half_up(x: float) -> int:
    return int(np.floor(x + 0.5))


@dataclass
class Window:
    frames: np.ndarray        # (T,128)
    counts: np.ndarray        # (T,) hands per frame
    fps: float
    reason: str               # "hands_gone" | "max_length" | "flush"


class LiveSegmenter:
    """Feed one frame at a time; returns a Window when one has ended, else None."""

    def __init__(self, fps: float) -> None:
        self.set_fps(fps)
        self.ring: deque = deque(maxlen=self.n_pre)
        self.active: list | None = None
        self.absent_frames = 0

    def set_fps(self, fps: float) -> None:
        self.fps = float(fps) if fps and fps > 0 else 30.0
        self.n_pre = max(1, _round_half_up(PRE_BUFFER_S * self.fps))
        self.n_end = max(1, _round_half_up(END_ABSENT_S * self.fps))
        self.n_max = max(1, _round_half_up(MAX_WINDOW_S * self.fps))

    @property
    def signing(self) -> bool:
        return self.active is not None

    def push(self, vector: np.ndarray, n_hands: int) -> Window | None:
        item = (np.asarray(vector, np.float32), int(n_hands))
        if self.active is None:
            if n_hands > 0:
                self.active = list(self.ring) + [item]
                self.ring.clear()
                self.absent_frames = 0
                return self._maybe_end_on_length()
            self.ring.append(item)
            return None
        self.active.append(item)
        self.absent_frames = 0 if n_hands > 0 else self.absent_frames + 1
        if self.absent_frames >= self.n_end:
            return self._finish("hands_gone")
        return self._maybe_end_on_length()

    def _maybe_end_on_length(self) -> Window | None:
        if self.active is not None and len(self.active) >= self.n_max:
            return self._finish("max_length")
        return None

    def flush(self) -> Window | None:
        return self._finish("flush") if self.active else None

    def _finish(self, reason: str) -> Window:
        frames = np.stack([f for f, _ in self.active])
        counts = np.array([c for _, c in self.active])
        self.active = None
        self.absent_frames = 0
        return Window(frames, counts, self.fps, reason)


class Classifier:
    """The final model of a category, used exactly as its preprocess.json says (the browser app does the same):
    rich frames -> sign window (6.4) -> 32 frames -> canonical hand (Right / Left / Auto) -> feature version."""

    def __init__(self, model_dir: Path, threshold: float = 0.70) -> None:
        import json

        from .dataset import PlainError
        model_dir = Path(model_dir)
        pre = model_dir / "preprocess.json"
        if not pre.exists():
            raise PlainError("This model was trained before v2 and has no preprocess.json.",
                             "Train the final model again on page 4, then start the live test.")
        import keras

        from .model import fast_predict
        from .train import load_labels
        self.pre = json.loads(pre.read_text(encoding="utf-8"))
        self.model = keras.models.load_model(model_dir / "model.keras")
        self.predict = fast_predict(self.model)                          # compiled + warmed up
        self.labels = load_labels(model_dir)
        self.threshold = threshold
        self.version = int(self.pre.get("feature_version", 1))
        self.canonical = bool(self.pre.get("handedness", {}).get("canonical", False))
        self.model_run_id = self.pre.get("model_run_id", "")
        keys = ("trim_margin_s", "trim_min_frames", "min_hand_detection_confidence", "min_hand_presence_confidence",
                "min_tracking_confidence")
        self.params = {k: self.pre[k] for k in keys} if all(k in self.pre for k in keys) else None

    def classify(self, window: Window, hand: str = "auto") -> dict:
        """hand: right / left / auto (the tester's hand setting). Returns the top 3 and the hand that was used."""
        from .features import canonical, derive, resolve_hand
        sample, start, end, hdr, _ = window_and_sample(window.frames, window.counts, window.fps, params=self.params)
        used = resolve_hand(sample, hand) if self.canonical else "right"
        x = canonical(sample, used) if self.canonical else sample
        prob = self.predict(derive(x, self.version)[None])[0]
        order = np.argsort(prob)[::-1][:3]
        top = [(self.labels[i], float(prob[i])) for i in order]
        return {"top3": top, "prediction": top[0][0], "confidence": top[0][1],
                "sure": top[0][1] >= self.threshold, "trim": (start, end), "n_frames": len(window.frames),
                "hand_detect_rate": hdr, "hand_used": used, "sample": sample}


def save_attempt(paths: cfg.Paths, category: str, tester: str, tester_hand: str, target: str, prediction: str,
                 confidence: float, correct: bool, response_ms: float, model_run_id: str = "",
                 feature_version: int | str = "") -> None:
    """Append one Test-mode attempt to work/live_tests/<category>.csv. An older file without the newer columns gets
    them added (old rows keep them blank)."""
    paths.live_tests.mkdir(parents=True, exist_ok=True)
    p = paths.live_tests / f"{category}.csv"
    if p.exists():
        with open(p, newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), [])
        if header != LIVE_FIELDS:
            old = read_attempts(p)
            old[LIVE_FIELDS].to_csv(p, index=False)
    new = not p.exists()
    with open(p, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LIVE_FIELDS)
        if new:
            w.writeheader()
        w.writerow({"time": datetime.now().isoformat(timespec="seconds"), "tester": tester, "tester_hand": tester_hand,
                    "target": target, "prediction": prediction, "confidence": f"{confidence:.4f}",
                    "correct": int(bool(correct)), "response_time_ms": f"{response_ms:.1f}",
                    "model_run_id": model_run_id, "feature_version": feature_version})


def read_attempts(path: Path):
    """The attempts of a live-test file (any version) with every LIVE_FIELDS column; empty if there is none."""
    import pandas as pd
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=LIVE_FIELDS)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for c in LIVE_FIELDS:
        if c not in df.columns:
            df[c] = ""
    df["correct"] = pd.to_numeric(df["correct"], errors="coerce").fillna(0).astype(int)
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")
    df["response_time_ms"] = pd.to_numeric(df["response_time_ms"], errors="coerce")
    df["tester_hand"] = df["tester_hand"].str.strip().str.lower()
    return df[LIVE_FIELDS + [c for c in df.columns if c not in LIVE_FIELDS]]


def is_correct(prediction: str, confidence: float, target: str, threshold: float = 0.70) -> bool:
    return prediction == target and confidence >= threshold


def now() -> float:
    return time.perf_counter()
