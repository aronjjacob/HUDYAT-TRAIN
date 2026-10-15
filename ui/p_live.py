"""Step 5: Live test with the webcam (a window on this computer), and the results of earlier live tests."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from trainer import live, recorder
from trainer.final import load_preprocess

from . import data_source, state
from .common import banner, job_button, job_monitor, note, page_header, pct, section, stats, table

TARGET_MS = 1000
HANDS = {"right": "Right", "left": "Left"}


def render(snap: state.Snapshot) -> None:
    page_header("Step 5", "Live test",
                "Opens a camera window that finds each sign by itself (hands up, sign, hands down) and shows the "
                "model's top 3 guesses. Test mode scores a tester on target signs and saves every attempt.")
    if not snap.ok:
        data_source.missing(snap)
        return
    if not snap.finals:
        banner("info", "No final model yet.", "Train one on step 4 (Final model). This step unlocks afterwards.")
        return
    s = snap.settings
    c1, c2 = st.columns(2)
    cat = state.pick_category(snap.finals, "live", label="Model", box=c1)
    pre = load_preprocess(snap.paths.model_dir(cat)) or {}
    labels = pre.get("labels") or []
    mode = c2.radio("Mode", ["free", "test"], horizontal=True, key="lv_mode",
                    format_func=lambda m: {"free": "Free (just show guesses)", "test": "Test (score a tester)"}[m])
    c1, c2, c3 = st.columns([2, 1.4, 1.6])
    tester = c1.text_input("Tester name", key="lv_tester", placeholder="e.g. T1 or a name")
    tester_hand = c2.radio("Tester's signing hand", list(HANDS), format_func=HANDS.get, horizontal=True,
                           key="lv_tester_hand", help="Saved with every attempt, so left-handed results can be "
                                                       "reported separately.")
    default_hand = s.get("default_hand") or "auto"
    hand = c3.radio("Hand setting in the window", ["auto", "same"], horizontal=True, key="lv_hand",
                    index=0 if default_hand == "auto" else 1,
                    format_func=lambda h: {"auto": "Auto (detect per sign)", "same": "Use the tester's hand"}[h],
                    help="Left-handed signing is mirrored into the right-handed form the model learned. Press H in "
                         "the window to change it.")
    if not pre.get("handedness", {}).get("canonical", True):
        note("This model was trained without the canonical hand, so the window shows signs as recorded.")
    args = ["--category", cat, "--mode", mode, "--tester-hand", tester_hand,
            "--hand", "auto" if hand == "auto" else tester_hand]
    reason = None
    if mode == "test":
        c1, c2 = st.columns([2, 1])
        target = c1.selectbox("First target sign", labels, key="lv_target",
                              help="In the window, N moves to the next sign and a click on the sign list picks one.")
        trials = c2.number_input("Trials", 1, 500, 25, key="lv_trials")
        if not tester.strip():
            reason = "Type the tester's name first."
        args += ["--tester", tester.strip(), "--target", target, "--trials", str(int(trials))]
    elif tester.strip():
        args += ["--tester", tester.strip()]
    rec = recorder.recorder_camera_settings(snap.data_dir)
    cam = s.get("camera") if s.get("camera") is not None else rec.get("camera", 0)
    be = s.get("backend") or rec.get("backend", "msmf")
    args += ["--camera", str(int(cam)), "--backend", be]
    job_button("live", "Start", args, reason, key="lv_start")
    thr = float(s.get("confidence_threshold", 0.7))
    note(f"A window opens on this computer (camera {cam}, change it in Settings). Keys: Space start / pause, N next "
         f"sign, H hand, M mode, Q quit; every key also has a button. An attempt is correct when the top guess is the "
         f"target with at least {thr:.0%} confidence; below that the window says “Not sure, try again”.")
    job_monitor("live")
    results(snap, cat)


def results(snap: state.Snapshot, cat: str) -> None:
    section("Live results", "Test mode attempts")
    df = live.read_attempts(snap.paths.live_tests / f"{cat}.csv")
    if df.empty:
        note(f"No Test-mode attempts for {cat} yet.")
        return
    acc = df["correct"].mean()
    rt = df["response_time_ms"].mean()
    within = (df["response_time_ms"] <= TARGET_MS).mean()
    stats([("Attempts", len(df), ""), ("Live accuracy", pct(acc), "ok" if acc >= 0.85 else "warn"),
           ("Mean response time", f"{rt:.0f} ms", "ok" if rt <= TARGET_MS else "err"),
           ("Within 1 second", pct(within, 0), ""), ("Testers", df["tester"].nunique(), "")])
    c1, c2 = st.columns([3, 2], gap="medium")
    with c1:
        rows, classes = [], {}
        for i, (t, g) in enumerate(df.groupby("target", sort=True)):
            m = g["response_time_ms"].mean()
            rows.append({"Sign": t, "Attempts": len(g), "Accuracy": pct(g["correct"].mean()),
                         "Mean response": f"{m:.0f} ms", "Most common guess": g["prediction"].mode().iat[0]})
            classes[(i, "Mean response")] = "ok" if m <= TARGET_MS else "err"
        table(pd.DataFrame(rows), numeric=["Attempts", "Accuracy", "Mean response"], classes=classes)
    with c2:
        rows = []
        for h, g in df.groupby(df["tester_hand"].replace("", "not recorded"), sort=True):
            rows.append({"Tester's hand": h.capitalize(), "Testers": g["tester"].nunique(), "Attempts": len(g),
                         "Accuracy": pct(g["correct"].mean())})
        table(pd.DataFrame(rows), numeric=["Testers", "Attempts", "Accuracy"])
        if not (df["tester_hand"] == "left").any():
            note("No left-handed testers yet. Mirrored clips only simulate them; real left-handed testers are "
                 "needed for the paper.")
