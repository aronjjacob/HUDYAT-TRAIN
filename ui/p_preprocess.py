"""Step 2: Preprocess: one button extracts the landmarks; results: trim, low detection, hands per signer."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from trainer import dataset as ds
from trainer import recorder
from trainer import settings as cfg
from trainer.landmarks import IMAGE_EXT

from . import data_source, state
from .common import banner, esc, job_button, job_monitor, note, page_header, pct, section, stats, table

PARAM_LABELS = {"trim_margin_s": "Trim margin", "trim_min_frames": "Minimum window",
                "min_hand_detection_confidence": "Detection confidence",
                "min_hand_presence_confidence": "Presence confidence", "min_tracking_confidence": "Tracking confidence"}


def render(snap: state.Snapshot) -> None:
    page_header("Step 2", "Preprocess",
                "Finds the hands in every kept clip (MediaPipe), cuts each clip to the part where the hands are "
                "visible and saves 32 frames of hand landmarks per clip. Only new clips are done.")
    if not snap.ok:
        data_source.missing(snap)
        return
    params = recorder.preprocess_params(snap.settings, snap.data_dir)
    n_kept = len(snap.kept)
    reason = None if n_kept else "Nothing to extract yet: no kept clips."
    job_button("extract", f"Extract landmarks ({snap.n_todo} clip{'s' if snap.n_todo != 1 else ''})", [],
               reason or (None if snap.n_todo else "Every clip is already extracted."), key="pp_extract")
    if snap.n_old:
        banner("info", f"{snap.n_old} clip(s) were extracted before v2 and are done again.",
               "v2 also stores where each wrist is, which the movement features (v2) and the hand detection need.")
    job_monitor("extract")
    with st.expander("More"):
        note("Re-extract all: do every clip again, e.g. after changing the Advanced settings below.")
        job_button("extract", "Re-extract all", ["--all"], reason, key="pp_extract_all", kind="secondary")
        static = [c for c in cfg.EXCLUDED_CATEGORIES if any(s.category == c for s in snap.signs)]
        if static:
            note("The static A–Y test set (alphabet_static_test) is only extracted when asked; no category model is "
                 "trained from it here.")
            job_button("extract", "Extract the static A–Y test set", ["--category", *static], reason,
                       key="pp_extract_static", kind="secondary")
    results(snap)
    advanced(snap, params)


def results(snap: state.Snapshot) -> None:
    idx = snap.index
    if idx.empty:
        return
    usable = ds.usable_samples(snap.paths, snap.data_dir, snap.settings)
    ok = usable[usable["status"] != ds.STATUS_FAILED].copy()
    for c in ("n_frames", "frames_kept", "trim_start", "trim_end"):
        ok[c] = pd.to_numeric(ok[c], errors="coerce")
    photos = not ok.empty and bool(ok["source_file"].str.lower().str.endswith(IMAGE_EXT).all())
    thr = float(snap.settings.get("min_hand_detect_rate", 0.8))
    n_low = int(usable["excluded_reason"].str.startswith("hand detection").sum())
    n_fail = int((usable["status"] == ds.STATUS_FAILED).sum())
    section("Results")
    if photos:
        n_none = int((ok["hand_detect_rate"] < 0.5).sum())
        stats([("Photos", len(usable), ""), ("Hand found", len(ok) - n_none, "ok"),
               ("No hand found", n_none, "warn" if n_none else ""), ("Failed", n_fail, "err" if n_fail else "")])
        note("Photos without a hand are left out. Every photo hand is stored as a right hand (left-hand photos are "
             "mirrored).")
    elif not ok.empty:
        win_s = (ok["frames_kept"] / pd.to_numeric(ok["fps"], errors="coerce")).mean()
        stats([("Extracted clips", len(ok), ""), ("Mean sign window", "—" if pd.isna(win_s) else f"{win_s:.2f} s", ""),
               ("Mean hand detection", f"{ok['hand_detect_rate'].mean():.0%}", ""),
               (f"Below {thr:.0%} detection", n_low, "warn" if n_low else "ok"), ("Failed", n_fail, "err" if n_fail else "")])
        st.html('<div class="sec" style="margin-top:14px">Trim <small>the sign window keeps the frames with a '
                'hand, plus 0.1 s on each side</small></div>')
        g = ok.groupby("category").agg(Clips=("file", "size"), clip=("n_frames", "mean"), win=("frames_kept", "mean"),
                                       det=("hand_detect_rate", "mean"), both=("both_hands_rate", "mean"))
        g = g.reset_index().rename(columns={"category": "Category"})
        num = lambda v: "—" if pd.isna(v) else int(round(v))  # noqa: E731
        share = lambda v: "—" if pd.isna(v) else f"{v:.0%}"  # noqa: E731
        g["Mean clip (frames)"] = g["clip"].map(num)
        g["Mean window (frames)"] = g["win"].map(num)
        g["Kept"] = (g["win"] / g["clip"]).map(share)
        g["Hand detection"] = g["det"].map(share)
        g["Both hands"] = g["both"].map(share)
        cols = ["Category", "Clips", "Mean clip (frames)", "Mean window (frames)", "Kept", "Hand detection", "Both hands"]
        table(g[cols], numeric=cols[1:])

    low = usable[usable["excluded_reason"].str.startswith("hand detection") | (usable["status"] == ds.STATUS_FAILED)]
    st.html('<div class="sec" style="margin-top:14px">Low detection <small>left out of the tests and models '
            '(never the none class)</small></div>')
    if low.empty:
        note(f"None: every clip has at least {thr:.0%} hand detection inside its sign window.")
    else:
        show = low[["category", "sign_id", "signer", "take", "hand_detect_rate", "status"]].copy()
        show["hand_detect_rate"] = show["hand_detect_rate"].map(lambda v: f"{v:.0%}" if pd.notna(v) else "—")
        show["status"] = show["status"].map(lambda v: "extraction failed" if v == ds.STATUS_FAILED else "low detection")
        st.dataframe(show.rename(columns={"hand_detect_rate": "detection", "sign_id": "sign"}), hide_index=True,
                     use_container_width=True, height=min(300, 38 + 35 * len(show)))
        note("Watch them on step 1 (Data); usually the hands left the frame or the light was poor. Re-record them "
             "in the recorder.")
    if not photos:
        hands_section(snap, ok)


@st.cache_data(show_spinner=False, max_entries=4)
def _hand_stats(work: str, key: tuple, clips: pd.DataFrame):
    from trainer.handstats import hand_stats
    return hand_stats(work, clips)


def hands_section(snap: state.Snapshot, ok: pd.DataFrame) -> None:
    st.html('<div class="sec" style="margin-top:14px">Hands per signer <small>share of sample frames in which '
            'MediaPipe saw each hand</small></div>')
    rich = ok[(ok["format"] == ds.SAMPLE_FORMAT) & ok["signer"].isin(cfg.SIGNERS)]
    if rich.empty:
        note("Shown after the clips are extracted in the v2 format.")
        return
    hands = state.clip_hands(snap.data_dir)
    clips = pd.DataFrame({"file": rich["file"].values, "signer": rich["signer"].values,
                          "hand": [hands.get(f, "right") for f in rich["source_file"]],
                          "source_file": rich["source_file"].values})
    key = (len(clips), str(snap.paths.index_csv.stat().st_mtime) if snap.paths.index_csv.exists() else "")
    with st.spinner("Counting hands..."):
        per, bad = _hand_stats(str(snap.paths.work), key, clips)
    rows = [{"Signer": r.signer, "Signing hand": r.hand, "Clips": r.clips, "Left hand seen": pct(r.left_pct, 0),
             "Right hand seen": pct(r.right_pct, 0), "Both hands": pct(r.both_pct, 0)} for r in per.itertuples()]
    table(pd.DataFrame(rows), numeric=["Clips", "Left hand seen", "Right hand seen", "Both hands"])
    if bad.empty:
        note("For every clip the hand that does the signing matches the signer's signing hand.")
    else:
        banner("warning", f"{len(bad)} clip(s): the hand doing the sign doesn't match the signer's signing hand.",
               "Check them on step 1 (Data). Two-handed signs where both hands move can show up here too.")
        with st.expander("Which clips"):
            st.dataframe(bad.rename(columns={"source_file": "clip", "hand": "signing hand", "detected": "detected"}),
                         hide_index=True, use_container_width=True)


def advanced(snap: state.Snapshot, params: dict) -> None:
    if st.session_state.pop("pp_reset_pending", False):
        for k in ("pp_margin", "pp_minf", "pp_det", "pp_pres", "pp_trk"):
            st.session_state.pop(k, None)
    defaults = recorder.default_params(snap.data_dir)
    adjusted = not recorder.is_default(params, snap.data_dir)
    with st.expander("Advanced" + ("  ·  ADJUSTED" if adjusted else ""), expanded=adjusted):
        thr = st.slider("Minimum hand detection inside the sign window (clips below it are left out, except none)",
                        0.5, 1.0, float(snap.settings.get("min_hand_detect_rate", 0.8)), 0.05, format="%.2f",
                        key="pp_thr")
        note("Safe to change at any time: it only decides which clips are used.")
        banner("warning", "The settings below change the landmark format.",
               "The browser app must then use the same values (they are written to preprocess.json), and the clips "
               "must be re-extracted (More > Re-extract all).")
        c1, c2 = st.columns(2)
        margin = c1.number_input("Trim margin before / after the hands (seconds)", 0.0, 1.0,
                                 float(params["trim_margin_s"]), 0.05, format="%.2f", key="pp_margin",
                                 help=f"Recorder: {defaults['trim_margin_s']:.2f} s")
        minf = c2.number_input("Minimum sign window (frames)", 1, 32, int(params["trim_min_frames"]), 1, key="pp_minf",
                               help=f"Recorder: {defaults['trim_min_frames']}")
        c1, c2, c3 = st.columns(3)
        det = c1.number_input("Detection confidence", 0.1, 0.95, float(params["min_hand_detection_confidence"]), 0.05,
                              format="%.2f", key="pp_det", help="MediaPipe; recorder 0.50")
        pres = c2.number_input("Presence confidence", 0.1, 0.95, float(params["min_hand_presence_confidence"]), 0.05,
                               format="%.2f", key="pp_pres", help="MediaPipe; recorder 0.50")
        trk = c3.number_input("Tracking confidence", 0.1, 0.95, float(params["min_tracking_confidence"]), 0.05,
                              format="%.2f", key="pp_trk", help="MediaPipe; recorder 0.50")
        note("The feature version (v1 = hand shapes, v2 = shapes + movement) is chosen per run on step 3; both come "
             "from the same extracted clips.")
        new = {"trim_margin_s": round(float(margin), 3), "trim_min_frames": int(minf),
               "min_hand_detection_confidence": round(float(det), 3),
               "min_hand_presence_confidence": round(float(pres), 3), "min_tracking_confidence": round(float(trk), 3)}
        changed = (recorder.params_id(new) != recorder.params_id(params)
                   or float(thr) != float(snap.settings.get("min_hand_detect_rate", 0.8)))
        b1, b2, _ = st.columns([1.2, 1.6, 3])
        if b1.button("Save settings", key="pp_save", type="primary", disabled=not changed):
            cfg.save_settings({"min_hand_detect_rate": float(thr),
                               "preprocess": {k: v for k, v in new.items() if v != defaults[k]}})
            st.rerun()
        if b2.button("Reset to recorder values", key="pp_reset", disabled=not adjusted):
            cfg.save_settings({"preprocess": {}})
            st.session_state.pp_reset_pending = True
            st.rerun()
        if adjusted:
            note("In use: " + ", ".join(f"{PARAM_LABELS[k]} {params[k]} (recorder {defaults[k]})"
                                        for k in params if params[k] != defaults[k]) + ".")
        else:
            note("In use: the recorder's values (trim margin 0.1 s, minimum 8 frames, MediaPipe confidences 0.5).")
        note(f"Samples: {esc(snap.paths.landmarks)} · list: {esc(snap.paths.index_csv)}")
