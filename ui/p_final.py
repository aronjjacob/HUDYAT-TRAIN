"""Step 4: Final model: train the model the app will use on every signer, then export it to TF.js."""

from __future__ import annotations

import json

import streamlit as st

from trainer import experiments as E
from trainer.tfjs_export import exported_files
from trainer.train import load_config

from . import data_source, state
from .common import (banner, esc, files_table, history_chart, job_button, job_monitor, note, page_header, pct,
                     section, stats)

DEFAULT = "__defaults__"


def _live() -> None:
    import pandas as pd
    p = state.cfg.Paths().jobs / "train_live.csv"
    if p.exists():
        try:
            df = pd.read_csv(p)
        except (OSError, ValueError, pd.errors.EmptyDataError):
            return
        if not df.empty:
            history_chart(df[df["category"] == df["category"].iloc[-1]], height=180)


def render(snap: state.Snapshot) -> None:
    page_header("Step 4", "Final model",
                "Trains the model the app will use on every signer's clips (15 % kept back to know when to stop), "
                "with the settings of a test you choose. Then exports it for the browser app.")
    if not snap.ok:
        data_source.missing(snap)
        return
    if not snap.n_rich:
        banner("info", "No landmarks yet.", "Extract them on step 2 (Preprocess) and test the model on step 3.")
        return
    cat = state.pick_category(snap.model_cats, "final")
    runs = [r for r in snap.runs if r["category"] == cat and r["complete"]]
    opts = [r["run_id"] for r in runs] + [DEFAULT]
    lab = {r["run_id"]: f"{E.SHORT[r['test']]} · v{r['feature_version']} · canonical hand "
                        f"{'on' if r['canonical'] else 'off'} · accuracy {pct(r['accuracy_mean'])} · "
                        f"{r['created'].replace('T', ' ')[:16]}" for r in runs}
    lab[DEFAULT] = "Default settings (no test run)"
    if not runs:
        banner("info", f"No finished test of {cat} yet.",
               "Run Test 2 on step 3 first, so you know how well these settings work for new people.")
    pick = st.selectbox("Use the settings of", opts, format_func=lab.get, key="fm_run")
    from_run = None if pick == DEFAULT else pick
    args = ["--category", cat] + (["--from-run", from_run] if from_run else [])
    if cat in snap.finals:
        note("Training again replaces the current final model of this category (and its export).")
    job_button("train", "Train final model", args, None, key="fm_train")
    job_monitor("train", while_running=_live)

    if cat not in snap.finals:
        return
    conf = load_config(snap.paths, cat) or {}
    section("Final model", conf.get("model_run_id", ""))
    stats([("Validation accuracy", pct(conf.get("best_val_accuracy")), ""),
           ("Best epoch", f"{conf.get('best_epoch', '—')} of {conf.get('epochs_run', '—')}", ""),
           ("Clips", f"{conf.get('n_train', 0) + conf.get('n_val', 0)}", ""),
           ("Signers", ", ".join(conf.get("signers", [])), ""),
           ("Features", f"v{conf.get('feature_version')}", "")])
    o = conf.get("opts", {})
    note(f"Settings of {esc(conf.get('from_run') or 'the defaults')}: canonical hand "
         f"{'on' if o.get('canonical') else 'off'}, mirror augmentation {'on' if o.get('mirror_aug') else 'off'}, "
         f"epochs ≤ {o.get('epochs')}, seed {o.get('seed')}. Validation accuracy is only a training check; the "
         "honest number for new people is Test 2.")
    hist = snap.paths.model_dir(cat) / "history.csv"
    if hist.exists():
        import pandas as pd
        history_chart(pd.read_csv(hist), height=180)

    section("Export to TF.js", "for the browser app")
    job_button("export", "Export to TF.js", ["--category", cat], None, key="fm_export")
    job_monitor("export")
    v = snap.paths.model_dir(cat) / "tfjs" / "verify.json"
    if v.exists():
        chk = json.loads(v.read_text(encoding="utf-8"))
        if chk.get("model_run_id") not in (None, conf.get("model_run_id")):
            banner("warning", "This export is of an older model.", "Export again.")
        elif chk.get("ok"):
            banner("success", "Exported and checked: the TF.js files predict the same as the trained model.",
                   f"{chk['n_samples']} clips, same top guess {chk['same_top1']:.0%}, largest difference "
                   f"{chk['max_abs_diff']:.1e}.")
        else:
            banner("error", "Export check failed: the TF.js files predict differently.", "Send the log to the developers.")
        note("Copy the whole tfjs folder into the browser app. preprocess.json says how to build the input "
             "(feature version, hand rule, trim and MediaPipe values); labels.json gives the order of the outputs.")
        with st.expander("Details"):
            files_table(exported_files(snap.paths, cat), snap.paths.work)
            note(f"Folder: {esc(snap.paths.model_dir(cat) / 'tfjs')}")
