"""Step 3: Test the model: Test 1 (random split) and Test 2 (leave-one-signer-out), results, Compare runs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from trainer import experiments as E
from trainer import jobs
from trainer.metrics import PASS_METRIC, PASS_PER_SIGN

from . import data_source, state
from .common import banner, esc, history_chart, job_button, job_monitor, note, page_header, pct, section, stats, table

ALL = "__all__"
INFO = {
    "random": {"title": "Test 1: Random split (70 / 15 / 15)",
               "question": "Did the model learn the signs correctly?",
               "purpose": "Checks that the model, the data and the training work, and that it can tell all signs "
                          "apart.",
               "limitation": "The test clips come from the same people it trained on, so this does not show how "
                             "HUDYAT works for new people."},
    "loso": {"title": "Test 2: Leave-one-signer-out",
             "question": "Will it work for someone it has never seen?",
             "purpose": "Estimates how well it works for real users (the Deaf and Hard-of-Hearing learners), whose "
                        "hands, speed and style differ from ours. This is HUDYAT's real goal, so it is the headline "
                        "result.",
             "limitation": "One round per signer: each signer is tested once by a model that never saw them. With "
                           "few signers the spread between rounds is large."},
}
FEATURES = {"1": "v1: hand shapes (128 values per frame)", "2": "v2: hand shapes + movement (137 values)",
            "both": "Both (two runs, to compare)"}


def render(snap: state.Snapshot) -> None:
    page_header("Step 3", "Test the model",
                "Trains the model and tests it in two ways. Test 2 is the honest number for new users; Test 1 "
                "checks that the model learned the signs at all.")
    if not snap.ok:
        data_source.missing(snap)
        return
    if not snap.n_rich:
        banner("info", "No landmarks yet.", "Extract them on step 2 (Preprocess). This step unlocks afterwards.")
        return
    cats = snap.model_cats
    opts = [ALL] + cats if len(cats) > 1 else cats
    cat = state.pick_category(opts, "test", fmt=lambda c: "All categories (one after another)" if c == ALL else c)
    args = settings_box(snap)
    c1, c2 = st.columns(2, gap="medium")
    cat_args = ["--category", *(["all"] if cat == ALL else [cat])]
    for col, test in ((c1, "random"), (c2, "loso")):
        with col.container(border=True):
            i = INFO[test]
            st.html(f'<div style="font-weight:600;font-size:15.5px;margin-bottom:4px">{i["title"]}</div>'
                    f'<div class="note" style="font-size:13.5px;color:#1A1A1A"><b>Question:</b> {i["question"]}</div>'
                    f'<div class="note"><b>Purpose:</b> {i["purpose"]}</div>'
                    f'<div class="note"><b>Limitation:</b> {i["limitation"]}</div>')
            reason = None
            if test == "loso":
                if snap.photos:
                    reason = "Photos have no signer IDs, so leave-one-signer-out is impossible. Use Test 1."
                elif len(snap.signers) < 2:
                    reason = "Needs clips of at least two signers."
            label = "Run Test 1" if test == "random" else "Run Test 2"
            job_button("experiment", label, ["--test", test, *cat_args, *args], reason, key=f"ts_run_{test}",
                       kind="primary" if test == "loso" else "secondary")
    job_monitor("experiment", while_running=_live)
    runs = [r for r in snap.runs if cat == ALL or r["category"] == cat]
    stopped = [r for r in runs if r["state"] == "stopped"]
    if stopped and not jobs.busy(snap.paths):
        r = stopped[0]
        banner("warning", f"{E.SHORT[r['test']]} on {r['category']} (v{r['feature_version']}) stopped after "
                          f"{r['rounds_done']} of {r['n_rounds']} rounds.",
               "Resume it: finished rounds are kept and skipped.")
        job_button("experiment", "Resume", ["--resume", r["run_id"]], None, key="ts_resume", kind="secondary")
    shown = [r for r in runs if r["rounds_done"]]
    if not shown:
        return
    section("Results")
    loso_done = [r for r in shown if r["test"] == "loso" and r["complete"]]
    default = (loso_done or shown)[0]
    labels = {r["run_id"]: f"{E.SHORT[r['test']]} · {r['category']} · v{r['feature_version']} · "
                           f"{r['created'].replace('T', ' ')[:16]}" + ("" if r["complete"] else " (unfinished)")
              for r in shown}
    ids = [r["run_id"] for r in shown]
    if st.session_state.get("ts_show") not in ids:
        st.session_state.ts_show = default["run_id"]
    rid = st.selectbox("Show run", ids, format_func=labels.get, key="ts_show")
    show_run(snap, next(r for r in shown if r["run_id"] == rid))
    compare(shown)


def settings_box(snap: state.Snapshot) -> list[str]:
    with st.expander("Settings for this run"):
        c1, c2 = st.columns(2)
        fv = c1.radio("Features", list(FEATURES), format_func=FEATURES.get, key="ts_fv",
                      help="v2 adds where each hand moves. Run both to compare them in Compare runs below.")
        canonical = c2.checkbox("Canonical dominant hand", value=True, key="ts_canon",
                                help="Left-handed clips are mirrored into the right-handed form before training and "
                                     "testing, so the model only learns right-dominant signing. In use, the hand is "
                                     "set (or detected with Auto) and left-handed signing is mirrored the same way.")
        mirror = c2.checkbox("Mirror augmentation", value=False, key="ts_mirror",
                             help="Also train on mirrored copies of the training clips.")
        share = 0.5
        if mirror:
            share = c2.slider("Share of training clips mirrored", 0.1, 1.0, 0.5, 0.1, key="ts_share")
            banner("warning", "FSL experts must confirm that mirrored signs are still correct signs.",
                   "Signs the experts mark mirror_ok = 0 later will be excluded from mirroring.")
        c1, c2, c3, c4 = st.columns(4)
        epochs = c1.number_input("Epochs (maximum)", 1, 1000, E.TRAIN_DEFAULTS["epochs"], key="ts_epochs",
                                 help="Training stops early when the validation loss stops improving.")
        seed = c2.number_input("Seed", 0, 10 ** 6, E.TRAIN_DEFAULTS["seed"], key="ts_seed",
                               help="The same seed gives the same split and the same result.")
        batch = c3.number_input("Batch", 4, 512, E.TRAIN_DEFAULTS["batch_size"], key="ts_batch")
        aug = c4.number_input("Augmented copies", 0, 20, E.TRAIN_DEFAULTS["aug_factor"], key="ts_aug",
                              help="Extra changed copies of every training clip (noise, size, rotation, speed). "
                                   "Never of validation or test clips.")
    args = ["--feature-version", *(["1", "2"] if fv == "both" else [fv]), "--epochs", str(int(epochs)),
            "--seed", str(int(seed)), "--batch", str(int(batch)), "--aug", str(int(aug))]
    if not canonical:
        args.append("--no-canonical")
    if mirror:
        args += ["--mirror-aug", "--mirror-share", str(share)]
    return args


def _live() -> None:
    """While a test runs: its rounds (done / running / waiting) and the current training curve."""
    paths = state.cfg.Paths()
    running = [r for r in E.list_runs(paths) if r["state"] == "running"]
    if running:
        r = running[0]
        conf = E.load_config(Path(r["dir"]))
        prog = jobs.read_progress(paths)
        items = []
        for rd in conf["rounds"]:
            m = E._read(Path(r["dir"]) / f"round_{rd['name']}" / "metrics.json")
            who = "all signers" if rd["name"] == "all" else f"test signer {rd['name']}"
            if m:
                items.append(f'<span style="color:#2E7D32">✓</span> {who}: accuracy {m["accuracy"]:.1%}')
            elif prog.get("round") == rd["name"]:
                items.append(f'<span style="color:#1F4E99">●</span> {who}: training…')
            else:
                items.append(f'<span style="color:#B5B5B0">○</span> {who}: waiting')
        st.html(f'<div class="note" style="font-size:13.5px;line-height:1.8">{E.SHORT[r["test"]]} on '
                f'<b>{esc(r["category"])}</b> (v{r["feature_version"]})<br>' + "<br>".join(items) + "</div>")
    p = paths.jobs / "train_live.csv"
    if p.exists():
        try:
            df = pd.read_csv(p)
        except (OSError, ValueError, pd.errors.EmptyDataError):
            return
        if not df.empty:
            d = df[df["category"] == df["category"].iloc[-1]]
            history_chart(d, height=180)


def show_run(snap: state.Snapshot, r: dict) -> None:
    d = Path(r["dir"])
    conf = E.load_config(d)
    res = E.load_results(d)
    i = INFO[r["test"]]
    if res is None:
        note("No round has finished yet.")
        return
    st.html(f'<div style="font-weight:600;font-size:16px;margin-top:4px">{i["title"]} · {esc(r["category"])}</div>'
            f'<div class="note">{i["question"]} · feature v{r["feature_version"]} · canonical hand '
            f'{"on" if r["canonical"] else "off"} · mirror augmentation {"on" if r["mirror_aug"] else "off"} · '
            f'seed {r["seed"]}</div>')
    if not res["complete"]:
        banner("warning", f"Unfinished: {len(res['rounds'])} of {len(conf['rounds'])} rounds.",
               "The numbers below are from the finished rounds only. Resume the run to finish it.")
    s = res["summary"]
    ok = res["pass"]
    word = "mean of the rounds" if r["test"] == "loso" else "test set"
    st.html(f'<div class="verdict {"ok" if ok else "err"}">{"PASS" if ok else "FAIL"}</div>'
            f'<div class="note">Targets: accuracy and macro precision / recall / F1 ≥ {PASS_METRIC:.0%} ({word}), '
            f'every sign\'s recall ≥ {PASS_PER_SIGN:.0%}.</div>')
    for why in res["reasons"]:
        banner("error", why)

    def ms(k):
        m, sd = s[k]["mean"], s[k]["sd"]
        return pct(m) + (f" ± {sd * 100:.1f}" if sd is not None else "")
    h = res["handedness"]
    cards = [("Accuracy", ms("accuracy"), "ok" if s["accuracy"]["mean"] >= PASS_METRIC else "err"),
             ("Macro precision", ms("macro_precision"), ""), ("Macro recall", ms("macro_recall"), ""),
             ("Macro F1", ms("macro_f1"), ""),
             ("Simulated left-handed (Auto)", pct(h["mirrored"]["auto"]["accuracy"]["mean"]), "")]
    if r["test"] == "loso":
        t1 = [x for x in snap.runs if x["test"] == "random" and x["category"] == r["category"] and x["complete"]
              and x["feature_version"] == r["feature_version"]]
        if t1:
            cards.append(("Test 1 (same people)", pct(t1[0]["accuracy_mean"]), ""))
    stats(cards)
    if r["test"] == "random":
        note(f"<b>Limitation:</b> {i['limitation']}")
    else:
        note("Accuracy is mean ± SD across the rounds (one round per held-out signer). This is the number to report "
             "for new users.")

    figs = d / "figures"
    if r["test"] == "loso":
        st.html('<div class="sec" style="margin-top:12px">Per round</div>')
        rows = [{"Test signer": x["held_out"], "Test clips": x["n"], "Accuracy": pct(x["accuracy"]),
                 "Macro precision": pct(x["macro_precision"]), "Macro recall": pct(x["macro_recall"]),
                 "Macro F1": pct(x["macro_f1"])} for x in res["rounds"]]
        rows.append({"Test signer": "Mean ± SD", "Test clips": sum(x["n"] for x in res["rounds"]),
                     "Accuracy": ms("accuracy"), "Macro precision": ms("macro_precision"),
                     "Macro recall": ms("macro_recall"), "Macro F1": ms("macro_f1")})
        table(pd.DataFrame(rows), numeric=["Test clips", "Accuracy", "Macro precision", "Macro recall", "Macro F1"],
              total_row=True)
        if (figs / "round_accuracy.png").exists():
            st.image(str(figs / "round_accuracy.png"), width=420)
    st.html('<div class="sec" style="margin-top:12px">Recall per sign <small>bars = all rounds together; dots = each '
            'round; dashed line = 70 % target</small></div>')
    if (figs / "per_sign_recall.png").exists():
        st.image(str(figs / "per_sign_recall.png"), width=820)
    st.html('<div class="sec" style="margin-top:12px">Confusion matrix <small>rows = the sign shown, columns = the '
            'model\'s guess</small></div>')
    c1, c2 = st.columns([2, 1])
    which = ["summed"] + ([x["name"] for x in res["rounds"]] if len(res["rounds"]) > 1 else [])
    w = c1.selectbox("Rounds", which, key="ts_cm_round",
                     format_func=lambda x: "All rounds (summed)" if x == "summed" else f"Test signer {x}")
    kind = c2.radio("Show", ["counts", "% of each sign"], horizontal=True, key="ts_cm_kind")
    name = f"confusion_{w}" + ("_normalized" if kind != "counts" else "")
    if (figs / f"{name}.png").exists():
        st.image(str(figs / f"{name}.png"), width=min(620, 260 + 30 * len(res["labels"])))
    st.html('<div class="sec" style="margin-top:12px">Training curves <small>training vs validation per epoch'
            + ('; thin lines = each round, band = mean ± SD' if len(res["rounds"]) > 1 else '') + '</small></div>')
    if (figs / "curves.png").exists():
        st.image(str(figs / "curves.png"), width=820)
    handedness(res, figs)
    with st.expander("Details"):
        counts = []
        for rd in conf["rounds"]:
            counts.append({"Round": "all" if rd["name"] == "all" else f"test {rd['name']}",
                           "Training clips": len(rd["train"]), "Validation clips": len(rd["val"]),
                           "Test clips": len(rd["test"])})
        table(pd.DataFrame(counts), numeric=["Training clips", "Validation clips", "Test clips"])
        if r["test"] == "random":
            note("Split per sign over all signers' clips with a fixed seed. Takes of the same sign by the same signer "
                 "can land in different sets.")
        else:
            note("Validation (for early stopping only) is a stratified 15 % of the training signers' clips; the test "
                 "signer is never in training or validation.")
        o = conf["opts"]
        note(f"Run {esc(conf['run_id'])} · {esc(conf['created'].replace('T', ' '))} · epochs ≤ {o['epochs']}, batch "
             f"{o['batch_size']}, {o['aug_factor']} augmented copies, seed {o['seed']} · {res['ms_per_sample']:.1f} ms "
             f"per sample on this CPU<br>Folder: {esc(d)}")
        if conf.get("missing_signs"):
            note("Signs without clips (left out): " + ", ".join(conf["missing_signs"]))


def handedness(res: dict, figs: Path) -> None:
    st.html('<div class="sec" style="margin-top:12px">Left-hand check <small>the test clips as recorded and mirrored '
            '(a simulated left-handed signer), without and with the canonical mirror</small></div>')
    h = res["handedness"]

    def ms(a, b):
        m, sd = h[a][b]["accuracy"]["mean"], h[a][b]["accuracy"]["sd"]
        return pct(m) + (f" ± {sd * 100:.1f}" if sd is not None else "")
    table(pd.DataFrame([{"Test clips": "As recorded", "Without canonical mirror": ms("recorded", "none"),
                         "With canonical mirror (Auto)": ms("recorded", "auto")},
                        {"Test clips": "Mirrored (simulated left-handed)",
                         "Without canonical mirror": ms("mirrored", "none"),
                         "With canonical mirror (Auto)": ms("mirrored", "auto")}]),
          numeric=["Without canonical mirror", "With canonical mirror (Auto)"])
    ac = h["auto_correct"]
    note(f"Auto picked the signing hand correctly for {pct(ac['recorded'])} of the clips as recorded and "
         f"{pct(ac['mirrored'])} of the mirrored clips. With a perfect hand setting, mirrored + canonical equals "
         "as recorded by construction, so the number that matters is mirrored + Auto. Mirrored clips only "
         "simulate left-handed signers; real left-handed testers are still needed.")
    if (figs / "handedness.png").exists():
        st.image(str(figs / "handedness.png"), width=520)


def compare(runs: list[dict]) -> None:
    section("Compare runs", "which settings work best; nothing is chosen automatically")
    rows = []
    for r in runs:
        acc = (pct(r["accuracy_mean"]) + (f" ± {r['accuracy_sd'] * 100:.1f}" if r["accuracy_sd"] is not None else "")
               if r["accuracy_mean"] is not None else "—")
        f1 = (pct(r["macro_f1_mean"]) + (f" ± {r['macro_f1_sd'] * 100:.1f}" if r["macro_f1_sd"] is not None else "")
              if r["macro_f1_mean"] is not None else "—")
        rows.append({"Test": E.SHORT[r["test"]], "Category": r["category"], "Features": f"v{r['feature_version']}",
                     "Canonical hand": "on" if r["canonical"] else "off", "Mirror aug.": "on" if r["mirror_aug"] else "off",
                     "Epochs": r["epochs"], "Seed": r["seed"], "Rounds": f"{r['rounds_done']}/{r['n_rounds']}",
                     "Accuracy": acc, "Macro F1": f1, "Mirrored + Auto": pct(r["mirrored_auto_mean"]),
                     "Result": ("PASS" if r["pass"] else "FAIL") if r["complete"] else r["state"],
                     "Run": r["created"].replace("T", " ")[:16]})
    classes = {(i, "Result"): "ok" if x["Result"] == "PASS" else "err" if x["Result"] == "FAIL" else "warn"
               for i, x in enumerate(rows)}
    table(pd.DataFrame(rows), numeric=["Epochs", "Seed", "Accuracy", "Macro F1", "Mirrored + Auto"], classes=classes)
    note("Compare like with like: the same test, category and seed. Choosing settings by their Test 2 result uses "
         "Test 2 for tuning; with few signers there is nobody left over for an untouched check, so say so in the "
         "paper.")
