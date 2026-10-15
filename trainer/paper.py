"""Step 6: publication-ready results of one category in work/paper/.

  figures/   300 dpi PNG + vector PDF, one style (trainer/figures.py), no titles (captions go in the paper)
  tables/    CSV + tables.md (Markdown, ready to paste into Word)
  captions.md          a suggested caption per figure
  results_summary.md   every key number, each with the run ID it came from
  paper.json           which runs were used
  paper.zip            all of the above

Which runs: Test 2 = the run the final model was trained from if that is a finished Test 2, else the newest finished
Test 2 (canonical hand on preferred). Test 1 = the newest finished Test 1 with the same feature version (else any).
v1 vs v2 = the newest finished Test 2 of each version with the same seed and hand setting as the Test 2 run.
"""

from __future__ import annotations

import csv
import json
import shutil
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import dataset as ds
from . import experiments as E
from . import figures as G
from . import live
from . import settings as cfg

# The benchmark (editable). Source: Oropesa, Felicen & de Guzman (2024), SENYAS: Filipino Sign Language recognition
# (testing accuracy 92 %, live accuracy 86 %).
SENYAS = {"test_accuracy": 0.92, "live_accuracy": 0.86,
          "source": "Oropesa, Felicen & de Guzman (2024), SENYAS: 92 % testing accuracy, 86 % live accuracy"}
DPI = 300
TARGET_MS = 1000


def _pct(v, d: int = 1) -> str:
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v * 100:.{d}f} %"


def _ms(m: dict, d: int = 1) -> str:
    if m.get("mean") is None:
        return "—"
    return _pct(m["mean"], d) + (f" ± {m['sd'] * 100:.{d}f}" if m.get("sd") is not None else "")


def pick_runs(paths: cfg.Paths, category: str) -> dict[str, dict | None]:
    runs = [r for r in E.list_runs(paths, category=category) if r["complete"]]
    loso = [r for r in runs if r["test"] == "loso"]
    rand = [r for r in runs if r["test"] == "random"]
    t2 = None
    conf = paths.model_dir(category) / "config.json"
    if conf.exists():
        src = json.loads(conf.read_text(encoding="utf-8")).get("from_run")
        t2 = next((r for r in loso if r["run_id"] == src), None)
    t2 = t2 or next((r for r in loso if r["canonical"]), None) or (loso[0] if loso else None)
    v = t2["feature_version"] if t2 else None
    t1 = next((r for r in rand if r["feature_version"] == v), None) or (rand[0] if rand else None)
    fv = {}
    if t2:
        for ver in (1, 2):
            fv[ver] = next((r for r in loso if r["feature_version"] == ver and r["seed"] == t2["seed"]
                            and r["canonical"] == t2["canonical"] and r["mirror_aug"] == t2["mirror_aug"]), None)
    return {"test1": t1, "test2": t2, "feature_v1": fv.get(1), "feature_v2": fv.get(2)}


def _table_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r.values) + " |")
    return "\n".join(lines)


def generate(ctx, category: str) -> dict:
    s = cfg.load_settings()
    paths = cfg.Paths(s)
    data_dir = cfg.data_dir(s)
    out = paths.paper
    if out.exists():
        shutil.rmtree(out)
    figs, tabs = out / "figures", out / "tables"
    figs.mkdir(parents=True)
    tabs.mkdir(parents=True)
    kw = {"dpi": DPI, "pdf": True}
    made: list[str] = []
    missing: list[str] = []
    captions: dict[str, str] = {}
    tables: dict[str, pd.DataFrame] = {}
    summary: list[str] = [f"# HUDYAT results: {category}", "",
                          f"Generated {datetime.now():%Y-%m-%d %H:%M} by the HUDYAT Trainer. Every number names the run "
                          "it comes from (work/experiments/<test>/<category>/<run ID>/).", ""]
    runs = pick_runs(paths, category)
    ctx.progress(0.05, "Dataset figures")

    # --- 1. dataset ---------------------------------------------------------------------------------
    signs = [x for x in ds.load_signs(data_dir) if x.category == category]
    kept = ds.kept_rows(data_dir)
    kc = kept[kept["category"] == category]
    if not kc.empty:
        from .splits import signer_order
        signers = signer_order(g for g in kc["signer"] if g in cfg.SIGNERS) or sorted(set(kc["signer"]))
        counts = kc.groupby(["sign_id", "signer"]).size()
        ids = [x.sign_id for x in signs]
        names = [x.sign_label for x in signs]
        G.stacked_bars(names, {g: [int(counts.get((i, g), 0)) for i in ids] for g in signers},
                       figs / "dataset_clips", "Kept clips (count)", "Sign", **kw)
        made.append("dataset_clips")
        captions["dataset_clips"] = (f"Kept clips per sign of the {category} category, stacked by signer "
                                     f"({', '.join(signers)}).")
        rows = [{"Sign": n, **{g: int(counts.get((i, g), 0)) for g in signers},
                 "Total": int(sum(counts.get((i, g), 0) for g in signers))} for i, n in zip(ids, names)]
        tables["dataset_summary"] = pd.DataFrame(rows)
        hands = ds.clip_hands(data_dir)
        summary += ["## Dataset", "", f"- Category: {category}; {len(signs)} signs; {len(kc)} kept clips from "
                    f"{len(signers)} signers ({', '.join(f'{g} {hands.get(f, 'right')}' for g, f in ((g, kc[kc['signer'] == g]['file_path'].iloc[0]) for g in signers))}).",
                    f"- `none` clips: {int((kept['category'] == cfg.NONE_CATEGORY).sum())}.", ""]
        idx = ds.read_index(paths)
        det = idx[(idx["category"] == category) & (idx["status"] != ds.STATUS_FAILED)]["hand_detect_rate"].dropna()
        if len(det):
            G.histogram(det.values, figs / "detection_rate", "Hand detection rate inside the sign window (%)",
                        line=float(s.get("min_hand_detect_rate", 0.8)), line_label="Inclusion threshold",
                        ylabel="Clips (count)", percent_x=True, **kw)
            made.append("detection_rate")
            captions["detection_rate"] = ("Distribution of the hand detection rate inside the sign window per clip; "
                                          "clips left of the dashed line are excluded.")
        else:
            missing.append("Hand detection rates: extract the landmarks first (step 2).")
    else:
        missing.append(f"Dataset figures: no kept clips of {category}.")

    # --- 2. Test 1 ------------------------------------------------------------------------------------
    ctx.progress(0.25, "Test 1 figures")
    t1 = runs["test1"]
    r1 = E.load_results(Path(t1["dir"])) if t1 else None
    if r1:
        G.curves(r1["histories"], figs / "test1_curves", **kw)
        G.confusion(r1["pooled"]["confusion"], r1["labels"], figs / "test1_confusion", normalized=True, **kw)
        G.per_sign_recall(r1["pooled"]["per_sign_recall"], figs / "test1_recall", **kw)
        made += ["test1_curves", "test1_confusion", "test1_recall"]
        captions.update({
            "test1_curves": "Test 1 (random 70/15/15 split): training and validation accuracy and loss per epoch.",
            "test1_confusion": "Test 1: confusion matrix (% of each true sign). Test clips come from the same signers "
                               "as the training clips.",
            "test1_recall": "Test 1: recall per sign; the dashed line marks the 70 % target."})
        sm = r1["summary"]
        summary += ["## Test 1: random split (same signers)", "",
                    f"- Accuracy {_pct(sm['accuracy']['mean'])}, macro precision {_pct(sm['macro_precision']['mean'])}, "
                    f"macro recall {_pct(sm['macro_recall']['mean'])}, macro F1 {_pct(sm['macro_f1']['mean'])} "
                    f"(run {t1['run_id']}, feature v{t1['feature_version']}).",
                    "- Limitation: the test clips come from the same people the model trained on.", ""]
    else:
        missing.append("Test 1 figures: run Test 1 (step 3).")

    # --- 3. Test 2 ------------------------------------------------------------------------------------
    ctx.progress(0.45, "Test 2 figures")
    t2 = runs["test2"]
    r2 = E.load_results(Path(t2["dir"])) if t2 else None
    if r2:
        sm = r2["summary"]
        G.round_accuracy([x["held_out"] for x in r2["rounds"]], [x["accuracy"] for x in r2["rounds"]],
                         sm["accuracy"]["mean"], sm["accuracy"]["sd"], figs / "test2_round_accuracy", **kw)
        G.per_sign_recall(r2["pooled"]["per_sign_recall"], figs / "test2_recall",
                          {x["held_out"]: x["per_sign_recall"] for x in r2["rounds"]}, **kw)
        G.confusion(r2["pooled"]["confusion"], r2["labels"], figs / "test2_confusion", normalized=True, **kw)
        G.curves(r2["histories"], figs / "test2_curves", **kw)
        made += ["test2_round_accuracy", "test2_recall", "test2_confusion", "test2_curves"]
        n = len(r2["rounds"])
        captions.update({
            "test2_round_accuracy": f"Test 2 (leave-one-signer-out, {n} rounds): test accuracy per held-out signer; "
                                    "the line and band show the mean ± SD.",
            "test2_recall": "Test 2: recall per sign over all rounds (bars) and per round (dots); the dashed line marks "
                            "the 70 % target.",
            "test2_confusion": "Test 2: confusion matrix summed over all rounds (% of each true sign).",
            "test2_curves": "Test 2: training and validation accuracy and loss per epoch; thin lines are single rounds, "
                            "the band is the mean ± SD across rounds."})
        tables["per_round"] = pd.DataFrame(
            [{"Test signer": x["held_out"], "Test clips": x["n"], "Accuracy": _pct(x["accuracy"]),
              "Macro precision": _pct(x["macro_precision"]), "Macro recall": _pct(x["macro_recall"]),
              "Macro F1": _pct(x["macro_f1"])} for x in r2["rounds"]]
            + [{"Test signer": "Mean ± SD", "Test clips": sum(x["n"] for x in r2["rounds"]),
                "Accuracy": _ms(sm["accuracy"]), "Macro precision": _ms(sm["macro_precision"]),
                "Macro recall": _ms(sm["macro_recall"]), "Macro F1": _ms(sm["macro_f1"])}])
        srows = [{"Test": "Test 2: leave-one-signer-out", "Run": t2["run_id"], "Features": f"v{t2['feature_version']}",
                  "Accuracy": _ms(sm["accuracy"]), "Macro precision": _ms(sm["macro_precision"]),
                  "Macro recall": _ms(sm["macro_recall"]), "Macro F1": _ms(sm["macro_f1"]),
                  "Result": "PASS" if r2["pass"] else "FAIL"}]
        if r1:
            s1 = r1["summary"]
            srows.append({"Test": "Test 1: random split", "Run": t1["run_id"], "Features": f"v{t1['feature_version']}",
                          "Accuracy": _ms(s1["accuracy"]), "Macro precision": _ms(s1["macro_precision"]),
                          "Macro recall": _ms(s1["macro_recall"]), "Macro F1": _ms(s1["macro_f1"]),
                          "Result": "PASS" if r1["pass"] else "FAIL"})
        tables["summary_mean_sd"] = pd.DataFrame(srows)
        tables["per_sign"] = pd.DataFrame([{"Sign": p["sign"], "Precision": _pct(p["precision"]),
                                            "Recall": _pct(p["recall"]), "F1": _pct(p["f1"]), "Test clips": p["support"]}
                                           for p in r2["per_sign"]])
        worst = min((v, k) for k, v in r2["pooled"]["per_sign_recall"].items() if v is not None)
        summary += ["## Test 2: leave-one-signer-out (new people, the headline)", "",
                    f"- {n} rounds (signers {', '.join(x['held_out'] for x in r2['rounds'])}); run {t2['run_id']}, "
                    f"feature v{t2['feature_version']}, canonical hand {'on' if t2['canonical'] else 'off'}, "
                    f"mirror augmentation {'on' if t2['mirror_aug'] else 'off'}, seed {t2['seed']}.",
                    f"- Accuracy {_ms(sm['accuracy'])}; macro precision {_ms(sm['macro_precision'])}; macro recall "
                    f"{_ms(sm['macro_recall'])}; macro F1 {_ms(sm['macro_f1'])} (mean ± SD across rounds).",
                    f"- Lowest per-sign recall: {worst[1]} {_pct(worst[0])}.",
                    f"- Targets (≥ 85 % accuracy and macro P/R/F1, every sign ≥ 70 %): "
                    f"{'PASS' if r2['pass'] else 'FAIL'}" + (f" ({'; '.join(r2['reasons'])})" if r2["reasons"] else "")
                    + ".", f"- Inference: {r2['ms_per_sample']:.1f} ms per sample on the training laptop's CPU.", ""]
        # --- 4. handedness
        h = r2["handedness"]
        G.handedness(h, figs / "handedness", **kw)
        made.append("handedness")
        captions["handedness"] = ("Left-hand check (Test 2): accuracy on the test clips as recorded and mirrored "
                                  "(simulated left-handed signers), without and with the canonical mirror (hand "
                                  "detected automatically). Mirrored clips only simulate left-handed signers.")
        tables["handedness"] = pd.DataFrame(
            [{"Test clips": "As recorded", "Without canonical mirror": _ms(h["recorded"]["none"]["accuracy"]),
              "With canonical mirror (Auto)": _ms(h["recorded"]["auto"]["accuracy"])},
             {"Test clips": "Mirrored (simulated left-handed)",
              "Without canonical mirror": _ms(h["mirrored"]["none"]["accuracy"]),
              "With canonical mirror (Auto)": _ms(h["mirrored"]["auto"]["accuracy"])}])
        summary += ["## Handedness (simulated with mirrored test clips)", "",
                    f"- As recorded: {_ms(h['recorded']['none']['accuracy'])} without, "
                    f"{_ms(h['recorded']['auto']['accuracy'])} with the canonical mirror (Auto) (run {t2['run_id']}).",
                    f"- Mirrored: {_ms(h['mirrored']['none']['accuracy'])} without, "
                    f"{_ms(h['mirrored']['auto']['accuracy'])} with the canonical mirror (Auto).",
                    f"- Auto found the signing hand for {_pct(h['auto_correct']['recorded'])} (recorded) and "
                    f"{_pct(h['auto_correct']['mirrored'])} (mirrored) of the test clips.",
                    "- Mirrored clips only simulate left-handed signers; real left-handed testers are still needed.", ""]
    else:
        missing.append("Test 2 figures and tables: run Test 2 (step 3).")
        missing.append("Handedness figure: run Test 2 (step 3).")

    # --- 5. feature versions --------------------------------------------------------------------------
    ctx.progress(0.6, "Feature versions")
    fv = {v: runs[f"feature_v{v}"] for v in (1, 2)}
    if all(fv.values()):
        res = {v: E.load_results(Path(fv[v]["dir"])) for v in (1, 2)}
        acc = [res[v]["summary"]["accuracy"] for v in (1, 2)]
        f1 = [res[v]["summary"]["macro_f1"] for v in (1, 2)]
        G.grouped_bars(["v1: hand shapes", "v2: shapes + movement"],
                       {"Accuracy": [a["mean"] for a in acc], "Macro F1": [f["mean"] for f in f1]},
                       figs / "feature_versions", "Test 2 result (%)",
                       {"Accuracy": [a["sd"] for a in acc], "Macro F1": [f["sd"] for f in f1]}, **kw)
        made.append("feature_versions")
        captions["feature_versions"] = ("Feature version 1 (hand shapes) vs 2 (hand shapes + movement): Test 2 mean ± SD "
                                        "across rounds, same seed and settings.")
        summary += ["## Feature versions (Test 2)", "",
                    f"- v1: accuracy {_ms(acc[0])}, macro F1 {_ms(f1[0])} (run {fv[1]['run_id']}).",
                    f"- v2: accuracy {_ms(acc[1])}, macro F1 {_ms(f1[1])} (run {fv[2]['run_id']}).",
                    "- Not chosen automatically; with few signers the difference may be within the SD.", ""]
    else:
        missing.append("v1 vs v2 figure: run Test 2 with Features = Both (same seed and settings).")

    # --- 6. live test -----------------------------------------------------------------------------------
    ctx.progress(0.75, "Live test")
    att = live.read_attempts(paths.live_tests / f"{category}.csv")
    live_acc = None
    if not att.empty:
        g = att.groupby("target")["correct"].mean()
        G.bars(list(g.index), list(g.values), figs / "live_accuracy", "Live accuracy (%)", "Target sign", line=0.85,
               line_label="85 % target", **kw)
        G.histogram(att["response_time_ms"].dropna().values, figs / "response_time", "Response time (ms)",
                    line=TARGET_MS, line_label="1-second target", ylabel="Attempts (count)", **kw)
        hand = att.assign(h=att["tester_hand"].replace("", "not recorded")).groupby("h")["correct"].mean()
        G.bars([f"{k.capitalize()}-handed" if k in ("right", "left") else k for k in hand.index], list(hand.values),
               figs / "tester_hand", "Live accuracy (%)", "Tester", **kw)
        made += ["live_accuracy", "response_time", "tester_hand"]
        captions.update({
            "live_accuracy": "Live test: accuracy per target sign (an attempt is correct when the top guess is the target "
                             "with ≥ 70 % confidence); dashed line = 85 % target.",
            "response_time": "Live test: response time from the end of the sign window to the prediction; dashed line = "
                             "1 second.",
            "tester_hand": "Live test: accuracy of right- and left-handed testers."})
        live_acc = float(att["correct"].mean())
        tables["live_summary"] = pd.DataFrame(
            [{"Sign": t, "Attempts": len(x), "Accuracy": _pct(x["correct"].mean()),
              "Mean response (ms)": f"{x['response_time_ms'].mean():.0f}"} for t, x in att.groupby("target")]
            + [{"Sign": "All", "Attempts": len(att), "Accuracy": _pct(live_acc),
                "Mean response (ms)": f"{att['response_time_ms'].mean():.0f}"}])
        summary += ["## Live test", "", f"- Live accuracy {_pct(live_acc)} over {len(att)} attempts by "
                    f"{att['tester'].nunique()} tester(s); mean response {att['response_time_ms'].mean():.0f} ms, "
                    f"{_pct((att['response_time_ms'] <= TARGET_MS).mean(), 0)} within 1 second (models: "
                    f"{', '.join(sorted(set(att['model_run_id']) - {''})) or 'not recorded'}).",
                    "- By tester hand: " + ", ".join(f"{k or 'not recorded'} {_pct(v)}" for k, v in hand.items()) + ".",
                    ""]
    else:
        missing.append("Live test figures: run the live test in Test mode (step 5).")

    # --- 7. benchmark -------------------------------------------------------------------------------------
    if r2:
        names = ["HUDYAT\nTest 2", f"SENYAS\ntesting"]
        vals = [r2["summary"]["accuracy"]["mean"], SENYAS["test_accuracy"]]
        errs = [r2["summary"]["accuracy"]["sd"], None]
        hl = [True, False]
        if live_acc is not None:
            names += ["HUDYAT\nlive", "SENYAS\nlive"]
            vals += [live_acc, SENYAS["live_accuracy"]]
            errs += [None, None]
            hl += [True, False]
        G.bars(names, vals, figs / "benchmark", "Accuracy (%)", errors=errs, highlight=hl, **kw)
        made.append("benchmark")
        captions["benchmark"] = (f"HUDYAT compared with the SENYAS study ({SENYAS['source']}). HUDYAT's testing number "
                                 "is the leave-one-signer-out mean ± SD (new people); the studies' test protocols "
                                 "differ.")
        summary += ["## Benchmark", "", f"- SENYAS: {SENYAS['source']}.",
                    f"- HUDYAT Test 2 accuracy {_ms(r2['summary']['accuracy'])}"
                    + (f"; live accuracy {_pct(live_acc)}." if live_acc is not None else "; no live test yet."), ""]

    # --- files -----------------------------------------------------------------------------------------
    ctx.progress(0.9, "Tables and summary")
    md = [f"# Tables: {category}", ""]
    for name, df in tables.items():
        df.to_csv(tabs / f"{name}.csv", index=False, quoting=csv.QUOTE_MINIMAL, encoding="utf-8")
        md += [f"## {name.replace('_', ' ').capitalize()}", "", _table_md(df), ""]
    (tabs / "tables.md").write_text("\n".join(md), encoding="utf-8")
    cap = ["# Suggested figure captions", ""]
    for i, name in enumerate(made, 1):
        cap += [f"**Figure {i}** (`{name}`). {captions.get(name, '')}", ""]
    (out / "captions.md").write_text("\n".join(cap), encoding="utf-8")
    if missing:
        summary += ["## Not made yet", ""] + [f"- {m}" for m in missing] + [""]
    summary += ["## Still needs real data", "", "- Signers S4–S7 (more Test 2 rounds).",
                "- `none` clips, so the model can say “not a sign”.",
                "- Real left-handed testers (the mirrored clips only simulate them).", ""]
    (out / "results_summary.md").write_text("\n".join(summary), encoding="utf-8")
    meta = {"category": category, "created": datetime.now().isoformat(timespec="seconds"),
            "runs": {k: (v["run_id"] if v else None) for k, v in runs.items()}, "figures": made, "missing": missing,
            "senyas": SENYAS}
    (out / "paper.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    zp = out.parent / "paper.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(out).as_posix())
    final_zip = out / "paper.zip"
    shutil.move(str(zp), final_zip)
    msg = f"Made {len(made)} figure(s) and {len(tables)} table(s) for {category}."
    if missing:
        msg += f" {len(missing)} item(s) need more data (see the page)."
    ctx.log(msg)
    return {"message": msg, "figures": made, "missing": missing, "zip": str(final_zip)}


def run(ctx, category: str) -> dict:
    return generate(ctx, category)
