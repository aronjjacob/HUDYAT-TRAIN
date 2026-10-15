"""Results for the paper: figures (300 dpi PNG + PDF), tables (CSV + Markdown), captions, summary, ZIP."""

import json
import zipfile

import pytest
from PIL import Image

from trainer import experiments as E
from trainer import live, paper
from trainer import settings as cfg

from test_experiments import Ctx, FakeFit, env  # noqa: F401  (fixture)


@pytest.fixture
def runs(env):
    E.run(Ctx(), "random", "cat", {"seed": 1, "feature_version": 1}, fit=FakeFit())
    r1 = E.run(Ctx(), "loso", "cat", {"seed": 1, "feature_version": 1}, fit=FakeFit())
    r2 = E.run(Ctx(), "loso", "cat", {"seed": 1, "feature_version": 2}, fit=FakeFit())
    return r1, r2


def test_generate_without_live_data_lists_what_is_missing(runs):
    out = paper.generate(Ctx(), "cat")
    d = cfg.Paths().paper
    for name in ("dataset_clips", "detection_rate", "test1_confusion", "test1_recall", "test1_curves",
                 "test2_round_accuracy", "test2_recall", "test2_confusion", "test2_curves", "handedness",
                 "feature_versions", "benchmark"):
        png, pdf = d / "figures" / f"{name}.png", d / "figures" / f"{name}.pdf"
        assert png.exists() and pdf.exists(), name
        with Image.open(png) as im:
            dpi = im.info.get("dpi", (0, 0))
            assert round(dpi[0]) == 300 and im.width >= 2 * 300            # at least 2 inches at print size
    assert any("live" in m.lower() for m in out["missing"])
    assert not (d / "figures" / "live_accuracy.png").exists()


def test_tables_summary_captions_and_zip(runs):
    paths = cfg.Paths()
    live.save_attempt(paths, "cat", "T1", "right", "a", "a", 0.9, True, 300, "final-cat-1", 2)
    live.save_attempt(paths, "cat", "T2", "left", "b", "c", 0.8, False, 1300, "final-cat-1", 2)
    out = paper.generate(Ctx(), "cat")
    d = paths.paper
    for t in ("per_round", "summary_mean_sd", "per_sign", "handedness", "live_summary", "dataset_summary"):
        assert (d / "tables" / f"{t}.csv").exists(), t
    md = (d / "tables" / "tables.md").read_text(encoding="utf-8")
    assert "| Test signer |" in md and "± " in md
    summary = (d / "results_summary.md").read_text(encoding="utf-8")
    assert r_id(runs[1]) in summary and "SENYAS" in summary and "Live accuracy" in summary
    caps = (d / "captions.md").read_text(encoding="utf-8")
    assert "test2_recall" in caps and "Figure" in caps
    for name in ("live_accuracy", "response_time", "tester_hand"):
        assert (d / "figures" / f"{name}.png").exists()
    with zipfile.ZipFile(out["zip"]) as z:
        names = z.namelist()
    assert "results_summary.md" in names and "figures/test2_recall.pdf" in names
    meta = json.loads((d / "paper.json").read_text())
    assert meta["runs"]["test2"] == r_id(runs[1])                          # the newest finished Test 2
    assert meta["runs"]["feature_v1"] == r_id(runs[0]) and meta["runs"]["feature_v2"] == r_id(runs[1])


def r_id(r):
    return r["run_id"]


def test_senyas_values_are_editable_constants_with_a_source():
    assert paper.SENYAS["test_accuracy"] == 0.92 and paper.SENYAS["live_accuracy"] == 0.86
    assert "Oropesa" in paper.SENYAS["source"] and "2024" in paper.SENYAS["source"]


def test_nothing_to_show_without_runs(env):
    out = paper.generate(Ctx(), "cat")
    assert any("Test 2" in m for m in out["missing"])
