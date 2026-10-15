"""The final model: every signer, a chosen run's settings, and the preprocess.json the browser app copies."""

import json

import pytest

from trainer import experiments as E
from trainer import final
from trainer import settings as cfg

from test_experiments import SIGNS, Ctx, FakeFit, env  # noqa: F401  (fixture)


def test_final_model_uses_the_runs_settings_and_every_signer(env):
    res = E.run(Ctx(), "loso", "cat", {"seed": 7, "feature_version": 2, "canonical": True, "epochs": 3},
                fit=FakeFit())
    fit = FakeFit()
    out = final.run(Ctx(), "cat", from_run=res["run_id"], fit=fit)
    assert len(fit.calls) == 1
    c = fit.calls[0]
    trained = {f.split("/")[3] for f in c["train"] + c["val"]}
    assert trained == {"S1", "S2", "S3"}                               # all signers
    assert not set(c["train"]) & set(c["val"])
    assert len(c["val"]) == 6                                         # 15 % of 12 clips per sign, stratified
    paths = cfg.Paths()
    conf = json.loads((paths.model_dir("cat") / "config.json").read_text())
    assert conf["from_run"] == res["run_id"] and conf["opts"]["seed"] == 7 and conf["feature_version"] == 2
    assert conf["input_shape"] == [32, 137] and conf["model_run_id"] == out["model_run_id"]
    assert json.loads((paths.model_dir("cat") / "labels.json").read_text()) == list(SIGNS)


def test_preprocess_json_states_everything_the_browser_needs(env):
    E.run(Ctx(), "random", "cat", {"seed": 1, "feature_version": 2, "canonical": True}, fit=FakeFit())
    run_id = E.list_runs(cfg.Paths())[0]["run_id"]
    final.run(Ctx(), "cat", from_run=run_id, fit=FakeFit())
    p = json.loads((cfg.Paths().model_dir("cat") / "preprocess.json").read_text())
    assert p["frames"] == 32 and p["stored_frame_values"] == 136
    assert p["feature_version"] == 2 and p["features_per_frame"] == 137
    assert p["handedness"]["canonical"] is True and p["handedness"]["default_hand"] == "auto"
    assert p["labels"] == list(SIGNS)
    for k in ("trim_margin_s", "trim_min_frames", "min_hand_detection_confidence", "min_hand_presence_confidence",
              "min_tracking_confidence", "confidence_threshold", "live_window", "model_run_id", "contract"):
        assert k in p


def test_final_without_a_run_uses_the_defaults(env):
    fit = FakeFit()
    final.run(Ctx(), "cat", fit=fit)
    conf = json.loads((cfg.Paths().model_dir("cat") / "config.json").read_text())
    assert conf["from_run"] is None and conf["feature_version"] == 1 and conf["opts"]["canonical"] is True


def test_final_refuses_a_run_of_another_category(env):
    res = E.run(Ctx(), "random", "cat", {"seed": 1}, fit=FakeFit())
    with pytest.raises(final.ds.PlainError):
        final.run(Ctx(), "other", from_run=res["run_id"], fit=FakeFit())
