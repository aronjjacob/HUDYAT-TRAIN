"""What exists on disk, the state of each of the 6 steps (done / ready / locked), and the category picker."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import streamlit as st

from trainer import dataset as ds
from trainer import settings as cfg

STEPS = [("data", "Data"), ("preprocess", "Preprocess"), ("test", "Test the model"), ("final", "Final model"),
         ("live", "Live test"), ("paper", "Results for the paper")]
DONE, READY, LOCKED = "done", "ready", "locked"


def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0


@st.cache_data(show_spinner=False, max_entries=8)
def _metadata(data_dir: str, _mt: float) -> pd.DataFrame:
    return ds.read_metadata(Path(data_dir))


@st.cache_data(show_spinner=False, max_entries=8)
def _signs(data_dir: str, _mt: float) -> list[ds.Sign]:
    return ds.load_signs(Path(data_dir))


@st.cache_data(show_spinner=False, max_entries=8)
def _hands(data_dir: str, _mt: float, _mt2: float) -> dict[str, str]:
    return ds.clip_hands(Path(data_dir))


def metadata(data_dir: Path) -> pd.DataFrame:
    return _metadata(str(data_dir), _mtime(data_dir / "dataset" / "metadata.csv")).copy()


def signs(data_dir: Path) -> list[ds.Sign]:
    return _signs(str(data_dir), _mtime(data_dir / "signs.csv"))


def clip_hands(data_dir: Path) -> dict[str, str]:
    return _hands(str(data_dir), _mtime(data_dir / "dataset" / "metadata.csv"), _mtime(data_dir / "signers.csv"))


def kept_rows(data_dir: Path, include_static: bool = False) -> pd.DataFrame:
    """Same rule as trainer.dataset.kept_rows, from the cached metadata."""
    df = metadata(data_dir)
    if df.empty or "signer" not in df.columns:
        return df
    ours = df["signer"].isin(cfg.SIGNERS)
    if "split" in df.columns:                           # uploaded photo data: no signers
        ours |= df["split"].isin(ds.SPLIT_NAMES)
    df = df[ours & (df["status"] == "kept")]
    if "expert_status" in df.columns:
        df = df[df["expert_status"] != "rejected"]
    return df[df["category"].isin(ds.extract_categories(signs(data_dir), include_static))].copy()


@dataclass
class Snapshot:
    settings: dict
    paths: cfg.Paths
    data_dir: Path | None
    problems: list[str]
    signs: list = field(default_factory=list)
    kept: pd.DataFrame = field(default_factory=pd.DataFrame)
    index: pd.DataFrame = field(default_factory=pd.DataFrame)
    n_todo: int = 0                    # clips to extract (new, failed, or in the old 128 format)
    n_old: int = 0                     # of those: extracted before v2
    n_rich: int = 0                    # samples ready for the tests
    model_cats: list[str] = field(default_factory=list)
    runs: list[dict] = field(default_factory=list)
    finals: list[str] = field(default_factory=list)       # categories with a final model (v2)
    exported: list[str] = field(default_factory=list)
    live_cats: list[str] = field(default_factory=list)
    photos: bool = False               # uploaded photo dataset: no signers, Test 1 only
    name: str = ""

    @property
    def ok(self) -> bool:
        return not self.problems

    @property
    def signers(self) -> list[str]:
        if self.kept.empty:
            return []
        from trainer.splits import signer_order
        return signer_order(g for g in self.kept["signer"] if g in cfg.SIGNERS)


def snapshot() -> Snapshot:
    s = cfg.load_settings()
    paths = cfg.Paths(s)
    d = cfg.data_dir(s)
    snap = Snapshot(s, paths, d, cfg.check_data_dir(d))
    if snap.problems:
        return snap
    try:
        snap.signs = signs(d)
        snap.kept = kept_rows(d)
    except Exception as e:  # noqa: BLE001 - unreadable csv -> plain message
        snap.problems = [f"Could not read the data folder: {e}"]
        return snap
    snap.model_cats = ds.model_categories(snap.signs)
    snap.photos = not snap.kept.empty and not snap.kept["signer"].isin(cfg.SIGNERS).any()
    snap.name = cfg.import_name(d) or "HAND TRACKER recordings"
    snap.index = ds.read_index(paths)
    rich = set()
    if not snap.index.empty:
        ok = snap.index[(snap.index["status"] != ds.STATUS_FAILED) & (snap.index["format"] == ds.SAMPLE_FORMAT)]
        rich = {f for f in ok["file"] if (paths.work / f).exists()}
        old = snap.index[(snap.index["status"] != ds.STATUS_FAILED) & (snap.index["format"] != ds.SAMPLE_FORMAT)]
        old_files = set(old["file"])
    else:
        old_files = set()
    if not snap.kept.empty:
        files = [ds.npy_rel_path(r) for _, r in snap.kept.iterrows()]
        snap.n_todo = sum(f not in rich for f in files)
        snap.n_old = sum(f in old_files for f in files)
        snap.n_rich = len(files) - snap.n_todo
    from trainer.experiments import list_runs
    from trainer.train import model_exists
    snap.runs = list_runs(paths)
    snap.finals = [c for c in snap.model_cats
                   if model_exists(paths, c) and (paths.model_dir(c) / "preprocess.json").exists()]
    snap.exported = [c for c in snap.finals if (paths.model_dir(c) / "tfjs" / "model.json").exists()]
    snap.live_cats = sorted(p.stem for p in paths.live_tests.glob("*.csv")) if paths.live_tests.exists() else []
    return snap


def step_states(snap: Snapshot) -> dict[str, tuple[str, str]]:
    """{step: (state, short reason)}."""
    if not snap.ok:
        return {k: (LOCKED, "Choose the dataset first.") for k, _ in STEPS}
    out: dict[str, tuple[str, str]] = {}
    has = not snap.kept.empty
    out["data"] = (DONE, "") if has else (READY, "Nothing recorded yet.")
    if not has:
        out["preprocess"] = (LOCKED, "No kept clips yet.")
    elif snap.n_todo:
        out["preprocess"] = (READY, f"{snap.n_todo} clip(s) to extract.")
    else:
        out["preprocess"] = (DONE, "")
    done_runs = [r for r in snap.runs if r["state"] == "done"]
    if not snap.n_rich:
        out["test"] = (LOCKED, "Extract landmarks first (step 2).")
    else:
        out["test"] = (DONE, "") if done_runs else (READY, "")
    if not snap.n_rich:
        out["final"] = (LOCKED, "Extract landmarks first (step 2).")
    elif snap.finals and all(c in snap.exported for c in snap.finals):
        out["final"] = (DONE, "")
    else:
        out["final"] = (READY, "" if done_runs else "Test the model first (recommended).")
    out["live"] = ((LOCKED, "Train a final model first (step 4).") if not snap.finals
                   else (DONE, "") if snap.live_cats else (READY, ""))
    figs = snap.paths.paper / "figures"
    out["paper"] = ((LOCKED, "Run a test first (step 3).") if not done_runs
                    else (DONE, "") if figs.exists() and any(figs.glob("*.png")) else (READY, ""))
    return out


def next_step(states: dict[str, tuple[str, str]]) -> str | None:
    for k, _ in STEPS:
        if states[k][0] == READY:
            return k
    return None


# ----------------------------------------------------------------------------
# One category picker per page, remembered across pages
# ----------------------------------------------------------------------------
SHARED = "shared_cat"


def pick_category(options: list[str], page: str, label: str = "Category", fmt=None, box=None,
                  help: str | None = None) -> str:
    box = box or st
    key = f"cat_{page}"
    shared = st.session_state.get(SHARED)
    if st.session_state.get(key) not in options:
        st.session_state[key] = shared if shared in options else options[0]
    kw = {"format_func": fmt} if fmt else {}
    val = box.selectbox(label, options, key=key, help=help, **kw)
    st.session_state[SHARED] = val
    return val
