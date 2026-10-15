"""Step 6: Results for the paper (figures and tables). Filled in by trainer/paper.py."""

from __future__ import annotations

from . import data_source, state
from .common import banner, page_header


def render(snap: state.Snapshot) -> None:
    page_header("Step 6", "Results for the paper",
                "Collects publication-ready figures and tables of your tests and live tests.")
    if not snap.ok:
        data_source.missing(snap)
        return
    banner("info", "Coming in the next build step.")
