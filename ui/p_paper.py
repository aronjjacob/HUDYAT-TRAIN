"""Step 6: Results for the paper: Generate figures, a gallery with downloads, tables and the summary."""

from __future__ import annotations

import json
import re

import streamlit as st

from trainer import paper

from . import data_source, state
from .common import banner, esc, job_button, job_monitor, note, page_header, section


def _captions(text: str) -> dict[str, str]:
    return {m.group(2): m.group(3).strip() for m in re.finditer(r"\*\*Figure (\d+)\*\* \(`([^`]+)`\)\. (.*)", text)}


def render(snap: state.Snapshot) -> None:
    page_header("Step 6", "Results for the paper",
                "Makes publication-ready figures (300 dpi PNG and vector PDF) and tables of one category, with a "
                "suggested caption for each figure and every key number in one summary.")
    if not snap.ok:
        data_source.missing(snap)
        return
    cats = sorted({r["category"] for r in snap.runs if r["complete"]}) or snap.model_cats
    if not cats:
        banner("info", "Nothing to show yet.", "Run a test on step 3 first.")
        return
    cat = state.pick_category(cats, "paper")
    job_button("paper", "Generate figures", ["--category", cat], None, key="pa_generate")
    job_monitor("paper")
    out = snap.paths.paper
    meta_p = out / "paper.json"
    if not meta_p.exists():
        note("Figures appear here after Generate figures. Nothing is made for data that doesn't exist yet; the page "
             "says what is missing.")
        return
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    if meta.get("category") != cat:
        banner("info", f"The figures below are of {meta.get('category')}.", f"Press Generate figures to make them for {cat}.")
    z = out / "paper.zip"
    if z.exists():
        st.download_button("Download everything (.zip)", z.read_bytes(), file_name=f"hudyat_paper_{meta['category']}.zip",
                           mime="application/zip", key="pa_zip", type="primary")
    for m in meta.get("missing", []):
        banner("warning", m)
    caps = _captions((out / "captions.md").read_text(encoding="utf-8")) if (out / "captions.md").exists() else {}
    section("Figures", "white background, one accent colour, no titles: captions go in the paper")
    figs = meta.get("figures", [])
    for i in range(0, len(figs), 2):
        cols = st.columns(2, gap="medium")
        for col, name in zip(cols, figs[i:i + 2]):
            png, pdf = out / "figures" / f"{name}.png", out / "figures" / f"{name}.pdf"
            if not png.exists():
                continue
            with col.container(border=True):
                st.image(str(png))
                st.html(f'<div class="note"><b style="color:#1A1A1A">Figure {figs.index(name) + 1}</b> '
                        f'({esc(name)}). {esc(caps.get(name, ""))}</div>')
                c1, c2 = st.columns(2)
                c1.download_button("PNG (300 dpi)", png.read_bytes(), file_name=png.name, mime="image/png",
                                   key=f"pa_png_{name}", use_container_width=True)
                if pdf.exists():
                    c2.download_button("PDF (vector)", pdf.read_bytes(), file_name=pdf.name, mime="application/pdf",
                                       key=f"pa_pdf_{name}", use_container_width=True)
    section("Tables", "CSV, and Markdown ready to paste into Word")
    md = out / "tables" / "tables.md"
    if md.exists():
        with st.expander("Show the tables"):
            st.markdown(md.read_text(encoding="utf-8"))
    section("Summary", "every key number with the run it came from")
    rs = out / "results_summary.md"
    if rs.exists():
        with st.expander("Show results_summary.md", expanded=True):
            st.markdown(rs.read_text(encoding="utf-8"))
    note(f"SENYAS benchmark values: {esc(paper.SENYAS['source'])} (constants in trainer/paper.py).")
    with st.expander("Details"):
        note(f"Folder: {esc(out)} · runs used: " + ", ".join(f"{k} {v}" for k, v in meta["runs"].items() if v))
