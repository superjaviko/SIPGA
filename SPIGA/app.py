"""Graphical interface (Streamlit) of the Egypt migration simulator.

Run:  streamlit run app.py
"""
from __future__ import annotations

import html
import io
import time

import numpy as np
import json
from pathlib import Path
import re

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from egypt_sim import (SCENARIOS, ZONE_LABELS, ZONES, Settings, build_data, check_tables, read_tables, run,
                       scenario_settings, summary_table)
from egypt_sim import agent as ai
from egypt_sim import scanner as sc
from egypt_sim import learning
from egypt_sim import summary as smry
from egypt_sim import branding
from egypt_sim.data import EMPTY_PREFIX
from egypt_sim.insights import (UPPER, Insight, fmt_people, headline, population_balance, push_drivers, run_insights,
                                scenario_insights, scenario_table, uncertainty_insights, zone_changes)
from egypt_sim.sensitivity import (METRICS, bands, final_summary, importance, monte_carlo, params_from_table,
                                   params_table, tornado)
from egypt_sim.theme import (CSS, INK_2, KEEP_IN, PUSH_OUT, ZONE_COLORS, register_plotly_template, run_color)

CREDITS = branding.load_credits()
st.set_page_config(page_title=CREDITS.get("app_name") or "Egypt Migration Simulator", page_icon="🌍", layout="wide")
register_plotly_template()
st.markdown(CSS, unsafe_allow_html=True)
if branding.main_logo(CREDITS):
    st.logo(str(branding.main_logo(CREDITS)), size="large")

# ---------------------------------------------------------------- sliders
# (key, label, min, max, step, group, help)
SLIDERS = [
    ("work_rural", "Work · rural", -2.0, 2.0, 0.1, "Economic factors (%/year)", "Job growth above (+) or below (−) the natural trend."),
    ("work_urban", "Work · urban", -2.0, 2.0, 0.1, "Economic factors (%/year)", "Job growth above (+) or below (−) the natural trend."),
    ("income_rural", "Real income · rural", -5.0, 5.0, 0.5, "Economic factors (%/year)", "Yearly change of wages."),
    ("income_urban", "Real income · urban", -5.0, 5.0, 0.5, "Economic factors (%/year)", "Yearly change of wages."),
    ("price_rural", "Bread price · rural", -5.0, 10.0, 0.5, "Economic factors (%/year)", "Yearly bread price inflation; it reduces real income."),
    ("price_urban", "Bread price · urban", -5.0, 10.0, 0.5, "Economic factors (%/year)", "Yearly bread price inflation; it reduces real income."),
    ("land_rural", "Land · rural", -5.0, 5.0, 0.5, "Economic factors (%/year)", "Yearly change of the farm margin (rural zones only)."),
    ("housing_mult", "Housing (× construction)", 0.5, 1.5, 0.05, "Economic factors (%/year)", "Multiplies the urban house construction rate."),
    ("services_rural", "Services · rural", -3.0, 3.0, 0.5, "Social factors (%/year)", "Yearly change of public services (health, schools…)."),
    ("services_urban", "Services · urban", -3.0, 3.0, 0.5, "Social factors (%/year)", "Yearly change of public services (health, schools…)."),
    ("safety_rural", "Safety · rural", -3.0, 3.0, 0.5, "Social factors (%/year)", "Yearly change of safety."),
    ("safety_urban", "Safety · urban", -3.0, 3.0, 0.5, "Social factors (%/year)", "Yearly change of safety."),
    ("abroad_pull", "Emigration pull (×)", 0.5, 1.5, 0.05, "Abroad", "Multiplies the propensity to emigrate abroad."),
    ("return_mult", "Returns (×)", 0.5, 1.5, 0.05, "Abroad", "Multiplies the return rate of emigrants."),
]
ADVANCED = [
    ("epsilon", "Epsilon (factor elasticity)", 0.0, 1.0, 0.05),
    ("epsilon_net", "EpsilonNet (networks outside)", 0.0, 1.0, 0.05),
    ("beta", "Beta (destination size in Attr)", 0.0, 1.0, 0.05),
    ("ku", "KU (unemployment response)", 0.0, 2.0, 0.05),
    ("theta_abroad", "ThetaAbroad", 0.0, 1.0, 0.05),
    ("birth_trend", "BirthTrend (%/yr change of birth rates)", -6.0, 0.0, 0.1),
    ("reclass_rate", "ReclassRate (rural→urban reclassification, 1/yr)", 0.0, 0.005, 0.0001),
]
SCENARIO_DESC = {
    1: "Current trends continue: no change in jobs, income, services or safety beyond the natural trend.",
    2: "Rural areas improve: more rural jobs, +2 %/yr rural income, land and services, safer villages, 10 % more returns.",
    3: "Conditions worsen: fewer jobs, −4 %/yr real income, less house building, worse land and safety, "
       "stronger pull abroad, fewer returns.",
}
GLOSSARY = {
    "Prop": "share of residents who move to another zone, relative to the ELMPS rate (1 = same as 2023, 1.10 = 10 % more).",
    "PropAbroad": "same idea for emigration abroad (1 = 2023 rate).",
    "Attr": "how attractive a zone is as a destination (jobs, income, housing, services, safety).",
    "Retention": "1 / PushIndex: above 1 means people are more likely to stay than in 2023.",
}


def load_scenario(s: int) -> None:
    """Same as loadScenario(s) in AnyLogic: moves the sliders to the button values."""
    base = scenario_settings(s)
    for key, *_ in SLIDERS:
        st.session_state[key] = float(getattr(base, key))
    st.session_state["scenario"] = s
    st.session_state["modified"] = False


def mark_modified() -> None:
    st.session_state["modified"] = True


if "scenario" not in st.session_state:
    load_scenario(1)
    for key, _, lo, hi, step in ADVANCED:
        st.session_state[key] = float(getattr(Settings(), key))

_ALIAS = {"abroad_rate_rural": "emig_rate_rural", "abroad_rate_urban": "emig_rate_urban",
          "abroad_initial": "emigrants_initial"}


def empty_tables() -> dict:
    """The model tables with every data input empty (the 38 inputs the Data agent fills). The model's own
    behavioural assumptions (Index* weights, lookup tables, scenarios) are kept."""
    t = read_tables()
    fields = []
    for p_ in sc.PATTERNS:
        tb, col = p_.field.split(":")
        if tb != "scalar_parameters" and col not in t[tb].columns:
            col = _ALIAS.get(col, col)
        fields.append(f"{tb}:{col}")
    return ai.blank_tables(t, fields)


if "tables" not in st.session_state:
    st.session_state["tables"] = empty_tables()      # the simulator starts with no data
    st.session_state["data_version"] = 0


@st.cache_data(show_spinner="Running the model…")
def simulate(settings_dict: dict, tables: dict) -> dict:
    return run(Settings(**settings_dict), build_data(tables))


@st.cache_data
def model_data(tables: dict):
    return build_data(tables)


# ---------------------------------------------------------------- small UI helpers
def md_bold(s: str) -> str:
    """Escapes text for HTML and turns **x** into <b>x</b>, *x* into <i>x</i>."""
    s = html.escape(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    return re.sub(r"\*(.+?)\*", r"<i>\1</i>", s)


def insight_cards(items: list[Insight], cls: str = "") -> None:
    cards = "".join(
        f'<div class="ins {cls}"><div class="tag">{html.escape(i.kind)}</div>'
        f'<div class="ttl">{md_bold(i.title)}</div><div class="txt">{md_bold(i.text)}</div></div>' for i in items)
    st.markdown(f'<div class="ins-grid">{cards}</div>', unsafe_allow_html=True)


def kpi_cards(cards: list[tuple[str, str, str, str]]) -> None:
    """cards: (label, value, delta text, hint)."""
    out = ""
    for label, value, delta, hint in cards:
        out += (f'<div class="kpi" title="{html.escape(hint)}"><div class="lbl">{html.escape(label)}</div>'
                f'<div class="val">{value}</div><div class="dlt">{delta}</div>'
                f'<div class="hint">{html.escape(hint)}</div></div>')
    st.markdown(f'<div class="kpi-row">{out}</div>', unsafe_allow_html=True)


def arrow(x: float, txt: str) -> str:
    sym = "▲" if x > 1e-9 else ("▼" if x < -1e-9 else "■")
    return f'<span class="flat">{sym} {txt}</span>'


def section(title: str, sub: str = "") -> None:
    st.markdown(f'<div class="sec">{html.escape(title)}</div>'
                + (f'<div class="sec-sub">{md_bold(sub)}</div>' if sub else ""), unsafe_allow_html=True)


def howto(text: str) -> None:
    st.markdown(f'<div class="howto">ⓘ {md_bold(text)}</div>', unsafe_allow_html=True)


def show(fig, explain: str | None = None) -> None:
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
    if explain:
        howto(explain)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    run_clicked = st.button("▶ Run simulation", type="primary", width="stretch")
    animate_on = st.checkbox("Animate the results when running", value=True,
                             help="The numbers and a population chart move through the simulated years (about 3 s).")
    replay = st.button("⟲ Replay the animation", width="stretch")
    auto = st.checkbox("Auto-run when inputs change", value=False,
                       help="Ticked: results update at once when you move a slider or edit data. "
                            "Unticked: results update only when you press Run (like AnyLogic).")
    st.header("Scenario")
    c1, c2, c3 = st.columns(3)
    for col, s in zip((c1, c2, c3), (1, 2, 3)):
        col.button(f"S{s}", on_click=load_scenario, args=(s,), width="stretch",
                   type="primary" if st.session_state["scenario"] == s else "secondary",
                   help=f"{SCENARIOS[s][0]}: {SCENARIO_DESC[s]}")
    name = SCENARIOS[st.session_state["scenario"]][0]
    st.markdown(f"**{name}**" + (" *(modified)*" if st.session_state.get("modified") else ""))
    st.markdown(f'<div class="scn-desc">{SCENARIO_DESC[st.session_state["scenario"]]}</div>', unsafe_allow_html=True)
    st.button("↺ Reset sliders to scenario", on_click=load_scenario, args=(st.session_state["scenario"],))

    group = None
    for key, label, lo, hi, step, grp, hlp in SLIDERS:
        if grp != group:
            st.subheader(grp)
            group = grp
        st.slider(label, lo, hi, step=step, key=key, on_change=mark_modified, help=hlp)

    with st.expander("Advanced"):
        for key, label, lo, hi, step in ADVANCED:
            st.slider(label, lo, hi, step=step, key=key, format="%.4f" if step < 0.001 else None)
        years = st.slider("Horizon (years from 2023)", 1, 30, 5)
        dt = st.select_slider("Time step dt (years)", options=[0.1, 0.05, 0.02, 0.01, 0.005], value=0.01)
        compat = st.checkbox("Replicate current .alp (BirthRateUrban = rural rate)", value=False,
                             help="In AnyLogic, BirthRateUrban reads the birth_rate_rural column. "
                                  "Tick it (and set BirthTrend and ReclassRate to 0, and load the files in data/alp_reference) to get exactly the AnyLogic numbers.")
    compare = st.toggle("Compare S1, S2 and S3 in the charts", value=False,
                        help="Draws the three scenarios on the same charts in every tab.")
    _dev = branding.developer_line(CREDITS)
    if _dev or CREDITS.get("project"):
        st.markdown(f'<div class="sb-credits">{html.escape(CREDITS.get("project") or "")}'
                    + (f"<br>Developed by {html.escape(_dev)}" if _dev else "") + "</div>", unsafe_allow_html=True)

_logo_strip = branding.logo_strip_html(CREDITS)
if _logo_strip:
    st.markdown(_logo_strip, unsafe_allow_html=True)

hero = st.empty()
HERO_DESC = ("A system dynamics model of how people move in Egypt: between rural and urban areas of five zones and "
             "abroad, from 2023 onward. Built on ELMPS 2023 and CAPMAS data, it compares push-pull scenarios "
             "(S1 Continuity, S2 Rural Resilience, S3 Problematic) and shows what drives migration and how uncertain "
             "the results are.")
HERO_TOP = f'<div class="hero"><h1>Egypt Migration Simulator</h1><p>{HERO_DESC}</p>'
notice = st.empty()
kpi_box = st.container()
kpi_slot = kpi_box.empty()
anim_slot = kpi_box.empty()
TAB_NAMES = ["🤖 Data agent", "Overview", "Drivers", "Population", "Push-pull", "Migration", "Abroad", "Housing",
             "Uncertainty", "Table", "Download", "Input data", "About"]
tabs = dict(zip(TAB_NAMES, st.tabs(TAB_NAMES)))
with tabs["About"]:
    branding.render_about(st, CREDITS)
_footer = branding.footer_html(CREDITS)
if _footer:
    st.markdown(_footer, unsafe_allow_html=True)

# ---------------------------------------------------------------- AI data agent (rendered before Input data: it can change the tables)
@st.cache_resource(show_spinner=False, max_entries=10)   # resource: no extra copy of big tables in memory
def load_source_cached(name: str, data: bytes) -> ai.Source:
    return ai.load_source(name, data)


def _source_row(s: ai.Source) -> dict:
    if s.kind == "table":
        size = "; ".join(f"{sh}: {len(df):,} × {len(df.columns)}" for sh, df in s.frames.items())
    else:
        size = f"{len(s.pages)} pages"
    return {"file": s.name, "type": s.kind, "content (rows × columns)": size, "note": s.note}


with tabs["🤖 Data agent"]:
    mem: dict = st.session_state.setdefault("agent_memory", learning.load())
    srcs: dict = st.session_state.setdefault("agent_sources", {})
    tables_now = st.session_state["tables"]
    scan_res = st.session_state.get("scan")
    n_pat = len(sc.PATTERNS)
    n_learn = len(mem["confirmed"]) + len(mem["rejected"])
    n_ok_hero = int(scan_res["summary"].status.isin(["found", "derived"]).sum()) if scan_res else 0
    stage = 1 if not srcs else 2 if not scan_res else 3 if not st.session_state.get("agent_ran") else 4

    def _step(i, txt):
        cls = "done" if i < stage else "now" if i == stage else ""
        return f'<span class="step {cls}">{"✓ " if i < stage else ""}{i} · {txt}</span>'
    st.markdown(
        '<div class="agent-hero"><h2>🤖 Data agent</h2>'
        f'<p>Drop your data files (FAOSTAT, World Bank, CAPMAS, ELMPS… Excel, CSV, PDF, Stata). The agent looks for the '
        f'<b>{n_pat} inputs</b> the simulation needs, converts and checks them, fills the model and tells you what is '
        f'still missing. Mark its answers as correct or wrong: it remembers, and gets better with every file.</p>'
        f'<div class="steps">{_step(1, "Files")}{_step(2, "Scan")}{_step(3, "Review & teach")}{_step(4, "Run")}</div>'
        f'<div style="margin-top:10px">'
        f'<span class="chip">📄 <b>{len(srcs)}</b> files</span>'
        f'<span class="chip">🎯 <b>{n_ok_hero}/{n_pat}</b> inputs found</span>'
        f'<span class="chip">🎓 <b>{n_learn}</b> things learned</span></div></div>',
        unsafe_allow_html=True)

    def do_scan(src_list, ai_map=None, ai_log="", only_empty=False, ins_low=False, base=None):
        """Scan + insert. base: the tables before the scan (kept for Undo)."""
        profs = [pr_ for s_ in src_list for pr_ in sc.profiles_from_source(s_)]
        summ, best = sc.scan(src_list, ai_map=ai_map, profs=profs, memory=mem)
        base = base if base is not None else st.session_state["tables"]
        new_tables, n_cells, derived = sc.apply_scan(base, best, only_empty=only_empty,
                                                     min_conf="low" if ins_low else "medium")
        summ = sc.mark_derived(summ, derived)
        summ.insert(3, "inserted", [("yes" if (r.status in ("found", "derived") or str(r.status).startswith("partial"))
                                     and (ins_low or r.confidence != "low") else
                                     "no (low confidence)" if r.confidence == "low" else "no")
                                    for r in summ.itertuples()])
        st.session_state["scan_undo"] = {k: v.copy() for k, v in base.items()}
        st.session_state["tables"] = new_tables
        st.session_state["data_version"] += 1
        pairs = {f: ([(f, m.label)] if m.label else list(m.inputs)) for f, m in best.items()}
        st.session_state["scan"] = {"summary": summ, "cells": n_cells, "ai_log": ai_log, "ai_map": ai_map,
                                    "pairs": pairs, "opts": (only_empty, ins_low)}
        st.session_state.pop("agent_ran", None)

    c_files, c_scan = st.columns([3, 2], gap="large")
    # ---- 1. files
    with c_files:
        st.markdown("#### 1 · Drop your files")
        av = st.session_state.setdefault("agent_up_v", 0)
        ups = st.file_uploader("Drop files here", accept_multiple_files=True, key=f"agent_up_{av}",
                               type=[e.lstrip(".") for e in ai.SUPPORTED], label_visibility="collapsed",
                               help="Online app: up to 200 MB per file. Very big tables (e.g. survey microdata .dta) "
                                    "are read only in part (geography, weights and model-related columns) so the "
                                    "app does not run out of memory.")
        errs = []
        new_files = []
        for f in ups or []:                     # files are read and checked as soon as they are dropped
            if f.name not in srcs:
                try:
                    srcs[f.name] = load_source_cached(f.name, f.getvalue())
                    new_files.append(f.name)
                except Exception as e:  # noqa: BLE001
                    errs.append(f"**{f.name}** could not be read: {e}")
        if errs:
            st.session_state["agent_load_errors"] = errs
        if new_files:                           # analysed only when "Scan files" is pressed
            st.session_state.setdefault("pending_scan", []).extend(new_files)
        for e_ in st.session_state.get("agent_load_errors", []):
            st.error(e_)
        if srcs:
            verdicts = st.session_state.setdefault("file_verdicts", {})
            rows_ = []
            for s_ in srcs.values():
                v_ = verdicts.get(s_.name)
                r_ = _source_row(s_)
                r_["relevant?"] = ("✅ yes" if v_["verdict"] == "relevant" else "⚠ weak" if v_["verdict"] == "weak"
                                   else "❌ no") if v_ else "⏳ not scanned yet"
                r_["inputs found"] = len(v_["found"]) if v_ else None
                rows_.append(r_)
            st.dataframe(pd.DataFrame(rows_), hide_index=True, width="stretch",
                         column_order=["relevant?", "file", "inputs found", "type", "content (rows × columns)"])
            for s_ in srcs.values():
                if s_.note:
                    st.info(f"**{s_.name}**: {s_.note}")
            if st.button("Remove all files"):
                srcs.clear()
                st.session_state["agent_load_errors"] = []
                st.session_state["file_verdicts"] = {}
                st.session_state["pending_scan"] = []
                st.session_state["agent_up_v"] += 1
                st.rerun()
        else:
            st.caption("No files yet.")
        if st.button("📦 Add the model's own data files (ELMPS 2023 / CAPMAS)",
                     help="Adds data/parametros_zonas_anylogic.xlsx and data/escenarios_push_pull.xlsx as sources: "
                          "a scan of these two files fills all inputs."):
            d_ = Path(__file__).resolve().parent / "data"
            for fn in ("parametros_zonas_anylogic.xlsx", "escenarios_push_pull.xlsx"):
                srcs[fn] = load_source_cached(fn, (d_ / fn).read_bytes())
                st.session_state.setdefault("pending_scan", []).append(fn)
            st.rerun()

    # ---- 2. scan
    with c_scan:
        st.markdown("#### 2 · Let the agent scan them")
        use_ai = st.toggle("🧠 Also recognise parameters by meaning (AI)", value=False,
                           help="One quick call: an AI model reads the column names and indicator labels of your files "
                                "(not the data) and says which one is each parameter, e.g. 'Tasa natalidad (x1000)' = "
                                "birth rate. Its answers are verified by fixed rules before they are used.")
        scan_clicked = st.button("🔎 Scan files", type="primary", disabled=not srcs, width="stretch")
        with st.expander("⚙ Options"):
            ins_mode = st.radio("Insert", ["Replace with the values found", "Fill only empty cells"],
                                help="Replace: the values found in your files replace the current ones (Undo restores them).")
            ins_low = st.checkbox("Also insert low-confidence values", value=False,
                                  help="Low confidence = national totals split with the current zone shares, proxies, or "
                                       "AI matches whose reason does not quote the label. They are always shown; by "
                                       "default they are not written into the input data.")
            st.markdown("**AI engine**")
            claude_key_found = bool(ai.claude_key(st.secrets))
            ollama_url = ai.configure_ollama(st.secrets)     # OLLAMA_URL in Secrets = tunnel to your PC
            if "ai_engine_default" not in st.session_state:
                # Ollama if it answers (on your PC, or through the tunnel in OLLAMA_URL); otherwise Claude
                st.session_state["ai_engine_default"] = 0 if ai.ollama_available(ollama_url) else 1
            provider = st.radio("Engine", ["Ollama (free, local)", "Claude API (paid)"], horizontal=True,
                                index=st.session_state["ai_engine_default"],
                                label_visibility="collapsed",
                                help="Ollama runs an open model on this PC: free, data stay here, less accurate. "
                                     "Claude: most accurate, needs an API key with credit.")
            local = provider.startswith("Ollama")
            a_url = ollama_url
            if local:
                a_model = st.selectbox("Local model", ai.OLLAMA_MODELS, index=0, accept_new_options=True,
                                       help="Download it first in a terminal: ollama pull qwen3.5:9b.")
                shown_url = st.text_input("Ollama address", ai.public_url(ollama_url),
                                      help="http://localhost:11434 on your PC. Online: the tunnel address to your PC "
                                           "(set OLLAMA_URL in the app's Settings → Secrets so you don't retype it).")
                a_url = ollama_url if shown_url == ai.public_url(ollama_url) else shown_url
                a_effort = "high"
                if st.button("🔌 Test Ollama"):
                    import urllib.error
                    with st.spinner(f"Asking {a_model}…"):
                        try:
                            secs, reply = ai.ollama_ping(a_url, a_model)
                            st.success(f"Ollama works: {a_model} answered “{reply[:60]}” in {secs:.1f} s.")
                        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
                            st.error(ai.ollama_error_text(e, a_url, a_model))
            else:
                a_model = st.selectbox("Claude model", ai.MODELS, index=0)
                a_effort = st.selectbox("Effort (deep search)", ["low", "medium", "high", "xhigh"], index=2)
            import os
            key_env = claude_key_found or bool(os.environ.get("ANTHROPIC_AUTH_TOKEN"))
            a_key = "" if (key_env or local) else st.text_input(
                "Anthropic API key", type="password",
                help="Not needed if ANTHROPIC_API_KEY is in the app's Secrets (Streamlit Cloud) or in the environment, "
                     "or you ran `ant auth login`. A pasted key stays in this session only.")
            if not local:
                if key_env:
                    st.caption("✓ Claude API key found (Secrets or environment).")
                elif not ai.claude_credentials_available(a_key):
                    st.caption("No Claude API key yet: add ANTHROPIC_API_KEY in Settings → Secrets (online) "
                               "or paste one above.")
        st.caption(f"Without AI the scan takes seconds. It uses the {len(mem['confirmed'])} mappings you confirmed "
                   f"and avoids the {len(mem['rejected'])} you marked wrong.")
    pending_new = [n_ for n_ in st.session_state.get("pending_scan", []) if n_ in srcs]
    if pending_new and not scan_clicked:
        st.info(f"📥 {len(dict.fromkeys(pending_new))} new file(s) ready. Press **🔎 Scan files** to analyse them.")
    auto_new = pending_new if scan_clicked else []
    if scan_clicked:
        st.session_state["pending_scan"] = []
    if auto_new:
        # 1) verdict for each new file, on its own
        with st.spinner("Checking the new files…"):
            verd = st.session_state.setdefault("file_verdicts", {})
            for n_ in dict.fromkeys(auto_new):
                try:
                    verd[n_] = sc.file_verdict(srcs[n_], memory=mem)
                except Exception as e:  # noqa: BLE001
                    verd[n_] = {"verdict": "not relevant", "reason": f"The file could not be analysed: {e}",
                                "found": [], "rejected": [], "topics": []}
                try:                              # plain-language summary, by fixed rules (no AI)
                    verd[n_]["facts"] = smry.facts(srcs[n_], verd[n_])
                    verd[n_]["summary"] = smry.rule_summary(verd[n_]["facts"])
                except Exception:  # noqa: BLE001 - the summary must never stop the scan
                    verd[n_]["summary"] = ""
        st.session_state["last_new_files"] = list(dict.fromkeys(auto_new))
    if scan_clicked:
        src_list = list(srcs.values())
        before_tables = {k: v.copy() for k, v in st.session_state["tables"].items()}
        ai_map, ai_log = None, ""
        if use_ai:
            with st.spinner(f"The AI ({a_model}) is reading the labels of your files…"):
                try:
                    client = None
                    if not local:
                        if not ai.claude_credentials_available(a_key):
                            raise ValueError(ai.NO_CLAUDE_KEY_TEXT)
                        import anthropic
                        client = anthropic.Anthropic(api_key=a_key) if a_key else anthropic.Anthropic()
                    profs_ = [pr_ for s_ in src_list for pr_ in sc.profiles_from_source(s_)]
                    ai_map, ai_log = sc.ai_recognise(profs_, [p_.field for p_ in sc.PATTERNS],
                                                     engine="ollama" if local else "claude", model=a_model,
                                                     url=a_url, client=client, memory=mem)
                    # the AI also rewrites the summary of each new file (names, labels and statistics only)
                    for n_ in st.session_state.get("last_new_files", []):
                        v_ = st.session_state["file_verdicts"].get(n_)
                        if not v_ or not v_.get("facts"):
                            continue
                        try:
                            v_["summary_ai"] = smry.ai_summary(srcs[n_], v_["facts"],
                                                               engine="ollama" if local else "claude",
                                                               model=a_model, url=a_url, client=client)
                        except Exception:  # noqa: BLE001 - keep the rule-based summary
                            v_["summary_ai"] = ""
                except Exception as e:  # noqa: BLE001
                    if local and not isinstance(e, ValueError):
                        why = ai.ollama_error_text(e, a_url, a_model)
                    elif isinstance(e, ValueError):
                        why = str(e)
                    else:
                        why = ai.claude_error_text(e)
                    ai_log = f"AI recognition failed, keyword matches only. {why}"
        with st.spinner("Scanning…"):
            do_scan(src_list, ai_map, ai_log, ins_mode.startswith("Fill"), ins_low)
        st.session_state["scan"]["changes"] = sc.table_changes(before_tables, st.session_state["tables"],
                                                               st.session_state["scan"]["summary"])
        st.session_state["scan"]["new_files"] = st.session_state.pop("last_new_files", [])
        st.rerun()

    # ---- report: verdict on the new files and what changed
    if scan_res and (scan_res.get("new_files") or scan_res.get("changes") is not None):
        verd = st.session_state.get("file_verdicts", {})
        chg = scan_res.get("changes")
        with st.container(border=True):
            st.markdown("#### 📋 Agent report")
            for n_ in scan_res.get("new_files", []):
                v_ = verd.get(n_)
                if not v_:
                    continue
                head = {"relevant": "✅ **{}** has data for the simulation",
                        "weak": "⚠ **{}** has only rough data for the simulation",
                        "not relevant": "❌ **{}** has no data the simulation can use"}[v_["verdict"]].format(n_)
                box = st.success if v_["verdict"] == "relevant" else st.warning if v_["verdict"] == "weak" else st.error
                box(head)
                text_ = v_.get("summary_ai") or v_.get("summary")
                if text_:
                    with st.container(border=True):
                        st.markdown(("##### 📄 What is in this file" +
                                     (" · *written by the AI*" if v_.get("summary_ai") else "")) + "\n\n" + text_)
                lines = [v_["reason"]]
                if v_["found"]:
                    lines.append("Inputs in this file: " + ", ".join(
                        f"**{f_.split(':')[1]}**" + (" (low)" if c_ == "low" else "") for f_, _, c_, _ in v_["found"]))
                with st.expander("Technical details of the check"):
                    st.markdown("  \n".join(lines))
                if v_["rejected"]:
                    with st.expander(f"Why {len(v_['rejected'])} possible matches in {n_} were not used"):
                        for t_ in v_["rejected"]:
                            st.markdown(f"- {t_[:400]}")
            if chg is not None:
                n_new = int((chg["change"] == "new").sum())
                n_chg = int((chg["change"] == "changed").sum())
                if chg.empty:
                    st.info("**Updates:** no input value changed with this scan (the values were already the same, or "
                            "nothing new was found).")
                else:
                    params_ = chg["parameter"].nunique()
                    st.markdown(f"**Updates:** {params_} inputs updated · **{n_new}** cells filled for the first time · "
                                f"**{n_chg}** values changed")
                    show_c = chg.copy()
                    fmt_ = lambda x: f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.6g}"  # noqa: E731
                    show_c["before"] = show_c["before"].map(lambda x: "empty" if x is None or pd.isna(x) else fmt_(x))
                    show_c["after"] = show_c["after"].map(fmt_)
                    st.dataframe(show_c, hide_index=True, width="stretch",
                                 column_config={"file": st.column_config.TextColumn("from file")})
                miss_ = scan_res["summary"]
                n_still = int((~(miss_.status.isin(["found", "derived"]) | miss_.status.str.startswith("partial"))).sum())
                st.caption(f"Still missing after this scan: {n_still} of {len(miss_)} inputs."
                           + (" See **Still missing** below for which files to add." if n_still else ""))

    # ---- 3. review and teach
    if scan_res:
        summ = scan_res["summary"]
        st.markdown("#### 3 · Review what the agent found, and teach it")
        n_found = int(summ.status.isin(["found", "derived"]).sum())
        n_part = int(summ.status.str.startswith("partial").sum())
        n_rej = int((summ.status == "rejected").sum())
        n_low = int(summ.inserted.astype(str).str.startswith("no (low").sum())
        n_miss = len(summ) - n_found - n_part - n_rej
        w = lambda k: f"{100 * k / max(len(summ), 1):.2f}%"  # noqa: E731
        st.markdown(
            f'<div class="cov"><div class="f" style="width:{w(n_found)}"></div><div class="l" style="width:{w(n_part)}">'
            f'</div><div class="r" style="width:{w(n_rej)}"></div></div>'
            f'<div class="cov-legend"><span style="background:#0a9a5a"></span>{n_found} found'
            f'<span style="background:#f2b441"></span>{n_part} partial'
            f'<span style="background:#e0605a"></span>{n_rej} rejected by the checks'
            f'<span style="background:#eef1f6;border:1px solid #ccd"></span>{n_miss} not in these files'
            f' · <b>{scan_res["cells"]}</b> cells inserted'
            + (f' · {n_low} low-confidence values shown but not inserted' if n_low else "") + '</div>',
            unsafe_allow_html=True)
        groups = [("Zone parameters", "zone_parameters"), ("Push-pull factors 2023", "factor_t0"),
                  ("Scalars", "scalar_parameters")]
        kpi_cards([(g, f"{int(summ[summ.parameter.str.startswith(t) & summ.status.isin(['found', 'derived'])].shape[0])}"
                       f" / {int(summ.parameter.str.startswith(t).sum())}", "found", "")
                   for g, t in groups])
        if scan_res.get("ai_log", "").startswith("AI recognition failed"):
            st.error(scan_res["ai_log"])
        for r_ in summ[summ["how"].astype(str).str.contains("⚠", regex=False)].itertuples():
            st.warning(f"**{r_.parameter.split(':')[1]}**: " + r_.how[r_.how.index("⚠"):])

        view = st.radio("Show", ["Found", "Not found", "All"], horizontal=True, label_visibility="collapsed")
        sel = summ.status.isin(["found", "derived"]) | summ.status.str.startswith("partial")
        show_df = summ[sel] if view == "Found" else summ[~sel] if view == "Not found" else summ
        show_df = show_df.copy()
        show_df.insert(0, "your check", "")
        st.caption("Mark a row **✓ correct** or **✗ wrong**, then press **Teach the agent**. Correct: next time the same "
                   "label is used first. Wrong: it is never used again for that parameter, and the scan is redone.")
        ed = st.data_editor(
            show_df, key=f"agent_review_{st.session_state['data_version']}_{view}", hide_index=True, width="stretch",
            disabled=[c for c in show_df.columns if c != "your check"],
            column_order=["your check", "parameter", "status", "inserted", "values", "label used", "confidence",
                          "source", "how", "meaning", "where to find it"],
            column_config={"your check": st.column_config.SelectboxColumn("your check", options=["", "✓ correct", "✗ wrong"],
                                                                         width="small"),
                           "how": st.column_config.TextColumn("how it was matched", width="large"),
                           "where to find it": st.column_config.TextColumn(width="large")})
        marks = ed[ed["your check"].isin(["✓ correct", "✗ wrong"])]
        t1, t2, t3, t4 = st.columns(4)
        if t1.button(f"🎓 Teach the agent ({len(marks)})", type="primary", disabled=marks.empty):
            pairs = scan_res.get("pairs", {})
            n_t, skipped = 0, []
            for r_ in marks.itertuples():
                pp = pairs.get(r_.parameter, [])
                if not pp:
                    skipped.append(r_.parameter.split(":")[1])
                    continue
                for f_, lab_ in pp:
                    learning.remember(mem, f_, lab_, ok=r_[1].startswith("✓"), file=str(r_.source))
                    n_t += 1
            learning.save(mem)
            msg = f"Learned {n_t} decisions (saved in data/agent_memory.json)."
            if skipped:
                msg += f" Nothing to learn for {', '.join(skipped)} (no label in the files)."
            st.session_state["agent_taught"] = msg
            if (marks["your check"] == "✗ wrong").any():      # redo the scan without the wrong labels
                o_empty, o_low = scan_res.get("opts", (False, False))
                do_scan(list(srcs.values()), scan_res.get("ai_map"), scan_res.get("ai_log", ""), o_empty, o_low,
                        base=st.session_state.get("scan_undo"))
            st.rerun()
        if t2.button("▶ Run simulation with these data"):
            st.session_state["force_run"] = True
            st.session_state["agent_ran"] = True
            st.rerun()
        if t3.button("↶ Undo the scan", disabled="scan_undo" not in st.session_state):
            st.session_state["tables"] = st.session_state.pop("scan_undo")
            st.session_state["data_version"] += 1
            st.session_state.pop("scan", None)
            st.rerun()
        buf_s = io.BytesIO()
        summ.to_excel(buf_s, index=False)
        t4.download_button("⬇ Scan report (Excel)", buf_s.getvalue(), file_name="scan_report.xlsx")
        if st.session_state.get("agent_taught"):
            st.success(st.session_state.pop("agent_taught"))
        if st.session_state.get("agent_ran"):
            st.success("Simulation run with these data: see the **Overview** tab.")

        if n_miss + n_part + n_rej:
            with st.container(border=True):
                st.markdown("**Still missing: add files with these data and scan again** "
                            "(inputs not found keep their current value in the model):")
                for line in sc.recommendations(summ):
                    st.markdown(f"- {line}")

        with st.expander("✍ Teach a mapping by hand (the agent missed a parameter that is in your files)"):
            profs_t = [pr_ for s_ in srcs.values() for pr_ in sc.profiles_from_source(s_)]
            labs_t = sc.collect_labels(profs_t)
            opts_f = {f"{p_.field.split(':')[1]} · {p_.label}": p_.field for p_ in sc.PATTERNS + sc.QUANTITIES
                      if not p_.compose}
            h1, h2 = st.columns(2)
            f_sel = h1.selectbox("Parameter", list(opts_f), help="q: entries are source quantities that the agent "
                                 "turns into parameters (e.g. total and urban population → rural population).")
            l_opts = {f"{l_['label']}  ({l_['profile']}, e.g. {l_['example']:.4g} {l_.get('unit', '')})": l_["label"]
                      for l_ in labs_t}
            l_sel = h2.selectbox("Column or indicator in your files", list(l_opts) or ["(no files)"])
            if st.button("✓ This label is this parameter", disabled=not l_opts):
                learning.remember(mem, opts_f[f_sel], l_opts[l_sel], ok=True, file="taught by hand")
                learning.save(mem)
                o_empty, o_low = scan_res.get("opts", (False, False))
                do_scan(list(srcs.values()), scan_res.get("ai_map"), scan_res.get("ai_log", ""), o_empty, o_low,
                        base=st.session_state.get("scan_undo"))
                st.session_state["agent_taught"] = f"Learned: '{l_opts[l_sel]}' = {opts_f[f_sel]}. Scan redone."
                st.rerun()
        if scan_res.get("ai_log"):
            with st.expander("What the AI recognised"):
                st.text(scan_res["ai_log"])

    # ---- what the agent has learned
    with st.expander(f"🎓 What the agent has learned ({n_learn})"):
        st.caption("Saved in `data/agent_memory.json` next to the simulator. It is plain text: you can share it with "
                   "colleagues so their agent knows the same. Confirmed labels are used first; wrong ones are never used.")
        mf = learning.frame(mem)
        if mf.empty:
            st.info("Nothing yet. Mark scan results as ✓ correct or ✗ wrong and press Teach the agent.")
        else:
            mf.insert(0, "delete", False)
            med = st.data_editor(mf, hide_index=True, width="stretch", key=f"agent_mem_{n_learn}",
                                 disabled=[c for c in mf.columns if c != "delete"])
            if st.button("🗑 Forget the selected rows", disabled=not med["delete"].any()):
                for r_ in med[med["delete"]].itertuples():
                    learning.forget(mem, "confirmed" if r_.decision.startswith("✓") else "rejected",
                                    r_.parameter, r_[4])
                learning.save(mem)
                st.rerun()
        m1, m2, m3 = st.columns(3)
        m1.download_button("⬇ Export (JSON)", json.dumps(mem, ensure_ascii=False, indent=1),
                           file_name="agent_memory.json", disabled=mf.empty)
        up_m = m2.file_uploader("Import (JSON)", type=["json"], key="agent_mem_up", label_visibility="collapsed")
        if up_m is not None and st.session_state.get("agent_mem_up_done") != up_m.file_id:
            try:
                imp = learning.loads(up_m.getvalue())
                for k_ in ("confirmed", "rejected"):
                    for e_ in imp[k_]:
                        learning.remember(mem, e_["field"], e_["label"], ok=(k_ == "confirmed"),
                                          file=", ".join(e_.get("files", [])), note=e_.get("note", ""))
                learning.save(mem)
                st.session_state["agent_mem_up_done"] = up_m.file_id
                st.rerun()
            except (ValueError, KeyError) as e:
                st.error(f"Not an agent memory file: {e}")
        sure = m3.checkbox("I am sure", key="agent_mem_sure")
        if m3.button("Reset memory", disabled=not sure or mf.empty):
            mem.clear()
            mem.update(learning.empty())
            learning.save(mem)
            st.rerun()

    with st.expander("Empty some fields (to test the scan, or to rebuild them from new sources)"):
        fields = ai.all_fields(tables_now)
        to_blank = st.multiselect("Fields to empty", fields, key="agent_blank")
        if st.button("Empty these fields", disabled=not to_blank):
            st.session_state["tables"] = ai.blank_tables(tables_now, to_blank)
            st.session_state["data_version"] += 1
            st.rerun()
        st.caption("Restore the original data any time in the **Input data** tab.")

    # targets for the optional AI step: what the scan did not find, plus any empty cell
    fields_all = ai.all_fields(tables_now)
    _alias = {"abroad_rate_rural": "emig_rate_rural", "abroad_rate_urban": "emig_rate_urban",
              "abroad_initial": "emigrants_initial"}
    ai_fields = set()
    if scan_res:
        for f_ in scan_res["summary"].loc[~scan_res["summary"].status.isin(["found", "derived"]), "parameter"]:
            t_, c_ = f_.split(":")
            for cand in (f_, f"{t_}:{_alias.get(c_, c_)}"):
                if cand in fields_all:
                    ai_fields.add(cand)
    empty_cells = ai.target_cells(tables_now, None, only_empty=True)
    targets = (ai.target_cells(tables_now, sorted(ai_fields), only_empty=False) if ai_fields else []) + \
        [c for c in empty_cells if f"{c['table']}:{c['column']}" not in ai_fields]

    with st.container(border=True):
        # deep search
        st.markdown("#### Deep search with an AI agent (optional)")
        st.caption("Slower (minutes) and less certain than the scan. Use it for PDFs or files with an unusual layout. "
                   "It only proposes values; you review and apply them.")
        r3a, r3b = st.columns([1, 2])
        if local:
            a_turns = r3a.slider("Max steps per field", 3, 30, 12,
                                 help="The local agent works one field at a time (e.g. rural_initial for the 5 zones). "
                                      "Each step is one call to the model.")
        else:
            a_turns = r3a.slider("Max steps", 5, 60, 30, help="Each step is one call to the model (it may run several tools).")
        a_instr = r3b.text_area("Extra instructions (optional)",
                                placeholder="e.g. Use CAPMAS 2023 for birth and death rates; use ELMPS weights expan_indiv.")
        if local and any(s_.kind == "pdf" for s_ in srcs.values()):
            st.caption("Local models read PDFs through their extracted text (search and pages), not as images.")
        can_run = bool(srcs) and bool(targets)
        st.caption(f"{len(targets)} target cells (parameters the scan did not find, and empty cells) · {len(srcs)} sources")
        run_btn = st.button("🤖 Ask the AI", disabled=not can_run)
        if run_btn and local:
            import urllib.error
            with st.status("The local agent is working (this can take several minutes)…", expanded=True) as status:
                try:
                    result = ai.run_agent_ollama(list(srcs.values()), targets, model=a_model, url=a_url,
                                                 max_turns=a_turns, instructions=a_instr, on_event=lambda m: st.write(m))
                    st.session_state["agent_result"] = {"res": result, "model": a_model}
                    status.update(label=f"Done: {len(result.proposals)} values proposed", state="complete", expanded=False)
                except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
                    status.update(label="Ollama problem", state="error")
                    st.error(ai.ollama_error_text(e, a_url, a_model))
                except Exception as e:  # noqa: BLE001
                    status.update(label="Error", state="error")
                    st.error(f"The agent stopped: {e}")
        if run_btn and not local and not ai.claude_credentials_available(a_key):
            st.error(ai.NO_CLAUDE_KEY_TEXT)
        elif run_btn and not local:
            import anthropic
            client = anthropic.Anthropic(api_key=a_key) if a_key else anthropic.Anthropic()
            with st.status("The agent is working…", expanded=True) as status:
                try:
                    result = ai.run_agent(list(srcs.values()), targets, model=a_model, effort=a_effort,
                                          max_turns=a_turns, instructions=a_instr, client=client,
                                          on_event=lambda m: st.write(m))
                    st.session_state["agent_result"] = {"res": result, "model": a_model}
                    status.update(label=f"Done: {len(result.proposals)} values proposed", state="complete", expanded=False)
                except anthropic.AuthenticationError as e:
                    status.update(label="No valid API key", state="error")
                    st.error(ai.claude_error_text(e))
                except anthropic.RateLimitError:
                    status.update(label="Rate limited", state="error")
                    st.error("Rate limit reached after retries. Wait a minute and try again.")
                except anthropic.APIStatusError as e:
                    status.update(label="API error", state="error")
                    st.error(ai.claude_error_text(e))
                except anthropic.APIConnectionError:
                    status.update(label="No connection", state="error")
                    st.error("Could not reach the Claude API. Check the internet connection.")
                except Exception as e:  # noqa: BLE001
                    status.update(label="Error", state="error")
                    st.error(f"Could not read the credentials or run the agent: {e}")

        # 4. review
        ar = st.session_state.get("agent_result")
        if ar:
            res_a: ai.AgentResult = ar["res"]
            st.subheader("Review the AI proposals")
            u = res_a.usage
            st.caption(f"Stopped: {res_a.stopped} · tokens in {u['input']:,} (+{u['cache_read']:,} cached), out {u['output']:,} "
                       + ("· free (local model)" if ar["model"] not in ai.MODELS else f"· ≈ US$ {ai.usage_cost(u, ar['model']):.2f}"))
            if res_a.summary:
                st.markdown(res_a.summary)
            if res_a.proposals.empty:
                st.info("The agent did not propose any value.")
            else:
                st.markdown("Tick **accept** for the values to use (low-confidence values start unticked). "
                            "You can edit **value** before applying.")
                prop_ed = st.data_editor(
                    res_a.proposals, key=f"agent_prop_{id(res_a)}", hide_index=True, width="stretch", num_rows="fixed",
                    disabled=[c for c in res_a.proposals.columns if c not in ("accept", "value")],
                    column_config={"accept": st.column_config.CheckboxColumn("accept"),
                                   "value": st.column_config.NumberColumn("value", format="%.6g"),
                                   "current": st.column_config.NumberColumn("current", format="%.6g")})
                n_acc = int(prop_ed["accept"].sum())
                p1, p2 = st.columns(2)
                if p1.button(f"✔ Apply {n_acc} accepted values", type="primary", disabled=n_acc == 0):
                    st.session_state["tables"] = ai.apply_proposals(st.session_state["tables"], prop_ed)
                    st.session_state["data_version"] += 1
                    st.session_state["agent_applied"] = n_acc
                    st.rerun()
                buf = io.BytesIO()
                with pd.ExcelWriter(buf, engine="openpyxl") as w_:
                    prop_ed.to_excel(w_, sheet_name="proposals", index=False)
                    pd.DataFrame({"log": res_a.log}).to_excel(w_, sheet_name="agent_log", index=False)
                p2.download_button("Download proposals (Excel)", buf.getvalue(), file_name="ai_agent_proposals.xlsx")
            with st.expander("Agent log"):
                st.text("\n".join(res_a.log))
        if st.session_state.get("agent_applied"):
            st.success(f"{st.session_state['agent_applied']} values written to the input tables. Check them in "
                       "**Input data**, then press **▶ Run simulation**.")

# ---------------------------------------------------------------- input data (rendered first: the run uses it)
TABLE_INFO = [
    ("zone_parameters", "Zone parameters (parametros_zonas_anylogic.xlsx)",
     "Initial population, birth/death rates, inter-zone and abroad rates, destination shares "
     "(each dest_from_* column must sum to 1), houses, returns."),
    ("scalar_parameters", "Scalar parameters (parametros_zonas_anylogic.xlsx)",
     "Rural↔urban migration, household size, construction/demolition, Population-sector shares and indices."),
    ("lookup_tables", "Lookup tables (parametros_zonas_anylogic.xlsx)",
     "AttractionDueToHousing and ConstructionMultiplier (x = households per house)."),
    ("factor_t0", "Push-pull factors in 2023 (escenarios_push_pull.xlsx)",
     "Values of each factor at t0 by zone: unemployment, wage, services, safety, networks outside, theta."),
]
with tabs["Input data"]:
    v = st.session_state["data_version"]
    st.markdown("Edit any cell (double-click), then press **▶ Run simulation**. "
                "These are the same tables that AnyLogic imports into its Database.")
    u1, u2 = st.columns(2)
    f_zone = u1.file_uploader("Upload parametros_zonas_anylogic.xlsx", type="xlsx", key=f"up_zone_{v}")
    f_scen = u2.file_uploader("Upload escenarios_push_pull.xlsx", type="xlsx", key=f"up_scen_{v}")
    b1, b2 = st.columns(2)
    if b1.button("Load uploaded files", disabled=not (f_zone or f_scen)):
        try:
            new = dict(st.session_state["tables"])
            if f_zone:
                for sh in ("zone_parameters", "scalar_parameters", "lookup_tables"):
                    new[sh] = pd.read_excel(f_zone, sheet_name=sh)
            if f_scen:
                new["factor_t0"] = pd.read_excel(f_scen, sheet_name="factor_t0")
            st.session_state["tables"] = new
            st.session_state["data_version"] += 1
            st.rerun()
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read the file: {e}")
    if b2.button("Load the model's original data (ELMPS 2023 / CAPMAS)"):
        st.session_state["tables"] = read_tables()
        st.session_state["data_version"] += 1
        st.rerun()

    edited = {}
    for tname, title, help_txt in TABLE_INFO:
        st.subheader(title)
        st.caption(help_txt)
        df = st.session_state["tables"][tname]
        locked = [c for c in ("zone_name", "zone_index", "param_name", "table_name", "unit", "agent") if c in df.columns]
        edited[tname] = st.data_editor(df, key=f"ed_{tname}_{v}", hide_index=True, width="stretch",
                                      num_rows="fixed", disabled=locked)
    data_warnings = check_tables(edited)
    for w_ in data_warnings:
        st.warning(w_)

    def tables_xlsx(names: list[str]) -> bytes:
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as w:
            for n in names:
                edited[n].to_excel(w, sheet_name=n, index=False)
        return buf.getvalue()

    d1, d2 = st.columns(2)
    d1.download_button("Download edited parametros_zonas_anylogic.xlsx",
                       tables_xlsx(["zone_parameters", "scalar_parameters", "lookup_tables"]),
                       file_name="parametros_zonas_anylogic.xlsx")
    d2.download_button("Download edited escenarios_push_pull.xlsx", tables_xlsx(["factor_t0"]),
                       file_name="escenarios_push_pull.xlsx")
    st.caption("The downloaded files keep the AnyLogic sheet names, so you can re-import them into AnyLogic.")

# ---------------------------------------------------------------- run
cur = Settings(**{k: st.session_state[k] for k, *_ in SLIDERS},
               **{k: st.session_state[k] for k, *_ in ADVANCED},
               years=float(years), dt=float(dt), anylogic_urban_birth_bug=compat)
label_now = name + (" (modified)" if st.session_state.get("modified") else "")
snap_now = {"settings": cur.to_dict(), "compare": compare, "label": label_now}
fatal = any("missing zones" in w_ or w_.startswith(EMPTY_PREFIX) for w_ in data_warnings)
run_clicked = run_clicked or st.session_state.pop("force_run", False)
if (auto or run_clicked or "snap" not in st.session_state) and not fatal:
    if run_clicked or "snap" not in st.session_state:
        st.session_state["animate"] = True
    st.session_state["snap"] = snap_now
    st.session_state["snap_tables"] = {k: df.copy() for k, df in edited.items()}
if "snap" not in st.session_state:  # no complete data yet: nothing to simulate
    hero.markdown(HERO_TOP +
                  '<span class="chip">no data loaded yet</span></div>', unsafe_allow_html=True)
    with kpi_slot.container():
        kpi_cards([(lbl, "—", "", "load data to run") for lbl in
                   ("Population", "Urban share", "Egyptians abroad", "Leaving Upper Egypt (Prop)",
                    "Emigrating from Upper Egypt")])
    n_empty = sum(1 for w_ in data_warnings if w_.startswith(EMPTY_PREFIX))
    notice.info("The simulator starts without data. Open the **🤖 Data agent** tab and drop your files (the model's "
                "own Excel files, ELMPS, CAPMAS, World Bank…), or load the tables in **Input data**. When every input "
                "has a value, press **▶ Run simulation**.")
    for t_ in TAB_NAMES:
        if t_ not in ("🤖 Data agent", "Input data", "About"):
            with tabs[t_]:
                st.info("No results yet: load the data first in the **🤖 Data agent** tab.")
    st.stop()
snap, snap_tables = st.session_state["snap"], st.session_state["snap_tables"]
pending = snap != snap_now or any(not snap_tables[k].equals(edited[k]) for k in edited)
if fatal:
    notice.warning("Some input cells are empty, so the model cannot run with them. The results below use the last "
                   "complete data. Fill the cells in the **Data agent** or **Input data** tab.")
elif pending:
    notice.info("Inputs changed. Press **▶ Run simulation** (top of the sidebar) to update the results.")

compare_on = snap["compare"]
res = simulate(snap["settings"], snap_tables)
data = model_data(snap_tables)
sset = snap["settings"]
adv = {k: sset[k] for k, *_ in ADVANCED}
# The three scenarios with the same advanced settings, horizon and data (used by Overview and "Compare").
scen_runs = {SCENARIOS[s][0]: simulate(scenario_settings(s, years=sset["years"], dt=sset["dt"],
                                                         anylogic_urban_birth_bug=sset["anylogic_urban_birth_bug"],
                                                         **adv).to_dict(), snap_tables)
             for s in (1, 2, 3)}
runs = scen_runs if compare_on else {snap["label"]: res}
data_edited = any(not snap_tables[k].equals(st.session_state["tables"][k]) for k in snap_tables) \
    or st.session_state["data_version"] > 0

# ---------------------------------------------------------------- header + KPIs
h = headline(res)
y0, y1 = h["year0"], h["year1"]
chips = [f"<b>{html.escape(snap['label'])}</b>", f"{y0} → {y1}", f"dt {sset['dt']:g} yr",
         "data: loaded"]
if sset["anylogic_urban_birth_bug"]:
    chips.append("replicating current .alp")
if compare_on:
    chips.append("charts: S1 · S2 · S3")
hero.markdown(
    HERO_TOP
    + "".join(f'<span class="chip">{c}</span>' for c in chips) + "</div>", unsafe_allow_html=True)

def cards_at(res_: dict, i: int | None = None) -> list:
    """Headline cards at the i-th output time (None = end of the run)."""
    n_ = res_["national"]
    z_ = res_["zones"]
    times = n_["time"].to_numpy()
    i = len(times) - 1 if i is None else i
    f_, l_ = n_.iloc[0], n_.iloc[i]
    up = z_[z_.zone == UPPER].sort_values("time")
    u0, u1 = up.iloc[0], up.iloc[min(i, len(up) - 1)]
    yr = int(round(l_.year)) if i == len(times) - 1 else f"{l_.year:.1f}"
    return [
        (f"Population {yr}", f"{l_.PopTotal/1e6:.1f} M",
         arrow(l_.PopTotal - f_.PopTotal, f"{fmt_people(l_.PopTotal-f_.PopTotal, True)} ({100*(l_.PopTotal/f_.PopTotal-1):+.1f} %) since {y0}"),
         "Residents in Egypt (rural + urban)"),
        ("Urban share", f"{100*l_.UrbanShare:.1f} %",
         arrow(l_.UrbanShare - f_.UrbanShare, f"{100*(l_.UrbanShare-f_.UrbanShare):+.1f} pp since {y0}"),
         "Urban residents / all residents"),
        ("Egyptians abroad", f"{l_.Abroad/1e6:.2f} M",
         arrow(l_.Abroad - f_.Abroad, f"{fmt_people(l_.Abroad-f_.Abroad, True)} since {y0}"),
         "Emigrant stock (left from the 5 zones)"),
        ("Leaving Upper Egypt (Prop)", f"{u1.Prop:.3f}",
         arrow(u1.Prop - u0.Prop, f"{100*(u1.Prop/u0.Prop-1):+.1f} % vs {y0}"),
         "Internal migration propensity; 1 = 2023 rate"),
        ("Emigrating from Upper Egypt", f"{u1.PropAbroad:.3f}",
         arrow(u1.PropAbroad - u0.PropAbroad, f"{100*(u1.PropAbroad/u0.PropAbroad-1):+.1f} % vs {y0}"),
         "PropAbroad; 1 = 2023 rate"),
    ]


def animate_run(res_: dict, seconds: float = 3.0) -> None:
    """Plays the run: the headline numbers and the population of each zone move through the simulated years."""
    z_ = res_["zones"].copy()
    z_["Zone"] = z_["zone"].map(ZONE_LABELS)
    times = res_["national"]["time"].to_numpy()
    idx = sorted(set(np.linspace(0, len(times) - 1, min(45, len(times))).round().astype(int)))
    ymax = float(z_.PopZone.max()) / 1e6 * 1.08
    x0, x1 = float(z_.year.min()), float(z_.year.max())
    for k in idx:
        t_k = times[k]
        with kpi_slot.container():
            kpi_cards(cards_at(res_, k))
        sub = z_[z_.time <= t_k + 1e-9]
        fig = go.Figure()
        for zn in ZONES:
            g_ = sub[sub.zone == zn]
            fig.add_trace(go.Scatter(x=g_.year, y=g_.PopZone / 1e6, mode="lines", name=ZONE_LABELS[zn],
                                     line=dict(width=3, color=ZONE_COLORS[ZONE_LABELS[zn]])))
        fig.update_layout(height=300, margin=dict(t=40, b=20, l=10, r=10), xaxis=dict(range=[x0, x1]),
                          yaxis=dict(range=[0, ymax], title="million people"),
                          title=f"Simulating… year {res_['national'].year.iloc[k]:.1f}", legend_title_text="")
        anim_slot.plotly_chart(fig, width="stretch", config={"displaylogo": False}, key=f"anim_{k}")
        time.sleep(seconds / len(idx))
    anim_slot.empty()


if (st.session_state.pop("animate", False) and animate_on) or replay:
    animate_run(res)
with kpi_slot.container():
    kpi_cards(cards_at(res))


# ---------------------------------------------------------------- chart helpers
def combine(level: str = "zones") -> pd.DataFrame:
    frames = []
    for rn, r in runs.items():
        df = r[level].copy()
        df["run"] = rn
        frames.append(df)
    out = pd.concat(frames)
    if level == "zones":
        out["Zone"] = out["zone"].map(ZONE_LABELS)
    return out


RUN_COLORS = {rn: run_color(rn) for rn in runs}


def zone_chart(var: str, title: str, explain: str, fmt: str | None = None, ytitle: str = ""):
    df = combine()
    if compare_on:
        fig = px.line(df, x="year", y=var, color="run", facet_col="Zone", facet_col_wrap=5,
                      facet_col_spacing=0.05, title=title, color_discrete_map=RUN_COLORS)
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1], font=dict(size=12, color=INK_2)))
        fig.update_yaxes(matches=None, showticklabels=True)
        fig.update_xaxes(title_text="")
        fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.14, xanchor="left", x=0),
                          margin=dict(t=70, b=40))
    else:
        fig = px.line(df, x="year", y=var, color="Zone", title=title, color_discrete_map=ZONE_COLORS)
    fig.update_layout(height=390, yaxis_title=ytitle, xaxis_title="", legend_title_text="")
    if fmt:
        fig.update_yaxes(tickformat=fmt)
    show(fig, explain)


def national_chart(vars_: list[str], title: str, explain: str, labels: dict | None = None, ytitle: str = ""):
    df = combine("national")
    long = df.melt(id_vars=["year", "run"], value_vars=vars_, var_name="Variable", value_name="value")
    if labels:
        long["Variable"] = long["Variable"].map(labels).fillna(long["Variable"])
    if compare_on and len(vars_) > 1:
        fig = px.line(long, x="year", y="value", color="run", color_discrete_map=RUN_COLORS,
                      facet_col="Variable", facet_col_spacing=0.05, title=title)
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1], font=dict(size=12, color=INK_2)))
        fig.update_yaxes(matches=None, showticklabels=True)
        fig.update_xaxes(title_text="")
        fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.14, xanchor="left", x=0),
                          margin=dict(t=70, b=40))
    elif compare_on:
        fig = px.line(long, x="year", y="value", color="run", color_discrete_map=RUN_COLORS, title=title)
    else:
        fig = px.line(long, x="year", y="value", color="Variable" if len(vars_) > 1 else None, title=title,
                      color_discrete_sequence=list(ZONE_COLORS.values()) if len(vars_) > 1 else [run_color(snap["label"])])
    fig.update_layout(height=380, legend_title_text="", xaxis_title="")
    fig.update_yaxes(title_text="")
    fig.update_yaxes(title_text=ytitle, col=1)
    show(fig, explain)


# ---------------------------------------------------------------- Overview
ins_run = run_insights(res, data)
ins_scn = scenario_insights(scen_runs, data)
with tabs["Overview"]:
    section(f"Key findings · {snap['label']} · {y0}–{y1}",
            "Generated automatically from this run. They update when you change the scenario and press Run.")
    insight_cards(ins_run)

    section(f"Scenario comparison · end of {y1}",
            "The three scenarios run with the same horizon, advanced parameters and input data as above.")
    insight_cards(ins_scn, "scn")

    tbl = scenario_table(scen_runs)
    ref = tbl.index[0]
    show_tbl = tbl.copy()
    fmt = {"Population (M)": "{:.2f}", "Urban share (%)": "{:.1f}", "Abroad stock (M)": "{:.2f}",
           "Net emigration (k, total)": "{:,.0f}", "Prop Upper Egypt": "{:.3f}", "PropAbroad Upper Egypt": "{:.3f}",
           "Unemployment Upper Egypt (%)": "{:.1f}", "Net inter-zone Greater Cairo (k/yr)": "{:+.1f}"}
    tt = show_tbl.T
    for c in tbl.index[1:]:
        tt[f"{c.split()[0]} vs S1"] = [f"{(tbl.loc[c, r] - tbl.loc[ref, r]):+.3f}" if "Prop" in r
                                      else f"{(tbl.loc[c, r] - tbl.loc[ref, r]):+,.2f}" for r in tt.index]
    for c in tbl.index:
        tt[c] = [fmt[r].format(tbl.loc[c, r]) for r in tt.index]
    tt.index.name = "Indicator"
    st.dataframe(tt, width="stretch")
    howto("Columns “S2 vs S1” and “S3 vs S1” show the difference from the Continuity scenario. "
          "**Prop** = 1 means people leave a zone at the 2023 rate; 1.10 means 10 % more leave.")

    # small multiples: 4 indicators, three scenarios
    def scen_series(fn, title, ytitle, fmt_=None):
        fig = go.Figure()
        for rn, r in scen_runs.items():
            x, yv = fn(r)
            fig.add_trace(go.Scatter(x=x, y=yv, name=rn, mode="lines", line=dict(color=run_color(rn), width=2.4)))
        fig.update_layout(title=title, height=300, yaxis_title=ytitle, showlegend=True,
                          legend=dict(font=dict(size=11)), margin=dict(t=70, b=10, l=10, r=10))
        if fmt_:
            fig.update_yaxes(tickformat=fmt_)
        return fig

    def upz(r, col):
        z = r["zones"]
        g = z[z.zone == UPPER]
        return g.year, g[col]

    g1, g2 = st.columns(2)
    with g1:
        show(scen_series(lambda r: (r["national"].year, r["national"].Abroad / 1e6), "Egyptians abroad (millions)", "M"),
             "Stock of emigrants. It grows in every scenario because departures exceed returns; "
             "the gap between lines is the effect of the scenario.")
    with g2:
        show(scen_series(lambda r: upz(r, "Prop"), "Leaving Upper Egypt for other zones (Prop)", ""),
             "Propensity to move out of Upper Egypt (1 = 2023 rate). Better rural conditions (S2) hold it down; "
             "worse conditions (S3) push it up.")
    g3, g4 = st.columns(2)
    with g3:
        show(scen_series(lambda r: (r["national"].year, r["national"].PopTotal / 1e6), "Population in Egypt (millions)", "M"),
             "Resident population. The lines almost overlap: scenarios change where people go, not how many there are.")
    with g4:
        show(scen_series(lambda r: (r["national"].year, 100 * r["national"].UrbanShare), "Urban share (%)", "%"),
             "Urban residents as a share of all residents.")

    unc_prev = st.session_state.get("unc")
    if unc_prev and unc_prev["label"] == snap["label"]:
        section("How robust are these results?",
                f"From the last uncertainty analysis ({unc_prev['n']} runs). Details in the Uncertainty tab.")
        insight_cards(uncertainty_insights(unc_prev["mc"], unc_prev["tor"], "Abroad total (M)")[:2]
                      + uncertainty_insights(unc_prev["mc"], unc_prev["tor"], "Prop Upper Egypt")[:1], "unc")
    else:
        howto("Tip: run the **Uncertainty** tab to add a robustness check of these findings here.")

    with st.expander("Glossary: what the model indicators mean"):
        for k, txt in GLOSSARY.items():
            st.markdown(f"- **{k}**: {txt}")
        st.markdown("- **Push factors**: jobs, real income, housing, farm land, services, safety and migrant networks "
                    "(people from the zone who already left). Each is measured relative to 2023.")

# ---------------------------------------------------------------- Drivers
with tabs["Drivers"]:
    section("Where the population change comes from", f"{snap['label']}, {y0}–{y1}")
    bal = population_balance(res)
    wf = go.Figure(go.Waterfall(
        orientation="v", measure=["absolute", "relative", "relative", "relative", "total"],
        x=[f"Population {y0}", "Births", "Deaths", "Net emigration", f"Population {y1}"],
        y=[bal["start"] / 1e6, bal["births"] / 1e6, -bal["deaths"] / 1e6, -bal["net_abroad"] / 1e6, bal["end"] / 1e6],
        text=[f"{bal['start']/1e6:.1f} M", f"+{bal['births']/1e6:.2f} M", f"−{bal['deaths']/1e6:.2f} M",
              f"−{bal['net_abroad']/1e6:.2f} M", f"{bal['end']/1e6:.1f} M"],
        textposition="outside", connector=dict(line=dict(color="#c9ced6", width=1)),
        increasing=dict(marker=dict(color="#00b894")), decreasing=dict(marker=dict(color=PUSH_OUT)),
        totals=dict(marker=dict(color="#257de0"))))
    lo_ = min(bal["start"], bal["end"]) / 1e6
    wf.update_layout(height=380, showlegend=False, bargap=0.45, yaxis_title="million people", hovermode="closest",
                     yaxis=dict(range=[lo_ * 0.97, (bal["start"] + bal["births"]) / 1e6 * 1.01]))
    show(wf, "Births, deaths and net emigration (departures abroad − returns) summed over the period. "
             "Moves between zones and rural↔urban moves do not change the national total.")

    section("What pushes people to leave a zone",
            "Contribution of each push-pull factor to the change of the propensity since 2023. "
            "Red bars push people out, blue bars keep them in.")
    cz1, cz2 = st.columns([1, 1])
    zsel = cz1.selectbox("Zone", ZONES, format_func=ZONE_LABELS.get, key="drv_zone")
    tsel = cz2.radio("Propensity", ["Prop", "PropAbroad"], horizontal=True, key="drv_target",
                     format_func=lambda x: "to other zones (Prop)" if x == "Prop" else "abroad (PropAbroad)")
    drv = push_drivers(res, data, zsel, tsel)
    drv = drv.iloc[::-1]
    bf = go.Figure(go.Bar(
        y=drv.factor, x=drv.contribution, orientation="h",
        marker=dict(color=[PUSH_OUT if c > 0 else KEEP_IN for c in drv.contribution]),
        text=[f"{c:+.3f}" if abs(c) >= 5e-4 else "0" for c in drv.contribution], textposition="outside",
        customdata=drv[["x_start", "x_end"]].to_numpy(),
        hovertemplate="%{y}: %{x:+.4f}<br>factor index %{customdata[0]:.3f} → %{customdata[1]:.3f}<extra></extra>"))
    m = max(drv.contribution.abs().max(), 1e-3) * 1.35
    bf.update_layout(title=f"{ZONE_LABELS[zsel]}: {tsel} {drv.attrs['start']:.3f} ({y0}) → {drv.attrs['end']:.3f} ({y1})",
                     height=360, hovermode="closest", xaxis=dict(range=[-m, m], zeroline=True, zerolinecolor="#9aa3b2",
                                                                 title_text=f"change of {tsel}"))
    show(bf, "The bars add up exactly to the change of the propensity. **Migrant networks** grow every year "
             "(each person who leaves makes it easier for others to follow), which is why the propensity rises even "
             "in Continuity. Factors that do not change in this scenario have a bar of zero.")

    section("Which zones gain and lose people")
    zc = zone_changes(res)
    a1, a2 = st.columns(2)
    with a1:
        fz = go.Figure(go.Bar(x=zc.Zone, y=zc.net_internal / 1e3,
                              marker=dict(color=["#00b894" if v > 0 else PUSH_OUT for v in zc.net_internal]),
                              text=[fmt_people(v, True) for v in zc.net_internal], textposition="outside"))
        fz.update_layout(title=f"Net moves between zones, {y0}–{y1}", height=340, bargap=0.4, yaxis_title="thousand people",
                         hovermode="closest")
        show(fz, "Arrivals from other zones minus departures to other zones, summed over the period.")
    with a2:
        fg = go.Figure(go.Bar(x=zc.Zone, y=zc.growth_pct, marker=dict(color=[ZONE_COLORS[z] for z in zc.Zone]),
                              text=[f"{v:+.1f} %" for v in zc.growth_pct], textposition="outside"))
        fg.update_layout(title=f"Population growth by zone, {y0}–{y1}", height=340, bargap=0.4, yaxis_title="%", hovermode="closest")
        show(fg, "Growth of residents (rural + urban) in each zone: births − deaths ± moves between zones ± emigration.")

# ---------------------------------------------------------------- detail tabs
with tabs["Population"]:
    national_chart(["PopTotal"], "Total population in Egypt (rural + urban)",
                   "People living in the 5 zones. Emigrants abroad are not included.", ytitle="people")
    zone_chart("Rural", "Rural population by zone", "Rural residents. Greater Cairo has no rural population in the data.",
               ytitle="people")
    zone_chart("Urban", "Urban population by zone", "Urban residents. Greater Cairo is by far the largest city region.",
               ytitle="people")
with tabs["Push-pull"]:
    zone_chart("Prop", "Prop: propensity to move to another zone",
               "Prop = MigrationFactor × PushIndex. 1 = the 2023 rate; above 1 more people leave the zone.")
    zone_chart("PropAbroad", "PropAbroad: propensity to emigrate abroad",
               "Same idea for emigration abroad. It mixes the economic push (weight ThetaAbroad) and the social push.")
    zone_chart("Attr", "Attr: attraction of each zone as a destination",
               "Shares how arrivals from other zones are split between destinations: higher = more attractive.")
    zone_chart("Retention", "Retention = 1 / PushIndex",
               "Above 1: people are more likely to stay than in 2023. Below 1: more likely to leave.")
    zone_chart("Unemp", "Unemployment rate", "Rises when the population grows faster than jobs (KU = strength of the response).",
               ".1%")
with tabs["Migration"]:
    zone_chart("InterOut", "Departures to other zones (people/year)", "People leaving each zone for another of the 5 zones.",
               ytitle="people/year")
    zone_chart("InterIn", "Arrivals from other zones (people/year)",
               "Departures are shared between destinations by the ELMPS origin–destination pattern × Attr.",
               ytitle="people/year")
    national_chart(["RuralToUrban", "UrbanToRural"], "Rural→urban and urban→rural moves within zones (people/year)",
                   "Moves inside the same zone between villages and towns. Housing shortages in cities slow rural→urban moves.",
                   labels={"RuralToUrban": "Rural → urban", "UrbanToRural": "Urban → rural"}, ytitle="people/year")
with tabs["Abroad"]:
    national_chart(["Abroad"], "Egyptians abroad, total", "Emigrants who left from the 5 zones and have not returned.",
                   ytitle="people")
    zone_chart("Abroad", "Egyptians abroad by zone of origin", "Where the emigrants come from.", ytitle="people")
    national_chart(["RuralToAbroad", "UrbanToAbroad", "RuralReturn", "UrbanReturn"],
                   "Departures abroad and returns (people/year)",
                   "The stock abroad grows by departures minus returns. ReturnRate is one of the most uncertain inputs "
                   "(see the Uncertainty tab).",
                   labels={"RuralToAbroad": "Departures · rural", "UrbanToAbroad": "Departures · urban",
                           "RuralReturn": "Returns · rural", "UrbanReturn": "Returns · urban"}, ytitle="people/year")
with tabs["Housing"]:
    zone_chart("Houses", "Urban houses", "Construction depends on the housing shortage (ConstructionMultiplier) "
               "and on the Housing slider.", ytitle="houses")
    zone_chart("HouseholdsToHousesRatio", "Urban households per house",
               "Above 1 = more households than houses (crowding). It lowers the attraction of cities and raises the push.")
with tabs["Table"]:
    t_end = res["zones"]["time"].max()
    t_pick = st.slider("Year", 0.0, float(t_end), float(t_end), step=1.0, format="%.0f")
    tbl_z = summary_table(res, t_pick).rename(index=ZONE_LABELS)
    st.caption(f"Values by zone on 1 Jan {2023 + t_pick:.0f} (t = {t_pick:.0f}) · {snap['label']}")
    st.dataframe(tbl_z.style.format({c: "{:,.0f}" for c in ["Rural", "Urban", "Abroad", "Houses", "InterIn", "InterOut", "NetInter"]}
                                    | {c: "{:.3f}" for c in ["Prop", "PropAbroad", "Attr", "Retention"]}
                                    | {"Unemp": "{:.1%}"}), width="stretch")
    section("Population sector", "Factors from ELMPS 2023 (gender, education, employment) that scale all migration flows.")
    pf = res["population"]
    kpi_cards([(k, f"{pf[k]:.4f}", "", "") for k in ["GenderFactor", "EducationFactor", "EmploymentFactor", "MigrationFactor"]])

# ---------------------------------------------------------------- uncertainty
with tabs["Uncertainty"]:
    st.markdown(
        "Many inputs of the model are assumptions (Epsilon, ThetaAbroad…) or uncertain data "
        "(ReturnRate is 0.03 or 0.125 depending on the method). Here the model is run many times, each time "
        "with a different combination of these inputs drawn inside the ranges below (Latin hypercube). "
        "The result is a **range** for each output instead of a single line, plus a ranking of which input matters most.")
    st.caption(f"Base run: **{snap['label']}**, with its sliders, horizon and input data. "
               "To analyse another scenario, choose it in the sidebar and press ▶ Run simulation first.")
    if "u_params" not in st.session_state:
        st.session_state["u_params"] = params_table()
    ptab = st.data_editor(
        st.session_state["u_params"], key="u_editor", hide_index=True, width="stretch",
        disabled=["parameter", "note"],
        column_config={"key": None, "use": st.column_config.CheckboxColumn("use"),
                       "log": st.column_config.CheckboxColumn("log scale"),
                       "low": st.column_config.NumberColumn("low", format="%.3f"),
                       "high": st.column_config.NumberColumn("high", format="%.3f")})
    st.caption("Settings parameters (Epsilon…) replace the slider value. Parameters with × multiply the input data "
               "(1 = data as it is). Untick a row to keep it fixed.")
    c1, c2, c3 = st.columns([2, 1, 2])
    n_runs = c1.select_slider("Number of runs", [50, 100, 200, 300, 500, 1000], value=200)
    seed = c2.number_input("Random seed", 1, 9999, 1)
    sec = n_runs * 0.05 * sset["years"] / 5 * (0.01 / sset["dt"])
    c3.write("")
    go_unc = c3.button("▶ Run uncertainty analysis", type="primary", help=f"About {sec:.0f} seconds")
    if go_unc:
        params = params_from_table(ptab)
        if not params:
            st.error("Tick at least one parameter with high > low.")
        else:
            bar = st.progress(0.0, text="Monte Carlo runs…")
            s0, d0 = Settings(**sset), build_data(snap_tables)
            mc = monte_carlo(s0, d0, params, n_runs, int(seed),
                             progress=lambda f: bar.progress(0.9 * f, text=f"Monte Carlo runs… {f:.0%}"))
            tor = tornado(s0, d0, params, progress=lambda f: bar.progress(0.9 + 0.1 * f, text="Tornado…"))
            bar.empty()
            st.session_state["unc"] = {"mc": mc, "tor": tor["table"], "label": snap["label"], "n": n_runs}

    unc = st.session_state.get("unc")
    if unc:
        mc, tor_t = unc["mc"], unc["tor"]
        st.divider()
        st.caption(f"Results for **{unc['label']}** · {unc['n']} runs · {len(mc['params'])} uncertain inputs")
        metric = st.selectbox("Output", list(METRICS), index=2, help="\n".join(f"{k}: {v}" for k, v in METRICS.items()))
        insight_cards(uncertainty_insights(mc, tor_t, metric), "unc")
        b = bands(mc, metric)
        fig = go.Figure()
        fig.add_trace(go.Scatter(mode="lines", x=b.year, y=b.p95, line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(mode="lines", x=b.year, y=b.p5, fill="tonexty", fillcolor="rgba(37,125,224,0.18)",
                                 line=dict(width=0), name="90% range (p5–p95)"))
        fig.add_trace(go.Scatter(mode="lines", x=b.year, y=b.p75, line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(mode="lines", x=b.year, y=b.p25, fill="tonexty", fillcolor="rgba(37,125,224,0.38)",
                                 line=dict(width=0), name="50% range (p25–p75)"))
        fig.add_trace(go.Scatter(mode="lines", x=b.year, y=b["median"], line=dict(color="#1b64be", width=2.4), name="median"))
        fig.add_trace(go.Scatter(mode="lines", x=b.year, y=b.base, line=dict(color=PUSH_OUT, dash="dash", width=2),
                                 name="base run"))
        fig.update_layout(title=f"{metric}: range over {unc['n']} runs", height=420)
        show(fig, "Fan chart: the darker band holds half of the runs, the lighter band 90 % of them. "
                  "A wide band means the result depends strongly on uncertain inputs.")

        left, right = st.columns(2)
        t = tor_t[tor_t.metric == metric].copy()
        t["swing"] = (t["output at high"] - t["output at low"]).abs()
        t = t.sort_values("swing")
        t["label"] = t.apply(lambda r: f"{r.parameter} [{r['low value']:g}–{r['high value']:g}]", axis=1)
        base_out = float(t["base output"].iloc[0])
        tf = go.Figure()
        tf.add_trace(go.Bar(y=t.label, x=t["output at low"] - base_out, base=base_out, orientation="h",
                            name="input at low", marker_color=KEEP_IN, opacity=0.9))
        tf.add_trace(go.Bar(y=t.label, x=t["output at high"] - base_out, base=base_out, orientation="h",
                            name="input at high", marker_color="#f47230", opacity=0.9))
        tf.update_layout(barmode="overlay", title="Tornado: one input at a time", height=430, hovermode="closest",
                         xaxis_title=f"{metric}, final year")
        with left:
            show(tf, "How far the output moves when one input goes to its low or high value, the others at base. "
                     "Longest bar = most influential input.")
        imp = importance(mc, metric).sort_values("spearman", key=abs)
        fi = go.Figure(go.Bar(x=imp.spearman, y=imp.parameter, orientation="h",
                              marker=dict(color=[PUSH_OUT if v > 0 else KEEP_IN for v in imp.spearman]),
                              text=[f"{v:+.2f}" for v in imp.spearman], textposition="outside"))
        fi.update_layout(title="Importance: rank correlation over all runs", height=430, hovermode="closest",
                         xaxis=dict(range=[-1.15, 1.15], title_text="Spearman ρ (−1 … +1)"))
        with right:
            show(fi, "Correlation between each input and the output when all inputs vary together. "
                     "Near 0 = little influence; red = higher input raises the output, blue = lowers it.")

        st.subheader(f"All outputs in the final year ({int(round(mc['years'][-1]))})")
        summ = final_summary(mc)
        st.dataframe(summ.style.format({c: "{:,.3f}" for c in summ.columns if c != "output"}),
                     hide_index=True, width="stretch")

        def unc_excel() -> bytes:
            buf = io.BytesIO()
            with pd.ExcelWriter(buf, engine="openpyxl") as w:
                pd.DataFrame([{"key": p.key, "parameter": p.label, "low": p.low, "high": p.high, "log": p.log}
                              for p in mc["params"]]).to_excel(w, sheet_name="inputs", index=False)
                summ.to_excel(w, sheet_name="summary_final_year", index=False)
                fin = mc["samples"].copy()
                for m_ in METRICS:
                    fin[m_] = mc["outputs"][m_][:, -1]
                fin.to_excel(w, sheet_name="runs_final_year", index_label="run")
                for i, m_ in enumerate(METRICS):
                    bands(mc, m_).to_excel(w, sheet_name=f"bands_{i+1}", index=False)
                pd.DataFrame({"sheet": [f"bands_{i+1}" for i in range(len(METRICS))], "output": list(METRICS)}).to_excel(
                    w, sheet_name="bands_index", index=False)
                tor_t.to_excel(w, sheet_name="tornado", index=False)
                pd.concat([importance(mc, m_).assign(output=m_) for m_ in METRICS]).to_excel(
                    w, sheet_name="importance", index=False)
                pd.DataFrame([{"output": m_, "topic": i.kind, "finding": i.title, "detail": i.text.replace("**", "")}
                              for m_ in METRICS for i in uncertainty_insights(mc, tor_t, m_)]).to_excel(
                    w, sheet_name="insights", index=False)
            return buf.getvalue()

        st.download_button("Download uncertainty results (Excel)", unc_excel(),
                           file_name="egypt_uncertainty_results.xlsx")
    else:
        howto("Press **▶ Run uncertainty analysis** to see how robust the results are and which inputs matter most.")

# ---------------------------------------------------------------- download
with tabs["Download"]:
    def to_excel() -> bytes:
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as w:
            pd.DataFrame([{"topic": i.kind, "finding": i.title, "detail": i.text.replace("**", "").replace("*", "")}
                          for i in ins_run + ins_scn]).to_excel(w, sheet_name="key_findings", index=False)
            scenario_table(scen_runs).T.to_excel(w, sheet_name="scenario_comparison", index_label="indicator")
            for rn, r in runs.items():
                tag = rn[:20].replace(" ", "_").replace("(", "").replace(")", "")
                pd.DataFrame(list(r["settings"].to_dict().items()), columns=["parameter", "value"]).to_excel(
                    w, sheet_name=f"{tag}_config"[:31], index=False)
                r["national"].to_excel(w, sheet_name=f"{tag}_national"[:31], index=False)
                yearly = r["zones"][(r["zones"]["time"] - r["zones"]["time"].round()).abs() < 1e-6]
                yearly.to_excel(w, sheet_name=f"{tag}_zones_yearly"[:31], index=False)
                r["zones"].to_excel(w, sheet_name=f"{tag}_zones_monthly"[:31], index=False)
        return buf.getvalue()

    st.write("An Excel file with the key findings, the S1/S2/S3 comparison, the settings, national totals and all "
             "variables by zone (yearly and monthly) for every run shown on screen.")
    st.download_button("Download Excel", data=to_excel(), file_name="egypt_simulation_results.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary")
