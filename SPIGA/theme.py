"""Colours, Plotly template and CSS for the dashboard (one place for the look)."""
from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

from .data import ZONE_LABELS, ZONES

# Text and surfaces
INK = "#191919"
INK_2 = "#5b6474"
GRID = "#eceff3"
AXIS = "#c9ced6"
ACCENT = "#1b64be"
NAVY = "#0e2a47"

# Categorical colours, fixed order (validated palette: blue, orange, aqua, yellow, magenta).
ZONE_COLORS = dict(zip([ZONE_LABELS[z] for z in ZONES], ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
# Scenarios: S1 blue, S2 aqua (resilience), S3 orange (problematic); a modified run is violet.
SCENARIO_COLORS = {"S1 Continuity": "#257de0", "S2 Rural Resilience": "#00b894", "S3 Problematic": "#f47230"}
CUSTOM_RUN_COLOR = "#6a4ce2"
# Diverging pair for "pushes out" (+) / "keeps in" (−)
PUSH_OUT = "#ec4647"
KEEP_IN = "#257de0"

FONT = "Inter, 'Segoe UI', system-ui, -apple-system, sans-serif"


def run_color(name: str) -> str:
    return SCENARIO_COLORS.get(name, CUSTOM_RUN_COLOR)


def register_plotly_template() -> None:
    t = go.layout.Template()
    t.layout = go.Layout(
        font=dict(family=FONT, size=13, color=INK),
        title=dict(font=dict(size=15, color=INK), x=0, xanchor="left", y=0.97),
        paper_bgcolor="white", plot_bgcolor="white",
        colorway=list(ZONE_COLORS.values()),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="white", bordercolor=AXIS, font=dict(family=FONT, color=INK)),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, title_text="",
                    font=dict(size=12, color=INK_2)),
        margin=dict(t=60, b=20, l=10, r=10),
        xaxis=dict(showgrid=False, linecolor=AXIS, ticks="outside", tickcolor=AXIS, title_text="",
                   tickfont=dict(color=INK_2)),
        yaxis=dict(gridcolor=GRID, zeroline=False, linecolor="rgba(0,0,0,0)", tickfont=dict(color=INK_2),
                   title_font=dict(color=INK_2, size=12)),
    )
    t.data.scatter = [go.Scatter(line=dict(width=2))]
    t.data.bar = [go.Bar(marker=dict(line=dict(width=0)))]
    pio.templates["cerere"] = t
    pio.templates.default = "plotly_white+cerere"


CSS = f"""
<style>
html, body, [class*="css"] {{ font-family: {FONT}; }}
.block-container {{ padding-top: 3.2rem; max-width: 1500px; }}
/* header */
.hero {{ background: linear-gradient(120deg, {NAVY} 0%, #1b4f86 100%); color: #fff; border-radius: 14px;
        padding: 20px 26px 18px; margin-bottom: 14px; }}
.hero h1 {{ color: #fff; font-size: 1.65rem; margin: 0 0 2px 0; padding: 0; font-weight: 700; }}
.hero p {{ color: #d4e2f2; margin: 4px 0 10px 0; font-size: .95rem; line-height: 1.45; max-width: 980px; }}
.chip {{ display: inline-block; background: rgba(255,255,255,.14); color: #fff; border-radius: 999px;
        padding: 2px 11px; margin: 2px 6px 2px 0; font-size: .8rem; }}
.chip b {{ font-weight: 650; }}
/* logos and credits */
.logo-strip {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: center; gap: 28px;
        background: #fff; border: 1px solid #e3e7ee; border-radius: 12px; padding: 10px 20px; margin-bottom: 12px; }}
.logo-strip figure {{ margin: 0; display: flex; flex-direction: column; align-items: center; gap: 4px; }}
.logo-strip img {{ max-width: 260px; object-fit: contain; }}
.logo-strip figcaption {{ color: {INK_2}; text-align: center; line-height: 1.3; font-size: .72rem; text-transform: uppercase; letter-spacing: .05em; }}
.about-us {{ display: flex; align-items: center; gap: 22px; background: #fff; border: 1px solid #e3e7ee;
        border-radius: 12px; padding: 16px 22px; max-width: 620px; }}
.about-us img {{ height: 84px; width: auto; }}
.about-us-lead {{ color: {INK_2}; font-size: .8rem; text-transform: uppercase; letter-spacing: .05em; }}
.about-us-name {{ font-size: 1.25rem; font-weight: 700; margin: 2px 0 4px; }}
.about-us a {{ color: #1b64be; font-size: .95rem; }}
.app-footer {{ margin-top: 28px; padding: 12px 4px; border-top: 1px solid #e3e7ee; color: {INK_2};
        font-size: .82rem; text-align: center; }}
.app-footer-logo {{ margin-bottom: 6px; }}
.app-footer-logo img {{ height: 48px; width: auto; }}
.sb-credits {{ color: {INK_2}; font-size: .78rem; line-height: 1.4; margin-top: 18px; }}
/* KPI cards */
.kpi-row {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin: 4px 0 6px; }}
.kpi {{ background: #fff; border: 1px solid #e3e7ee; border-radius: 12px; padding: 13px 16px 12px;
       box-shadow: 0 1px 2px rgba(16,24,40,.05); }}
.kpi .lbl {{ font-size: .74rem; color: {INK_2}; text-transform: uppercase; letter-spacing: .05em; font-weight: 600; }}
.kpi .val {{ font-size: 1.75rem; font-weight: 700; color: {INK}; line-height: 1.2; margin-top: 3px; }}
.kpi .dlt {{ font-size: .86rem; color: {INK_2}; margin-top: 2px; }}
.kpi .dlt .up {{ color: #0a7a3a; font-weight: 600; }}
.kpi .dlt .down {{ color: #b42318; font-weight: 600; }}
.kpi .dlt .flat {{ color: {INK_2}; font-weight: 600; }}
.kpi .hint {{ font-size: .76rem; color: #8a93a3; margin-top: 4px; }}
/* insight cards */
.ins-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 12px; margin: 6px 0 10px; }}
.ins {{ background: #fff; border: 1px solid #e3e7ee; border-left: 4px solid {ACCENT}; border-radius: 10px;
       padding: 12px 15px; }}
.ins .tag {{ display: inline-block; font-size: .7rem; font-weight: 700; letter-spacing: .06em; text-transform: uppercase;
            color: {ACCENT}; background: #e8f1fc; border-radius: 4px; padding: 1px 7px; margin-bottom: 5px; }}
.ins .ttl {{ font-weight: 650; color: {INK}; font-size: .98rem; margin-bottom: 3px; }}
.ins .txt {{ color: #3b4250; font-size: .88rem; line-height: 1.45; }}
.ins.scn {{ border-left-color: #00a888; }} .ins.scn .tag {{ color: #00795f; background: #e0f6f1; }}
.ins.unc {{ border-left-color: #6a4ce2; }} .ins.unc .tag {{ color: #5236c8; background: #efebfd; }}
/* section titles */
.sec {{ font-size: 1.12rem; font-weight: 700; color: {INK}; margin: 18px 0 2px; }}
.sec-sub {{ color: {INK_2}; font-size: .88rem; margin-bottom: 6px; }}
.howto {{ color: {INK_2}; font-size: .83rem; margin: -6px 0 16px; padding-left: 2px; }}
/* tabs */
/* tabs: a bar of larger buttons, the active one filled (role selectors work on old and new Streamlit) */
.stTabs [role="tablist"] {{ gap: 4px; flex-wrap: wrap; overflow: visible !important; background: #f3f6fa; border: 1px solid #e3e7ee;
        border-radius: 12px; padding: 6px; margin-bottom: 10px; }}
.stTabs [role="tab"] {{ height: auto !important; padding: 8px 15px !important; border-radius: 9px;
        background: transparent; color: #3b4250 !important; transition: background .15s, color .15s; }}
.stTabs [role="tab"] p {{ font-size: 1.02rem !important; font-weight: 600; color: inherit; }}
.stTabs [role="tab"]:hover {{ background: #e4ecf7; color: {NAVY} !important; }}
.stTabs [role="tab"][aria-selected="true"] {{ background: {NAVY} !important; color: #fff !important;
        box-shadow: 0 1px 3px rgba(14,42,71,.25); }}
.stTabs [role="tab"][aria-selected="true"] p {{ color: #fff !important; }}
.stTabs .react-aria-SelectionIndicator, .stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {{ display: none !important; }}
section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {{ font-size: .95rem; margin-top: .6rem; }}
/* data agent */
.agent-hero {{ background: linear-gradient(120deg, #3b2a8f 0%, #1b4f86 60%, #00795f 100%); color: #fff;
              border-radius: 16px; padding: 22px 28px 18px; margin: 4px 0 16px; }}
.agent-hero h2 {{ color: #fff; font-size: 1.55rem; margin: 0 0 4px 0; padding: 0; font-weight: 750; }}
.agent-hero p {{ color: #e2e8f5; margin: 0 0 12px 0; font-size: .95rem; line-height: 1.45; }}
.steps {{ display: flex; gap: 8px; flex-wrap: wrap; margin-top: 6px; }}
.step {{ background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.25); color: #dfe6f3;
        border-radius: 999px; padding: 4px 14px; font-size: .82rem; font-weight: 600; }}
.step.done {{ background: #ffffff; color: #1b4f86; border-color: #fff; }}
.step.now {{ background: #ffd166; color: #3b2a8f; border-color: #ffd166; }}
.cov {{ background: #eef1f6; border-radius: 999px; height: 14px; overflow: hidden; margin: 6px 0 4px; display: flex; }}
.cov .f {{ background: #0a9a5a; }} .cov .l {{ background: #f2b441; }} .cov .r {{ background: #e0605a; }}
.cov-legend {{ font-size: .8rem; color: {INK_2}; margin-bottom: 10px; }}
.cov-legend span {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin: 0 4px 0 10px; }}
.scn-desc {{ font-size: .8rem; color: {INK_2}; margin: -4px 0 6px; line-height: 1.35; }}
</style>
"""
