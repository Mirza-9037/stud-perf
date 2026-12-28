"""Presentation helpers for the Streamlit application."""
from __future__ import annotations

from html import escape
import streamlit as st
import streamlit.components.v1 as components


COLORS = {
    "ink": "#262626",
    "ink_soft": "#333333",
    "muted": "#5C5C5C",
    "rule": "#E0E0E0",
    "rule_soft": "#EEEEEE",
    "paper": "#FFFFFF",
    "ground": "#FFFFFF",
    "accent": "#9E3B3B",
    "accent_soft": "#F2F2F2",
    "pass": "#262626",
    "pass_soft": "#F0F0F0",
    "fail": "#9E3B3B",
    "fail_soft": "#F7EDED",
    "amber": "#5C5C5C",
    "amber_soft": "#F5F5F5",
}


def inject_theme() -> None:
    """Apply the shared Probability Atlas design system."""
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:wght@500;600;700;800&family=Source+Sans+3:wght@400;500;600;700&display=swap');
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,600&display=swap');

:root {
  --ink: #262626;
  --muted: #5C5C5C;
  --rule: #E0E0E0;
  --rule-soft: #EEEEEE;
  --paper: #FFFFFF;
  --ground: #FFFFFF;
  --accent: #9E3B3B;
  --accent-soft: #F2F2F2;
  --pass: #262626;
  --pass-soft: #F0F0F0;
  --fail: #9E3B3B;
  --fail-soft: #F7EDED;
  --amber: #5C5C5C;
  --radius-sm: 8px;
  --radius-md: 12px;
  --radius-lg: 16px;
  --shadow-xs: 0 1px 2px rgba(0, 0, 0, 0.04);
  --shadow-sm: 0 4px 16px rgba(0, 0, 0, 0.05);
}

body, .stApp {
  font-family: "Source Sans 3", -apple-system, BlinkMacSystemFont, sans-serif;
  background: var(--ground);
  color: var(--ink);
  -webkit-font-smoothing: antialiased;
}
.block-container {
  max-width: 1220px;
  padding: 2.2rem 2.6rem 5rem;
}
header[data-testid="stHeader"] { background: transparent; }

h1, h2, h3, .brand b, .stat strong, .rq-card__id {
  font-family: "Schibsted Grotesk", -apple-system, BlinkMacSystemFont, sans-serif !important;
  color: var(--ink);
  letter-spacing: -0.025em;
}
*:focus-visible {
  outline: 2px solid var(--accent) !important;
  outline-offset: 2px !important;
}

/* Sidebar */
section[data-testid="stSidebar"] { background: #000000; }
section[data-testid="stSidebar"] * { color: #E6E6E6; }
section[data-testid="stSidebar"] [role="radiogroup"] { gap: 2px; }
section[data-testid="stSidebar"] [role="radiogroup"] label {
  width: 100%; min-height: 44px; margin: 0; padding: 0.55rem 0.8rem; border-left: 3px solid transparent;
}
section[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display: none; }
section[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: #1A1A1A; }
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background: #262626; border-left-color: #B45353; }
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:focus-visible) { outline: 2px solid #FFFFFF; }
.brand { padding-bottom: 1rem; margin-bottom: 0.8rem; border-bottom: 1px solid #333333; }
.brand b { display: block; font-size: 1.5rem; color: #FFFFFF; }
.brand span { display: block; font-size: 0.9rem; color: #A3A3A3; }
.side-note { border-top: 1px solid #404040; padding-top: 1.1rem; margin-top: 0.8rem; font-size: 0.84rem; line-height: 1.5; }
.side-note strong { display: block; margin-bottom: 0.8rem; font-size: 0.95rem; }
.side-note .side-metric { display: flex; justify-content: space-between; align-items: center; gap: 0.75rem; padding: 0.4rem 0; border-bottom: 1px solid #292929; }
.side-note .side-metric:last-child { border-bottom: none; }

/* Page & section headers */
.page-head {
  margin-bottom: 1.7rem;
  padding-bottom: 1.25rem;
  border-bottom: 1px solid var(--rule);
}
.eyebrow {
  display: inline-block;
  font-size: 0.74rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--accent);
  background: var(--accent-soft);
  padding: 0.2rem 0.6rem;
  border-radius: 999px;
  margin-bottom: 0.65rem;
}
.page-head h1 {
  margin: 0;
  padding: 0;
  font-size: clamp(1.95rem, 3.4vw, 2.65rem);
  line-height: 1.08;
  font-weight: 800;
}
.page-head p {
  margin: 0.55rem 0 0;
  color: var(--muted);
  font-size: 1.04rem;
  line-height: 1.5;
  max-width: 72ch;
}
.section-head { margin: 2.3rem 0 0.85rem; }
.section-head h2 { margin: 0; padding: 0; font-size: 1.32rem; font-weight: 700; }
.section-head p { margin: 0.25rem 0 0; color: var(--muted); font-size: 0.96rem; max-width: 74ch; }

/* Select controls: visible boundary, clear hover and keyboard focus */
.stApp [data-testid="stSelectbox"] [data-baseweb="select"] > div {
  background: #FFFFFF !important;
  border: 1px solid #C8C8C8 !important;
  border-radius: 4px !important;
  min-height: 44px;
  transition: border-color 140ms ease, box-shadow 140ms ease;
}
.stApp [data-testid="stSelectbox"] [data-baseweb="select"]:hover > div {
  border-color: #777777 !important;
}
.stApp [data-testid="stSelectbox"] [data-baseweb="select"]:focus-within > div {
  border-color: #9E3B3B !important;
  box-shadow: 0 0 0 2px rgba(158, 59, 59, 0.15);
}

/* Compact, visual chart key for the sensitivity plot */
.chart-legend {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 1.25rem;
  margin: 0.4rem 0 1rem;
  color: #5C5C5C;
  font-size: 0.85rem;
}
.chart-legend__item { display: inline-flex; align-items: center; gap: 0.55rem; }
.chart-legend__dot {
  width: 11px; height: 11px; background: #FFFFFF; border: 2px solid #262626;
  border-radius: 50%; flex-shrink: 0;
}
.chart-legend__line { width: 26px; border-top: 2px dashed #6B6B6B; flex-shrink: 0; }

/* Input panel */
.panel-label {
  font-size: 0.78rem;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 0.35rem;
}

/* Metric Strip */
.stats {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(165px, 1fr));
  gap: 0.9rem;
  margin: 0.4rem 0 0.9rem;
}
.stat {
  background: var(--paper);
  border: 1px solid var(--rule);
  border-left: 3.5px solid var(--accent);
  border-radius: var(--radius-md);
  padding: 0.95rem 1.05rem;
  box-shadow: var(--shadow-xs);
}
.stat span {
  display: block;
  color: var(--muted);
  font-size: 0.8rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}
.stat strong {
  display: block;
  font-size: 1.85rem;
  font-weight: 800;
  line-height: 1.15;
  margin-top: 0.2rem;
  font-variant-numeric: tabular-nums;
}
.stat small {
  display: block;
  color: var(--muted);
  font-size: 0.82rem;
  margin-top: 0.15rem;
}

/* Research Question Cards */
.rq-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 0.9rem;
  margin: 0.6rem 0 1.2rem;
}
.rq-card {
  background: var(--paper);
  border: 1px solid var(--rule);
  border-radius: var(--radius-md);
  padding: 1rem 1.1rem;
  box-shadow: var(--shadow-xs);
}
.rq-card__id {
  display: inline-block;
  font-size: 0.78rem;
  font-weight: 800;
  color: var(--accent);
  background: var(--accent-soft);
  padding: 0.15rem 0.5rem;
  border-radius: 6px;
}
.rq-card__title { font-weight: 700; font-size: 1rem; margin: 0.45rem 0 0.25rem; color: var(--ink); }
.rq-card p { margin: 0; font-size: 0.88rem; color: var(--muted); line-height: 1.45; }
.rq-card small { display: block; margin-top: 0.5rem; font-size: 0.76rem; color: var(--accent); font-weight: 600; }

/* Paper Banner */
.paper-banner {
  background: var(--paper);
  border: 1px solid var(--rule);
  border-left: 4px solid var(--ink);
  border-radius: var(--radius-md);
  padding: 1.15rem 1.35rem;
  box-shadow: var(--shadow-xs);
  margin: 0.6rem 0 1.1rem;
}
.paper-banner__title {
  font-family: "Schibsted Grotesk", sans-serif;
  font-size: 1.12rem;
  font-weight: 700;
  color: var(--ink);
}
.paper-banner__authors {
  margin: 0.35rem 0 0.2rem;
  color: #333333;
  font-size: 0.92rem;
  line-height: 1.45;
}
.paper-banner__affil { color: var(--muted); font-size: 0.84rem; font-weight: 600; }

/* Callout */
.note {
  border: 1px solid var(--rule);
  border-left: 4px solid var(--tone);
  background: var(--paper);
  padding: 0.9rem 1.15rem;
  border-radius: 0 var(--radius-md) var(--radius-md) 0;
  margin: 0.65rem 0 1rem;
  box-shadow: var(--shadow-xs);
}
.note strong { display: block; color: var(--ink); font-size: 0.94rem; }
.note p { margin: 0.22rem 0 0; color: #444444; font-size: 0.92rem; line-height: 1.48; }

/* Charts, expanders, tabs, buttons */
[data-testid="stPlotlyChart"] {
  background: var(--paper);
  border: 1px solid var(--rule);
  border-radius: var(--radius-lg);
  overflow: hidden;
  box-shadow: var(--shadow-xs);
  padding: 0.25rem;
}
[data-testid="stExpander"] {
  background: var(--paper);
  border: 1px solid var(--rule) !important;
  border-radius: var(--radius-md) !important;
}
[data-testid="stTabs"] [role="tablist"] {
  gap: 0.35rem;
  border-bottom: 1px solid var(--rule);
}
[data-testid="stTabs"] [role="tab"] {
  font-weight: 600;
  font-size: 0.92rem;
  border-radius: var(--radius-sm) var(--radius-sm) 0 0;
  padding: 0.5rem 0.95rem;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
  color: var(--accent);
}
[data-testid="stButton"] button, [data-testid="stDownloadButton"] button {
  min-height: 42px;
  border-radius: var(--radius-sm);
  font-weight: 600;
  border: 1px solid var(--rule);
  transition: border-color 140ms ease, background-color 140ms ease, transform 120ms ease;
}
[data-testid="stButton"] button:hover, [data-testid="stDownloadButton"] button:hover {
  border-color: var(--accent);
  color: var(--accent);
}

@media (prefers-reduced-motion: reduce) {
  * { transition: none !important; animation: none !important; }
}
@media (max-width: 640px) {
  .block-container { padding: 3.4rem 1rem 3rem; }
}
.stApp { background: #FFFFFF; }
.stApp [data-testid="stMain"] :is(p, label, button, li) { font-family: "IBM Plex Sans", Arial, sans-serif; }
.stApp [data-testid="stMain"] :is(h1, h2) { font-family: "Source Serif 4", Georgia, serif !important; color: #000; letter-spacing: 0; }
.stApp .page-head { border-bottom: 1px solid #000; margin-bottom: 1.4rem; padding-bottom: 0.9rem; }
.stApp .page-head p, .stApp .section-head p { color: #5C5C5C; }
.stApp .section-head { margin-top: 2.4rem; border-top: 1px solid #E6E6E6; padding-top: 1.2rem; }
.stApp [data-testid="stPlotlyChart"] { border: 0; box-shadow: none; padding: 0; border-radius: 0; }
.stApp [data-testid="stExpander"], .stApp [data-testid="stExpander"] details { border-color: #E6E6E6 !important; border-radius: 4px !important; }
.stApp [data-testid="stButton"] button, .stApp [data-testid="stDownloadButton"] button { border-radius: 4px; border-color: #262626; }
.stApp [data-testid="stTabs"] [role="tab"][aria-selected="true"] { color: #000; }
.stApp [data-testid="stButton"] button:is(:hover,:focus,:active), .stApp [data-testid="stDownloadButton"] button:is(:hover,:focus,:active) { color: #9E3B3B; border-color: #9E3B3B; background: #FFF; }
.stApp .note { border: 0; border-left: 3px solid #9E3B3B; border-radius: 0; box-shadow: none; }

/* Shared research-page components */
.stApp { background: #FFFFFF; }
.stApp .page-ref { color: #5C5C5C; font-size: 0.85rem; margin-top: 0.4rem; }
.stApp .finding { font-family: "Source Serif 4", Georgia, serif; font-size: 1.3rem; line-height: 1.45; color: #000;
  border-left: 3px solid #9E3B3B; padding: 0.1rem 0 0.1rem 1rem; margin: 0 0 1.6rem; max-width: 62ch; }
.stApp .stats { gap: 0 1.6rem; }
.stApp .stat { border: 0; border-top: 2px solid #000; border-radius: 0; box-shadow: none; background: none; padding: 0.6rem 0 1rem; }
.stApp .flow { list-style: none; padding: 0; margin: 0.5rem 0 1rem; display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 1rem; counter-reset: s; }
.stApp .flow li { counter-increment: s; border-top: 2px solid #000; padding-top: 0.6rem; margin: 0; }
.stApp .flow li::before { content: counter(s); font-family: "Source Serif 4", Georgia, serif; font-size: 1.5rem; display: block; }
.stApp .flow b { display: block; }
.stApp .flow span { color: #5C5C5C; font-size: 0.9rem; }
.stApp [data-testid="stTabs"] [role="tablist"] { overflow-x: auto; }
.stApp .paper-banner { border: 0; border-top: 2px solid #000; border-radius: 0; box-shadow: none; background: none; padding: 0.8rem 0 1rem; }
.stApp .rq-card { border: 0; border-top: 2px solid #000; border-radius: 0; box-shadow: none; background: none; padding: 0.8rem 0 1rem; }
@media (max-width: 900px) { .stApp .flow { grid-template-columns: 1fr; } }
</style>
        """,
        unsafe_allow_html=True,
    )


def sidebar_brand() -> None:
    st.sidebar.markdown(
        '<div class="brand"><b>StudPerf</b>'
        '<span>Student pass probability</span></div>',
        unsafe_allow_html=True,
    )


def sidebar_model_card(dataset_name: str, rows: int, accuracy: float, split: str) -> None:
    st.sidebar.markdown(
        f'<div class="side-note">'
        f'<strong>{escape(dataset_name)}</strong>'
        f'<div class="side-metric"><span>Records</span><span>{rows:,}</span></div>'
        f'<div class="side-metric"><span>Held-out accuracy</span><span>{accuracy:.1%}</span></div>'
        f'<div class="side-metric"><span>Split</span><span>{escape(split)}</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def page_header(title: str, description: str, reference: str | None = None) -> None:
    ref = f'<div class="page-ref">{escape(reference)}</div>' if reference else ""
    st.markdown(f'<div class="page-head"><h1>{escape(title)}</h1><p>{escape(description)}</p>{ref}</div>',
                unsafe_allow_html=True)


def section_header(title: str, description: str | None = None) -> None:
    detail = f"<p>{escape(description)}</p>" if description else ""
    st.markdown(f'<div class="section-head"><h2>{escape(title)}</h2>{detail}</div>', unsafe_allow_html=True)


def metric_strip(items: list[tuple[str, str, str]]) -> None:
    cells = "".join(
        f'<div class="stat"><span>{escape(a)}</span><strong>{escape(b)}</strong>'
        f'<small>{escape(c)}</small></div>'
        for a, b, c in items
    )
    st.markdown(f'<div class="stats">{cells}</div>', unsafe_allow_html=True)


def rq_cards(rqs: list[tuple[str, str, str, str]]) -> None:
    cards = "".join(
        f'<div class="rq-card"><span class="rq-card__id">{escape(rid)}</span>'
        f'<div class="rq-card__title">{escape(title)}</div>'
        f'<p>{escape(desc)}</p>'
        f'<small>See: {escape(page)}</small></div>'
        for rid, title, desc, page in rqs
    )
    st.markdown(f'<div class="rq-grid">{cards}</div>', unsafe_allow_html=True)


def paper_banner(title: str, authors: list[str], affiliation: str) -> None:
    st.markdown(
        f'<div class="paper-banner">'
        f'<div class="paper-banner__title">{escape(title)}</div>'
        f'<div class="paper-banner__authors">{escape(" · ".join(authors))}</div>'
        f'<div class="paper-banner__affil">{escape(affiliation)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def probability_result(probability: float, threshold: float, prior: float) -> None:
    passed = probability >= threshold
    label = "Likely pass" if passed else "Likely fail"
    st.markdown(
        f'<div class="result result--{"pass" if passed else "fail"}" role="status">'
        f'<div class="result__verdict">{label}</div>'
        f'<div class="result__number">{probability:.1%}</div>'
        f'<div class="result__caption">chance of passing, {1 - probability:.1%} chance of failing</div>'
        f'<div class="scale" role="img" aria-label="Pass probability {probability:.1%}, threshold {threshold:.0%}">'
        f'<div class="scale__fill" style="width:{probability:.2%}"></div>'
        f'<div class="scale__threshold" style="left:{threshold:.2%}"></div>'
        f'<div class="scale__prior" style="left:{prior:.2%}"></div></div>'
        f'<div class="scale__ends"><span>0%</span><span>100%</span></div>'
        f'<div class="scale__key"><span><i class="key-line"></i>Threshold {threshold:.0%}</span>'
        f'<span><i class="key-dot"></i>Starting odds {prior:.1%}</span></div></div>',
        unsafe_allow_html=True,
    )


def inject_predict_theme() -> None:
    """New design, applied to the Predict page only until it is approved."""
    st.markdown(
        """
<style>
.result { background: #262626; color: #FFF; border-radius: 4px; padding: 1.6rem 1.8rem; font-family: "IBM Plex Sans", Arial, sans-serif; }
.result--fail { background: #8A3232; }
.result__verdict { font-family: "Source Serif 4", Georgia, serif; font-size: 1.9rem; font-weight: 600; }
.result__number { font-size: clamp(3.6rem, 7vw, 5.6rem); font-weight: 600; line-height: 1.05; font-variant-numeric: tabular-nums; }
.result__caption { color: #E6E6E6; }
.scale { position: relative; height: 14px; margin-top: 1.5rem; background: rgba(255,255,255,0.22); }
.scale__fill { height: 100%; background: #FFF; }
.scale__threshold { position: absolute; top: -7px; bottom: -7px; width: 3px; margin-left: -1.5px; background: #000; outline: 1px solid #FFF; }
.scale__prior { position: absolute; top: 2px; width: 10px; height: 10px; margin-left: -5px; border-radius: 50%; background: #8C8C8C; border: 2px solid #000; box-sizing: border-box; }
.scale__ends, .scale__key { display: flex; justify-content: space-between; flex-wrap: wrap; gap: 0.3rem 1.2rem; font-size: 0.82rem; margin-top: 0.55rem; color: #E6E6E6; }
.scale__key { justify-content: flex-start; }
.key-line, .key-dot { display: inline-block; margin-right: 0.4rem; vertical-align: -1px; }
.key-line { width: 3px; height: 13px; background: #000; outline: 1px solid #FFF; }
.key-dot { width: 10px; height: 10px; border-radius: 50%; background: #8C8C8C; border: 2px solid #000; box-sizing: border-box; }
.st-key-predict_top [data-testid="stSlider"] [role="slider"] { width: 22px; height: 22px; border: 3px solid #FFF; box-shadow: 0 0 0 2px #9E3B3B; }
.st-key-predict_top [data-testid="stSliderThumbValue"] { font-size: 1rem; font-weight: 600; white-space: nowrap; }
.st-key-predict_top [data-testid="stSliderTickBar"] { opacity: 1 !important; color: #5C5C5C; }
.st-key-predict_top [data-testid="stSlider"] [data-testid="stWidgetLabel"] { margin-bottom: 0.55rem; min-height: 0; }
.st-key-predict_top [data-testid="stSlider"] { margin-bottom: 0.5rem; }
.st-key-predict_top [data-testid="stColumn"]:first-child { border-top: 2px solid #000; padding-top: 1rem; }
.stApp .page-head { border-bottom: 0; margin-bottom: 0.6rem; }
@media (max-width: 640px) {
  .st-key-predict_top [data-testid="stHorizontalBlock"] { flex-direction: column-reverse; }
  .st-key-predict_top [data-testid="stColumn"] { flex: 0 0 auto !important; width: 100% !important; }
  .stApp .page-head h1 { font-size: 1.7rem; }
  .stApp .page-head p { display: none; }
  .result { padding: 1rem 1.1rem; }
  .result__verdict { font-size: 1.4rem; }
  .result__number { font-size: 3rem; }
  .scale { margin-top: 0.8rem; }
  .scale__ends { display: none; }
  .stApp .block-container { padding-top: 3.2rem; }
}
</style>
        """,
        unsafe_allow_html=True,
    )


def finding(text: str) -> None:
    st.markdown(f'<p class="finding">{escape(text)}</p>', unsafe_allow_html=True)


def flow(steps: list[tuple[str, str]]) -> None:
    items = "".join(f"<li><b>{escape(a)}</b><span>{escape(b)}</span></li>" for a, b in steps)
    st.markdown(f'<ol class="flow">{items}</ol>', unsafe_allow_html=True)


def callout(title: str, body: str, tone: str = "accent") -> None:
    st.markdown(
        f'<div class="note" style="--tone:{COLORS.get(tone, COLORS["muted"])}">'
        f'<strong>{escape(title)}</strong><p>{escape(body)}</p></div>',
        unsafe_allow_html=True,
    )


def style_figure(fig):
    """Apply a consistent Plotly presentation."""
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor=COLORS["paper"],
        plot_bgcolor=COLORS["paper"],
        # A system font: web fonts that load late make Plotly mis-measure and clip text.
        font={"family": "Arial, Helvetica, sans-serif", "color": COLORS["ink"], "size": 12},
        title_text="",
        margin={"l": 24, "r": 24, "t": 44, "b": 28},
        legend={"orientation": "h", "y": 1.04, "yanchor": "bottom", "x": 0},
        hoverlabel={"bgcolor": COLORS["ink"], "font_color": "white", "bordercolor": COLORS["ink"]},
    )
    fig.update_xaxes(showgrid=False, zeroline=False, automargin=True, linecolor=COLORS["rule"])
    fig.update_yaxes(gridcolor="#EEEEEE", zeroline=False, automargin=True, linecolor=COLORS["rule"])
    return fig


PLOT_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
    "toImageButtonOptions": {"format": "png", "scale": 2},
}


def reset_scroll_when_page_changes(page: str) -> None:
    """Reset the parent Streamlit document after a navigation change."""
    if st.session_state.get("_last_visible_page") != page:
        st.session_state["_last_visible_page"] = page
        components.html(
            "<script>window.parent.scrollTo({top:0,left:0,behavior:'instant'});</script>",
            height=0,
        )
