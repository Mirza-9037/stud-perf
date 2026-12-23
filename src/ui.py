"""Presentation helpers for the Streamlit application."""
from __future__ import annotations

from html import escape
import streamlit as st
import streamlit.components.v1 as components


COLORS = {
    "ink": "#17203D",
    "ink_soft": "#28355E",
    "muted": "#566079",
    "rule": "#DCE0EC",
    "rule_soft": "#EAEDF5",
    "paper": "#FFFFFF",
    "ground": "#F3F4F9",
    "accent": "#3447D4",
    "accent_soft": "#EEF0FC",
    "pass": "#0B7A70",
    "pass_soft": "#E9F5F3",
    "fail": "#C2461B",
    "fail_soft": "#FCF0EB",
    "amber": "#A86A00",
    "amber_soft": "#FBF5E8",
}


def inject_theme() -> None:
    """Apply the shared Probability Atlas design system."""
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:wght@500;600;700;800&family=Source+Sans+3:wght@400;500;600;700&display=swap');

:root {
  --ink: #17203D;
  --muted: #566079;
  --rule: #DCE0EC;
  --rule-soft: #EAEDF5;
  --paper: #FFFFFF;
  --ground: #F3F4F9;
  --accent: #3447D4;
  --accent-soft: #EEF0FC;
  --pass: #0B7A70;
  --pass-soft: #E9F5F3;
  --fail: #C2461B;
  --fail-soft: #FCF0EB;
  --amber: #A86A00;
  --radius-sm: 8px;
  --radius-md: 12px;
  --radius-lg: 16px;
  --shadow-xs: 0 1px 2px rgba(23, 32, 61, 0.04);
  --shadow-sm: 0 4px 16px rgba(23, 32, 61, 0.05);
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

h1, h2, h3, .brand b, .verdict__number, .stat strong, .rq-card__id {
  font-family: "Schibsted Grotesk", -apple-system, BlinkMacSystemFont, sans-serif !important;
  color: var(--ink);
  letter-spacing: -0.025em;
}
*:focus-visible {
  outline: 2px solid var(--accent) !important;
  outline-offset: 2px !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #17203D 0%, #121A33 100%);
  border-right: 1px solid rgba(255, 255, 255, 0.06);
}
section[data-testid="stSidebar"] * { color: #E8EAF5; }
section[data-testid="stSidebar"] [role="radiogroup"] { gap: 0.25rem; }
section[data-testid="stSidebar"] [role="radiogroup"] label {
  padding: 0.6rem 0.85rem;
  border-radius: var(--radius-sm);
  width: 100%;
  transition: background-color 140ms ease, transform 140ms ease;
  border-left: 3px solid transparent;
}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover {
  background: rgba(255, 255, 255, 0.07);
}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background: rgba(52, 71, 212, 0.92);
  border-left-color: #9FB0FF;
  font-weight: 600;
}
.brand {
  padding-bottom: 1.1rem;
  margin-bottom: 1rem;
  border-bottom: 1px solid rgba(255, 255, 255, 0.12);
}
.brand b { display: block; font-size: 1.55rem; color: #FFFFFF; line-height: 1.1; }
.brand span { display: block; color: #B7BDD8; font-size: 0.9rem; margin-top: 0.25rem; }
.brand .pill {
  display: inline-block;
  margin-top: 0.6rem;
  padding: 0.16rem 0.55rem;
  border-radius: 999px;
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  background: rgba(159, 176, 255, 0.16);
  color: #D6DDFF;
  border: 1px solid rgba(159, 176, 255, 0.26);
}
.side-note {
  border-top: 1px solid rgba(255, 255, 255, 0.12);
  padding-top: 1rem;
  margin-top: 1.2rem;
  font-size: 0.86rem;
  line-height: 1.55;
  color: #C7CEE6;
}
.side-note strong { color: #FFFFFF; display: block; margin-bottom: 0.15rem; font-size: 0.88rem; }
.side-note .side-metric {
  display: flex;
  justify-content: space-between;
  padding: 0.18rem 0;
  border-bottom: 1px solid rgba(255, 255, 255, 0.06);
}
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

/* Input panel */
.panel-label {
  font-size: 0.78rem;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 0.35rem;
}

/* Signature Probability Verdict Card */
.verdict {
  background: var(--paper);
  border: 1px solid var(--rule);
  border-top: 5px solid var(--tone);
  border-radius: var(--radius-lg);
  padding: 1.45rem 1.65rem 1.35rem;
  box-shadow: var(--shadow-sm);
}
.verdict__top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 0.75rem;
  flex-wrap: wrap;
}
.verdict__label {
  font-size: 0.88rem;
  font-weight: 600;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.05em;
}
.verdict__badge {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.24rem 0.7rem;
  border-radius: 999px;
  background: var(--tone-soft);
  color: var(--tone);
  font-size: 0.85rem;
  font-weight: 700;
}
.verdict__number {
  font-size: clamp(3.3rem, 6.5vw, 4.9rem);
  font-weight: 800;
  line-height: 1.02;
  margin-top: 0.45rem;
  font-variant-numeric: tabular-nums;
}
.prob-bar {
  position: relative;
  height: 10px;
  border-radius: 999px;
  background: var(--fail-soft);
  overflow: visible;
  margin: 0.9rem 0 0.5rem;
  border: 1px solid var(--rule-soft);
}
.prob-bar__fill {
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, var(--pass), #14A092);
  transition: width 220ms ease;
}
.prob-bar__mark {
  position: absolute;
  top: -4px;
  bottom: -4px;
  width: 2px;
  background: var(--ink);
  border-radius: 2px;
}
.verdict__meta {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.75rem;
  margin-top: 0.85rem;
  padding-top: 0.85rem;
  border-top: 1px solid var(--rule-soft);
}
.verdict__meta span { display: block; font-size: 0.78rem; color: var(--muted); }
.verdict__meta strong { display: block; font-size: 1rem; font-weight: 700; color: var(--ink); font-variant-numeric: tabular-nums; }
.verdict__foot { margin: 0.7rem 0 0; color: var(--muted); font-size: 0.86rem; }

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
  color: #36415E;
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
.note p { margin: 0.22rem 0 0; color: #414B66; font-size: 0.92rem; line-height: 1.48; }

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
  .verdict__meta { grid-template-columns: 1fr 1fr; }
}
</style>
        """,
        unsafe_allow_html=True,
    )


def sidebar_brand() -> None:
    st.sidebar.markdown(
        '<div class="brand"><b>StudPerf</b>'
        '<span>Pass probability, shown step by step</span>'
        '<span class="pill">Naive Bayes · UCI</span></div>',
        unsafe_allow_html=True,
    )


def sidebar_model_card(dataset_name: str, rows: int, accuracy: float) -> None:
    st.sidebar.markdown(
        f'<div class="side-note">'
        f'<strong>{escape(dataset_name)}</strong>'
        f'<div class="side-metric"><span>Records</span><span>{rows:,}</span></div>'
        f'<div class="side-metric"><span>Held-out accuracy</span><span>{accuracy:.1%}</span></div>'
        f'<div class="side-metric"><span>Split</span><span>80 / 20</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def page_header(title: str, description: str, eyebrow: str | None = None) -> None:
    tag = f'<span class="eyebrow">{escape(eyebrow)}</span>' if eyebrow else ""
    st.markdown(
        f'<div class="page-head">{tag}<h1>{escape(title)}</h1><p>{escape(description)}</p></div>',
        unsafe_allow_html=True,
    )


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


def probability_result(probability: float, threshold: float) -> None:
    passed = probability >= threshold
    tone = COLORS["pass" if passed else "fail"]
    tone_soft = COLORS["pass_soft" if passed else "fail_soft"]
    label = "Likely pass" if passed else "Likely fail"
    pct = max(0.0, min(100.0, probability * 100))
    thresh_pct = max(0.0, min(100.0, threshold * 100))
    st.markdown(
        f'<div class="verdict" style="--tone:{tone};--tone-soft:{tone_soft}">'
        f'<div class="verdict__top">'
        f'<span class="verdict__label">Estimated chance of passing</span>'
        f'<span class="verdict__badge">{label}</span>'
        f'</div>'
        f'<div class="verdict__number">{probability:.1%}</div>'
        f'<div class="prob-bar" aria-label="Pass probability meter">'
        f'<div class="prob-bar__fill" style="width:{pct:.1f}%"></div>'
        f'<div class="prob-bar__mark" style="left:{thresh_pct:.1f}%" title="Decision threshold {threshold:.0%}"></div>'
        f'</div>'
        f'<div class="verdict__meta">'
        f'<div><span>Fail probability</span><strong>{1 - probability:.1%}</strong></div>'
        f'<div><span>Threshold</span><strong>{threshold:.0%}</strong></div>'
        f'<div><span>Out of 100 similar</span><strong>~{round(probability * 100)} pass</strong></div>'
        f'</div>'
        f'<p class="verdict__foot">Retrospective model estimate based on UCI data — not a guaranteed outcome.</p>'
        f'</div>',
        unsafe_allow_html=True,
    )


def callout(title: str, body: str, tone: str = "accent") -> None:
    st.markdown(
        f'<div class="note" style="--tone:{COLORS.get(tone, "#A86A00")}">'
        f'<strong>{escape(title)}</strong><p>{escape(body)}</p></div>',
        unsafe_allow_html=True,
    )


def style_figure(fig):
    """Apply a consistent Plotly presentation."""
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor=COLORS["paper"],
        plot_bgcolor=COLORS["paper"],
        font={"family": "Source Sans 3, -apple-system, sans-serif", "color": COLORS["ink"], "size": 13},
        margin={"l": 24, "r": 24, "t": 44, "b": 28},
        legend={"orientation": "h", "y": 1.04, "yanchor": "bottom", "x": 0},
        hoverlabel={"bgcolor": COLORS["ink"], "font_color": "white", "bordercolor": COLORS["ink"]},
        title={"font": {"family": "Schibsted Grotesk, sans-serif", "size": 15, "color": COLORS["ink"]}, "x": 0.02},
    )
    fig.update_xaxes(showgrid=False, zeroline=False, automargin=True, linecolor=COLORS["rule"])
    fig.update_yaxes(gridcolor="#EEF0F6", zeroline=False, automargin=True, linecolor=COLORS["rule"])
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
