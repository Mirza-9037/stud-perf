"""Presentation helpers for the Streamlit application."""
from __future__ import annotations

from html import escape
import streamlit as st
import streamlit.components.v1 as components


COLORS = {
    "ink": "#17203D",
    "muted": "#566079",
    "rule": "#DCE0EC",
    "paper": "#FFFFFF",
    "ground": "#F3F4F9",
    "accent": "#3447D4",
    "pass": "#0B7A70",
    "fail": "#C2461B",
}


def inject_theme() -> None:
    """Apply the shared design system."""
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:wght@500;700;800&family=Source+Sans+3:wght@400;600&display=swap');
body, .stApp { font-family: "Source Sans 3", sans-serif; background: #F3F4F9; color: #17203D; }
.block-container { max-width: 1180px; padding: 2.5rem 2.5rem 5rem; }
header[data-testid="stHeader"] { background: transparent; }
h1, h2, h3, .brand b, .verdict__number, .stat strong {
  font-family: "Schibsted Grotesk", sans-serif !important; color: #17203D; letter-spacing: -.02em; }
*:focus-visible { outline: 2px solid #3447D4 !important; outline-offset: 2px !important; }

section[data-testid="stSidebar"] { background: #17203D; }
section[data-testid="stSidebar"] * { color: #E8EAF5; }
section[data-testid="stSidebar"] [role="radiogroup"] { gap: .2rem; }
section[data-testid="stSidebar"] [role="radiogroup"] label { padding: .55rem .7rem; border-radius: 8px; width: 100%; }
section[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: #232E54; }
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background: #3447D4; }
.brand b { display: block; font-size: 1.5rem; color: #FFF; }
.brand span { display: block; color: #B7BDD8; margin-bottom: 1rem; }
.side-note { border-top: 1px solid #38446E; padding-top: .9rem; margin-top: 1rem; font-size: .9rem; line-height: 1.5; }

.page-head { margin-bottom: 1.6rem; }
.page-head h1 { margin: 0; padding: 0; font-size: clamp(1.9rem, 3.4vw, 2.7rem); line-height: 1.1; font-weight: 800; }
.page-head p { margin: .6rem 0 0; color: #566079; font-size: 1.05rem; max-width: 68ch; }
.section-head { margin: 2.4rem 0 .8rem; }
.section-head h2 { margin: 0; padding: 0; font-size: 1.35rem; }
.section-head p { margin: .25rem 0 0; color: #566079; max-width: 72ch; }

.verdict { background: #FFF; border: 1px solid #DCE0EC; border-top: 6px solid var(--tone); border-radius: 14px; padding: 1.3rem 1.5rem; }
.verdict__number { font-size: clamp(3.4rem, 7vw, 5.4rem); font-weight: 800; line-height: 1; font-variant-numeric: tabular-nums; }
.verdict__class { color: var(--tone); font-weight: 600; font-size: 1.2rem; margin-top: .35rem; }
.verdict p { margin: .6rem 0 0; color: #566079; }

.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 1.2rem; margin: .4rem 0 .6rem; }
.stat { border-left: 3px solid #3447D4; padding-left: .8rem; }
.stat span, .stat small { display: block; color: #566079; font-size: .85rem; }
.stat strong { display: block; font-size: 1.85rem; font-variant-numeric: tabular-nums; }

.note { border-left: 4px solid var(--tone); background: #FFF; padding: .85rem 1.1rem; border-radius: 0 10px 10px 0; margin: .5rem 0 1rem; }
.note strong { display: block; }
.note p { margin: .2rem 0 0; color: #414B66; }

[data-testid="stPlotlyChart"] { background: #FFF; border: 1px solid #DCE0EC; border-radius: 14px; overflow: hidden; }
[data-testid="stExpander"] { background: #FFF; border-radius: 10px; }
[data-testid="stButton"] button, [data-testid="stDownloadButton"] button { min-height: 44px; border-radius: 8px; font-weight: 600; }
@media (max-width: 640px) { .block-container { padding: 3.5rem 1rem 3rem; } }
</style>
        """,
        unsafe_allow_html=True,
    )


def sidebar_brand() -> None:
    st.sidebar.markdown('<div class="brand"><b>StudPerf</b><span>Pass probability, shown step by step</span></div>',
                        unsafe_allow_html=True)


def sidebar_model_card(dataset_name: str, rows: int, accuracy: float) -> None:
    st.sidebar.markdown(
        f'<div class="side-note">{escape(dataset_name)}<br>{rows:,} records<br>'
        f'{accuracy:.1%} held-out accuracy</div>', unsafe_allow_html=True)


def page_header(title: str, description: str) -> None:
    st.markdown(f'<div class="page-head"><h1>{escape(title)}</h1><p>{escape(description)}</p></div>',
                unsafe_allow_html=True)


def section_header(title: str, description: str | None = None) -> None:
    detail = f"<p>{escape(description)}</p>" if description else ""
    st.markdown(f'<div class="section-head"><h2>{escape(title)}</h2>{detail}</div>', unsafe_allow_html=True)


def metric_strip(items: list[tuple[str, str, str]]) -> None:
    cells = "".join(f'<div class="stat"><span>{escape(a)}</span><strong>{escape(b)}</strong>'
                    f'<small>{escape(c)}</small></div>' for a, b, c in items)
    st.markdown(f'<div class="stats">{cells}</div>', unsafe_allow_html=True)


def probability_result(probability: float, threshold: float) -> None:
    passed = probability >= threshold
    st.markdown(
        f'<div class="verdict" style="--tone:{COLORS["pass" if passed else "fail"]}">'
        f'<div>Estimated chance of passing</div><div class="verdict__number">{probability:.1%}</div>'
        f'<div class="verdict__class">{"Likely pass" if passed else "Likely fail"}</div>'
        f'<p>Chance of failing: {1 - probability:.1%}. Threshold: {threshold:.0%}. '
        'This is a model estimate, not a guaranteed result.</p></div>', unsafe_allow_html=True)


def callout(title: str, body: str, tone: str = "accent") -> None:
    st.markdown(f'<div class="note" style="--tone:{COLORS.get(tone, "#A86A00")}"><strong>{escape(title)}</strong>'
                f'<p>{escape(body)}</p></div>', unsafe_allow_html=True)


def style_figure(fig):
    """Apply a consistent Plotly presentation."""
    fig.update_layout(
        template="plotly_white", paper_bgcolor=COLORS["paper"], plot_bgcolor=COLORS["paper"],
        font={"family": "Source Sans 3, sans-serif", "color": COLORS["ink"], "size": 13},
        margin={"l": 20, "r": 20, "t": 40, "b": 20},
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0},
        hoverlabel={"bgcolor": COLORS["ink"], "font_color": "white"})
    fig.update_xaxes(showgrid=False, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor="#E9EBF3", zeroline=False, automargin=True)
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
