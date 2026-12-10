"""Visual theme: one stylesheet and the hero header.

Both are constant strings. No user, feed or model text is ever interpolated into
them, so rendering them as HTML cannot inject anything.
"""

from __future__ import annotations

import streamlit as st

CSS = """<style>
/* The element that only carries this stylesheet takes no space. */
div[data-testid="stElementContainer"]:has(style) { display: none; }

[data-testid="stMainBlockContainer"] { padding-top: 4.4rem; max-width: 1320px; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #f4f6fb 0%, #eaeffb 100%); border-right: 1px solid #dfe5f3; }

/* Hero header */
.sd-hero { background: linear-gradient(135deg, #0b1f4b 0%, #14398a 55%, #0072b2 100%); border-radius: 18px;
  padding: 26px 32px 24px; box-shadow: 0 8px 22px rgba(11, 31, 75, .16); margin-bottom: 6px; }
.sd-hero .sd-kicker { color: #cfe0ff; font-size: .78rem; font-weight: 700; letter-spacing: .14em; margin: 0 0 6px; }
.sd-hero h1 { color: #ffffff !important; font-size: 2.5rem; line-height: 1.15; padding: 0 !important; margin: 0 0 8px !important; }
.sd-hero p.sd-lead { color: #eef3ff; font-size: 1.08rem; margin: 0 0 16px; max-width: 60rem; }
.sd-hero .sd-pills { display: flex; flex-wrap: wrap; gap: 8px; }
.sd-hero .sd-pills span { background: rgba(255, 255, 255, .14); border: 1px solid rgba(255, 255, 255, .3); color: #ffffff;
  border-radius: 999px; padding: 6px 13px; font-size: .88rem; font-weight: 600; }

/* Tabs as a segmented control */
[data-testid="stTabs"] [role="tablist"] { gap: 6px; background: #eef2fb; padding: 6px; border-radius: 14px;
  border-bottom: none !important; box-shadow: none !important; }
[data-testid="stTab"] { border-radius: 10px; padding: 9px 16px !important; height: auto !important; }
[data-testid="stTab"] p { font-size: 1rem; font-weight: 600; }
[data-testid="stTab"][aria-selected="true"] { background: #ffffff; box-shadow: 0 1px 4px rgba(16, 24, 40, .14); }
[data-testid="stTab"]:focus-visible { outline: 3px solid #0072b2; outline-offset: 2px; }
[data-testid="stTab"] > div[data-rac] { display: none; }

/* Cards, panels and buttons */
[data-testid="stMetricValue"] { font-weight: 700; letter-spacing: -.01em; }
[data-testid="stMetricLabel"] p { font-weight: 600; color: #475069; }
[data-testid="stExpander"] details { border-radius: 12px; }
[data-testid="stAlert"], [data-testid="stAlertContainer"] { border-radius: 12px; }
[data-testid="stForm"] { border-radius: 16px; background: #fbfcff; }
button[data-testid^="stBaseButton"] { border-radius: 10px; font-weight: 600; }
h2, h3 { letter-spacing: -.01em; }
.sd-footer { color: #5b647a; font-size: .85rem; text-align: center; padding: 18px 0 4px; border-top: 1px solid #e4e8f2; margin-top: 18px; }
</style>"""

HERO = """<div class="sd-hero">
<p class="sd-kicker">AI RESEARCH DESK · LIVE NSE DATA · EDUCATION ONLY</p>
<h1>🧭 Signal Desk</h1>
<p class="sd-lead">An AI research desk that is <b>right</b>, <b>sourced</b> and <b>hard to fool</b>, built for first-time Indian investors.</p>
<div class="sd-pills">
<span>📎 Every claim cites its source</span>
<span>🎯 Every forecast is a testable probability</span>
<span>🛡️ Rumours, hype and hidden instructions are kept out</span>
</div>
</div>"""

FOOTER = '<div class="sd-footer">Signal Desk · built for promptwaves by jsmyn.labs · paper trades only, not investment advice</div>'


def inject_css() -> None:
    """Add the app's stylesheet to the page."""
    st.markdown(CSS, unsafe_allow_html=True)


def render_hero() -> None:
    """Title block at the top of the page."""
    st.markdown(HERO, unsafe_allow_html=True)


def render_footer() -> None:
    """One quiet line at the bottom of the page."""
    st.markdown(FOOTER, unsafe_allow_html=True)
