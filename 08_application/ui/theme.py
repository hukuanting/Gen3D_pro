"""Visual system for the exhibition UI."""

from __future__ import annotations

import html

import streamlit as st


def inject_theme() -> None:
    st.markdown(
        """
        <style>
        :root {
            --ink: #173042;
            --muted: #627581;
            --navy: #123b5d;
            --teal: #1f7a72;
            --line: #dfe8e6;
            --paper: #ffffff;
            --canvas: #f5f8f7;
            --amber: #c78328;
        }
        .stApp { background: linear-gradient(180deg, #f8faf9 0%, #f3f7f6 100%); }
        [data-testid="stHeader"] { background: rgba(248,250,249,.82); backdrop-filter: blur(14px); }
        [data-testid="stToolbar"] { right: 1rem; }
        .block-container { max-width: 1480px; padding-top: 1.35rem; padding-bottom: 4rem; }
        h1, h2, h3 { color: var(--ink); letter-spacing: -.025em; }
        h1 { font-size: clamp(2rem, 3vw, 3rem) !important; font-weight: 720 !important; }
        h2 { font-size: 1.45rem !important; margin-top: .3rem !important; }
        h3 { font-size: 1.05rem !important; letter-spacing: -.01em; }
        p, label, [data-testid="stCaptionContainer"] { color: var(--muted); }
        [data-testid="stVerticalBlockBorderWrapper"] { border-color: var(--line) !important; border-radius: 16px !important; background: rgba(255,255,255,.88); box-shadow: 0 8px 30px rgba(26,54,68,.045); }
        [data-testid="stFileUploaderDropzone"] { background: #f7faf9; border: 1px dashed #a9c3bd; border-radius: 13px; }
        [data-baseweb="tab-list"] { gap: .25rem; background: #edf3f1; border: 1px solid var(--line); border-radius: 13px; padding: .28rem; }
        [data-baseweb="tab"] { height: 2.65rem; border-radius: 10px; padding: 0 1.3rem; color: #526872; font-weight: 650; }
        [aria-selected="true"][data-baseweb="tab"] { background: white; color: var(--navy); box-shadow: 0 2px 10px rgba(35,66,79,.08); }
        [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none; }
        .stButton > button, .stDownloadButton > button { border-radius: 10px; font-weight: 680; min-height: 2.6rem; border-color: #cbdad6; }
        .stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] { background: var(--navy); border-color: var(--navy); }
        .stButton > button[kind="primary"]:hover { background: #0d304d; border-color: #0d304d; }
        [data-testid="stMetric"] { background: #f8faf9; border: 1px solid var(--line); padding: .85rem 1rem; border-radius: 13px; }
        [data-testid="stMetricValue"] { color: var(--ink); font-size: 1.45rem; font-weight: 720; }
        [data-testid="stMetricLabel"] { color: #6a7d86; }
        [data-testid="stAlert"] { border-radius: 12px; }
        hr { border-color: var(--line) !important; }
        code { color: #24495d !important; background: #edf4f2 !important; }
        .apt-hero { position: relative; overflow: hidden; border: 1px solid var(--line); border-radius: 18px; padding: 1rem 1.35rem; background: linear-gradient(118deg, #ffffff 0%, #edf6f3 70%, #e7f0f4 100%); margin-bottom: .8rem; }
        .apt-hero:after { content: ""; position: absolute; width: 280px; height: 280px; right: -90px; top: -145px; border-radius: 50%; border: 44px solid rgba(31,122,114,.08); }
        .apt-eyebrow { color: var(--teal); font-size: .72rem; font-weight: 780; letter-spacing: .14em; text-transform: uppercase; margin-bottom: .4rem; }
        .apt-title { color: var(--ink); font-size: clamp(1.65rem, 2.5vw, 2.5rem); font-weight: 760; letter-spacing: -.035em; line-height: 1.12; }
        .section-kicker { color: var(--teal); font-size: .7rem; font-weight: 760; letter-spacing: .12em; text-transform: uppercase; margin-bottom: .2rem; }
        .section-title { color: var(--ink); font-size: 1.48rem; font-weight: 730; letter-spacing: -.025em; line-height: 1.25; }
        .step-row { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: .5rem; margin: .85rem 0 1.25rem; }
        .step-card { border: 1px solid var(--line); background: rgba(255,255,255,.74); border-radius: 12px; padding: .75rem .8rem; }
        .step-card.active { border-color: #7caaa2; background: #eef7f4; box-shadow: inset 0 0 0 1px rgba(31,122,114,.12); }
        .step-card.done { border-color: #bed6d0; }
        .step-num { color: #7b8d94; font-size: .67rem; font-weight: 760; letter-spacing: .08em; }
        .step-card.active .step-num { color: var(--teal); }
        .step-label { color: var(--ink); font-size: .86rem; font-weight: 680; margin-top: .2rem; }
        .mini-card { border: 1px solid var(--line); border-radius: 12px; background: #f8faf9; padding: .7rem .8rem; min-height: 70px; }
        .mini-label { color: #70828a; font-size: .69rem; font-weight: 660; }
        .mini-value { color: var(--ink); font-size: 1rem; font-weight: 730; margin-top: .18rem; overflow-wrap: anywhere; }
        .viewer-note { display: flex; justify-content: space-between; color: #74868e; font-size: .72rem; margin-top: -.45rem; }
        @media (max-width: 900px) { .step-row { grid-template-columns: repeat(2, 1fr); } .block-container { padding-left: 1rem; padding-right: 1rem; } }
        </style>
        """,
        unsafe_allow_html=True,
    )


def hero() -> None:
    st.markdown(
        """
        <div class="apt-hero">
          <div class="apt-eyebrow">Structure-guided aptamer discovery</div>
          <div class="apt-title">AptaGen-3D <span style="color:#1f7a72">智慧適體設計平台</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_heading(kicker: str, title: str) -> None:
    st.markdown(
        f"""
        <div class="section-kicker">{html.escape(kicker)}</div>
        <div class="section-title">{html.escape(title)}</div>
        """,
        unsafe_allow_html=True,
    )


def mini_card(label: str, value: str) -> None:
    st.markdown(
        f'<div class="mini-card"><div class="mini-label">{html.escape(label)}</div>'
        f'<div class="mini-value">{html.escape(value)}</div></div>',
        unsafe_allow_html=True,
    )
