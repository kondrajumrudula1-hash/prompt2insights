"""Prompt2Insights — colorful Streamlit chat for CSV questions via Gemini."""

from __future__ import annotations

import html
import os
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analysis import execute_analysis_code, schema_and_sample, summarize_dataframe
from llm import explain_result, generate_analysis_code, repair_analysis_code

APP_NAME = "Prompt2Insights"
TAGLINE = "From prompt to insights in seconds"

PINK, ORANGE, BLUE = "#F46FB5", "#FF9A3C", "#4DA3FF"
GREEN, PURPLE, CYAN = "#34D399", "#A78BFA", "#22D3EE"
COLORWAY = [PINK, BLUE, ORANGE, GREEN, PURPLE, "#F87171", CYAN]
STARTER_ICONS = ["🏆", "📊", "📈", "🔗"]

# Charts the generated code makes with px use the app colors by default.
px.defaults.color_discrete_sequence = COLORWAY
px.defaults.template = "plotly_dark"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@500;600;700;800&display=swap');
:root { --pink:#F46FB5; --orange:#FF9A3C; --blue:#4DA3FF; --green:#34D399;
        --purple:#A78BFA; --line:rgba(255,255,255,.10); }

.stApp {
  background:
    radial-gradient(900px 500px at 8% -5%, rgba(244,111,181,.20), transparent 60%),
    radial-gradient(800px 500px at 100% 0%, rgba(77,163,255,.16), transparent 55%),
    radial-gradient(700px 500px at 60% 110%, rgba(255,154,60,.10), transparent 60%),
    #0B0C10;
}
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.stAppDeployButton { display: none; }
.block-container { padding-top: 2rem; max-width: 1250px; }

section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #17111F 0%, #0F1117 100%);
  border-right: 1px solid var(--line);
}

/* ---------- hero ---------- */
.hero {
  padding: 1.5rem 1.8rem; border-radius: 22px; margin-bottom: 1.2rem;
  border: 1.5px solid transparent;
  background:
    linear-gradient(#12141B, #12141B) padding-box,
    linear-gradient(120deg, var(--pink), var(--orange), var(--blue), var(--pink)) border-box;
  background-size: 100% 100%, 300% 300%;
  animation: flow 9s linear infinite;
}
@keyframes flow { 0% { background-position: 0 0, 0% 50%; } 100% { background-position: 0 0, 300% 50%; } }
.hero-title { font-family: 'Poppins', 'Segoe UI', sans-serif; font-size: 2.7rem; font-weight: 800; line-height: 1.2; margin: 0; }
.hero-title .grad {
  background: linear-gradient(90deg, #F46FB5, #FF9A3C, #4DA3FF);
  -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent; color: transparent;
}
.hero-tag { color: #AEB4C2; font-size: 1.1rem; margin: .25rem 0 .9rem; }
.chip { display: inline-block; padding: .28rem .8rem; border-radius: 999px; font-size: .82rem;
        font-weight: 600; margin: 0 .4rem .3rem 0; border: 1px solid var(--line); background: rgba(255,255,255,.05); }
.chip.pink   { color: #FFB3D9; border-color: rgba(244,111,181,.55); }
.chip.orange { color: #FFD0A1; border-color: rgba(255,154,60,.55); }
.chip.blue   { color: #B5D9FF; border-color: rgba(77,163,255,.55); }
.chip.green  { color: #A7F3D0; border-color: rgba(52,211,153,.55); }

/* ---------- KPI cards ---------- */
.kpi { display: flex; align-items: center; gap: .9rem; padding: 1rem 1.1rem; border-radius: 18px;
       border: 1.5px solid transparent;
       background: linear-gradient(#14161D, #14161D) padding-box,
                   linear-gradient(135deg, var(--c1), var(--c2)) border-box; }
.kpi-ico { width: 50px; height: 50px; border-radius: 15px; display: flex; align-items: center;
           justify-content: center; font-size: 1.5rem; flex-shrink: 0;
           background: linear-gradient(135deg, var(--c1), var(--c2)); box-shadow: 0 8px 20px -8px var(--c1); }
.kpi-val { font-family: 'Poppins', 'Segoe UI', sans-serif; font-size: 1.7rem; font-weight: 700; line-height: 1.1; }
.kpi-lab { color: #9AA1B0; font-size: .85rem; }

/* ---------- section headers ---------- */
.sec { display: flex; align-items: center; gap: .65rem; margin: 1.5rem 0 .7rem; }
.sec-ico { width: 38px; height: 38px; border-radius: 12px; display: flex; align-items: center;
           justify-content: center; font-size: 1.15rem;
           background: linear-gradient(135deg, var(--c1), var(--c2)); }
.sec-title { font-family: 'Poppins', 'Segoe UI', sans-serif; font-size: 1.3rem; font-weight: 700; }

/* ---------- welcome steps ---------- */
.step { padding: 1.4rem; border-radius: 20px; border: 1px solid var(--line); height: 100%;
        background: linear-gradient(160deg, rgba(255,255,255,.06), rgba(255,255,255,.01)); }
.step-ico { width: 56px; height: 56px; border-radius: 17px; display: flex; align-items: center;
            justify-content: center; font-size: 1.8rem; margin-bottom: .8rem;
            background: linear-gradient(135deg, var(--c1), var(--c2)); box-shadow: 0 10px 24px -10px var(--c1); }
.step h4 { font-family: 'Poppins', 'Segoe UI', sans-serif; margin: 0 0 .3rem; font-size: 1.15rem; }
.step p { margin: 0; color: #9AA1B0; }

/* ---------- insight box ---------- */
.insight { margin: .1rem 0 .9rem; padding: .9rem 1.1rem; border-radius: 14px; line-height: 1.55;
           background: linear-gradient(90deg, rgba(244,111,181,.16), rgba(255,154,60,.05));
           border-left: 4px solid var(--pink); }
.insight .lab { display: block; font-size: .72rem; font-weight: 800; letter-spacing: .12em;
                color: #FFB3D9; margin-bottom: .25rem; }

/* ---------- sidebar ---------- */
.brand { display: flex; align-items: center; gap: .8rem; margin-bottom: .8rem; }
.brand-logo { width: 46px; height: 46px; border-radius: 14px; display: flex; align-items: center;
              justify-content: center; font-size: 1.5rem;
              background: linear-gradient(135deg, var(--pink), var(--orange)); box-shadow: 0 10px 24px -10px var(--pink); }
.brand-name { font-family: 'Poppins', 'Segoe UI', sans-serif; font-weight: 700; font-size: 1.15rem; line-height: 1.1; }
.brand-tag { color: #9AA1B0; font-size: .75rem; }
.pill { display: inline-block; padding: .25rem .7rem; border-radius: 999px; font-size: .78rem; font-weight: 600; margin-bottom: .6rem; }
.pill.ok   { background: rgba(52,211,153,.14); color: #6EE7B7; border: 1px solid rgba(52,211,153,.4); }
.pill.warn { background: rgba(251,191,36,.12); color: #FCD34D; border: 1px solid rgba(251,191,36,.4); }
.side-label { font-size: .72rem; font-weight: 800; letter-spacing: .12em; color: #8B92A3; margin: 1rem 0 .4rem; }
.dscard { padding: .8rem 1rem; border-radius: 14px; margin: .6rem 0; border: 1px solid rgba(77,163,255,.4);
          background: rgba(77,163,255,.08); font-size: .9rem; word-break: break-all; }
.side-foot { color: #6B7280; font-size: .75rem; margin-top: 1.5rem; text-align: center; }

/* ---------- widgets ---------- */
div.stButton > button, div.stDownloadButton > button {
  border-radius: 14px; border: 1px solid var(--line); background: rgba(255,255,255,.04);
  color: #E8EAF0; padding: .6rem .9rem; transition: all .2s ease; text-align: left; height: auto; min-height: 3rem; }
div.stButton > button p, div.stDownloadButton > button p { white-space: normal; overflow: visible; text-overflow: clip; }
div.stButton > button:hover, div.stDownloadButton > button:hover {
  border-color: var(--pink); transform: translateY(-2px); box-shadow: 0 10px 24px -12px var(--pink); color: #fff; }
button[kind="primary"], button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(90deg, var(--pink), var(--orange)) !important; border: none !important;
  color: #1A1020 !important; font-weight: 700 !important; text-align: center !important; }
div[data-testid="stChatMessage"] { background: rgba(255,255,255,.03); border: 1px solid var(--line);
  border-radius: 18px; padding: 1rem 1.1rem; margin-bottom: .8rem; }
div[data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 14px; background: rgba(255,255,255,.02); }
.stTabs [data-baseweb="tab-list"] { gap: .4rem; border-bottom: none; }
.stTabs [data-baseweb="tab"] { border-radius: 12px; padding: .45rem 1.1rem; background: rgba(255,255,255,.04); }
.stTabs [aria-selected="true"] { background: linear-gradient(90deg, rgba(244,111,181,.38), rgba(255,154,60,.26)); }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
div[data-testid="stFileUploader"] section { border-radius: 14px; border: 1.5px dashed rgba(244,111,181,.55); background: rgba(244,111,181,.05); }
div[data-testid="stAlert"] { border-radius: 14px; }
</style>
"""


# ------------------------------------------------------------------ state ----
def _init_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("df", None)
    st.session_state.setdefault("file_id", None)
    st.session_state.setdefault("file_name", None)
    st.session_state.setdefault("last_upload_id", None)
    st.session_state.setdefault("pending_question", None)


def _demo_df() -> pd.DataFrame:
    """Small synthetic sales dataset so the app can be shown without a CSV."""
    rng = np.random.default_rng(7)
    n = 400
    cats = {"Electronics": (800, 25000), "Home Appliances": (1500, 18000),
            "Clothing": (300, 3000), "Groceries": (50, 400), "Stationery": (20, 300)}
    category = rng.choice(list(cats), n)
    price = np.array([rng.integers(*cats[c]) for c in category])
    qty = rng.integers(1, 6, n)
    dates = pd.to_datetime("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "city": rng.choice(["Nellore", "Tirupati", "Guntur", "Vijayawada", "Visakhapatnam", "Anantapur"], n),
        "category": category, "unit_price": price, "quantity": qty, "total_sales": price * qty,
        "payment_method": rng.choice(["UPI", "Card", "Cash"], n),
        "customer_rating": rng.uniform(3, 5, n).round(1),
    })
    return df.sort_values("date").reset_index(drop=True)


def _load_demo() -> None:
    st.session_state.df = _demo_df()
    st.session_state.file_id = "demo"
    st.session_state.file_name = "demo_sales.csv (synthetic)"
    st.session_state.messages = []


# ---------------------------------------------------------- html helpers ----
def _kpi(icon: str, value: str, label: str, c1: str, c2: str) -> str:
    return (f'<div class="kpi" style="--c1:{c1};--c2:{c2}"><div class="kpi-ico">{icon}</div>'
            f'<div><div class="kpi-val">{value}</div><div class="kpi-lab">{label}</div></div></div>')


def _section(icon: str, title: str, c1: str, c2: str) -> None:
    st.markdown(
        f'<div class="sec" style="--c1:{c1};--c2:{c2}"><div class="sec-ico">{icon}</div>'
        f'<div class="sec-title">{title}</div></div>', unsafe_allow_html=True)


def _insight_html(text: str) -> str:
    safe = html.escape(text).replace("\n", "<br>")
    safe = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", safe)
    return f'<div class="insight"><span class="lab">💡 INSIGHT</span>{safe}</div>'


def _hero() -> None:
    st.markdown(
        f'<div class="hero"><div class="hero-title">📊 <span class="grad">{APP_NAME}</span></div>'
        f'<div class="hero-tag">{TAGLINE}</div>'
        '<span class="chip pink">⚡ Powered by Gemini</span>'
        '<span class="chip blue">💬 Plain-English questions</span>'
        '<span class="chip orange">📈 Instant charts</span>'
        '<span class="chip green">🔒 Restricted code execution</span></div>',
        unsafe_allow_html=True)


# --------------------------------------------------------- friendly errors ----
def _friendly_error(raw: str) -> str:
    low = raw.lower()
    if "gemini_api_key" in low:
        return "The Gemini API key is not set. Set GEMINI_API_KEY in the terminal and restart the app."
    if "api key not valid" in low or "api_key_invalid" in low or "permission_denied" in low:
        return "Gemini rejected the API key. Check that it was copied correctly and is still active."
    if "429" in raw or "resource_exhausted" in low or "quota" in low:
        return "The Gemini free quota is used up for now. Wait a minute and try again."
    if "404" in raw or "not_found" in low:
        return "The Gemini model is not available. Set GEMINI_MODEL to a model that is currently offered."
    if "client has been closed" in low:
        return "The Gemini connection was closed. Restart the app and try again."
    if "503" in raw or "unavailable" in low or "overloaded" in low:
        return "Gemini is busy right now. Please try again in a few seconds."
    return "I couldn't answer that one. Try rephrasing the question or mention the column names."


# -------------------------------------------------------------- rendering ----
def _style_fig(fig: go.Figure) -> go.Figure:
    try:
        fig.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            colorway=COLORWAY, font=dict(family="Segoe UI, sans-serif", color="#E5E7EB"),
            margin=dict(l=20, r=20, t=60, b=20), title_font=dict(size=18))
        fig.update_xaxes(gridcolor="rgba(255,255,255,0.08)")
        fig.update_yaxes(gridcolor="rgba(255,255,255,0.08)")
    except Exception:
        pass
    return fig


def _render_result(result, key: str) -> None:
    if result is None:
        return
    if isinstance(result, pd.Series):
        result = result.to_frame()
    if isinstance(result, pd.DataFrame):
        st.dataframe(result, use_container_width=True)
        st.download_button("⬇️  Download result (CSV)", result.to_csv().encode("utf-8"),
                           file_name="result.csv", mime="text/csv", key=f"dl_{key}")
    else:
        st.write(result)


def _render_assistant(message: dict, key: str) -> None:
    if message.get("error"):
        st.error("😕 " + _friendly_error(message["error"]))
        with st.expander("🛠️ Technical details"):
            st.code(message["error"])
    else:
        if message.get("explanation"):
            st.markdown(_insight_html(message["explanation"]), unsafe_allow_html=True)
        fig = message.get("fig")
        if isinstance(fig, go.Figure):
            st.plotly_chart(_style_fig(fig), use_container_width=True, key=f"fig_{key}")
        _render_result(message.get("result"), key)
    if message.get("code"):
        with st.expander("🧾 Generated code"):
            st.code(message["code"], language="python")


# --------------------------------------------------------------- analysis ----
def _run_question(question: str, df: pd.DataFrame) -> dict:
    schema_block = schema_and_sample(df)
    code = generate_analysis_code(question, schema_block)
    execution = execute_analysis_code(code, df)

    if execution["error"]:
        code = repair_analysis_code(question, schema_block, code, execution["error"])
        execution = execute_analysis_code(code, df)

    explanation = None
    if execution["error"] is None:
        try:
            explanation = explain_result(question, execution["result"])
        except Exception as exc:
            explanation = f"Could not generate an explanation: {exc}"

    return {"role": "assistant", "code": code, "result": execution["result"],
            "fig": execution["fig"], "error": execution["error"], "explanation": explanation}


# --------------------------------------------------------- starter questions ----
def _is_date_col(name: str) -> bool:
    return any(k in name.lower() for k in ("date", "time", "day"))


def _starter_questions(df: pd.DataFrame) -> list[str]:
    num_all = df.select_dtypes("number").columns
    num = [c for c in num_all if not (len(df) > 20 and df[c].nunique() == len(df))]
    cat = [c for c in df.columns if c not in num_all and not _is_date_col(str(c)) and 2 <= df[c].nunique() <= 30]
    date = [c for c in df.columns if _is_date_col(str(c))]
    if not num:
        return ["Show the top 5 rows", "How many rows and columns are there?"]

    measure = num[0]
    for key in ("total", "sales", "revenue", "amount", "price", "score", "marks"):
        hit = [c for c in num if key in c.lower()]
        if hit:
            measure = hit[0]
            break
    total = measure if "total" in measure.lower() else f"total {measure}"

    qs = [f"Show the top 5 rows by {measure}"]
    if cat:
        qs.append(f"Which {cat[0]} has the highest {total}? Show a bar chart.")
    if date:
        qs.append(f"Show monthly {total} as a line chart.")
    elif len(cat) > 1:
        qs.append(f"What share of {total} does each {cat[1]} have? Show a pie chart.")
    other = [c for c in num if c != measure and df[c].nunique() > 10]
    if other:
        qs.append(f"Is there a relationship between {other[0]} and {measure}? Show a scatter plot.")
    else:
        qs.append(f"Show the distribution of {measure} as a histogram.")
    return qs[:4]


# --------------------------------------------------------------- sections ----
def _sidebar() -> None:
    with st.sidebar:
        st.markdown(
            f'<div class="brand"><div class="brand-logo">📊</div><div><div class="brand-name">{APP_NAME}</div>'
            f'<div class="brand-tag">{TAGLINE}</div></div></div>', unsafe_allow_html=True)
        if os.environ.get("GEMINI_API_KEY"):
            st.markdown('<span class="pill ok">● Gemini connected</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="pill warn">● Gemini key not set</span>', unsafe_allow_html=True)
            st.caption("Set `GEMINI_API_KEY` in the terminal, then restart the app.")

        st.markdown('<div class="side-label">📁 YOUR DATA</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader("Upload a CSV file", type=["csv"], label_visibility="collapsed")
        if uploaded is not None:
            upload_id = f"{uploaded.name}:{uploaded.size}"
            if upload_id != st.session_state.last_upload_id:
                st.session_state.df = pd.read_csv(uploaded)
                st.session_state.file_id = upload_id
                st.session_state.file_name = uploaded.name
                st.session_state.last_upload_id = upload_id
                st.session_state.messages = []

        if st.button("✨  Try demo data", type="primary", use_container_width=True, key="side_demo"):
            _load_demo()
            st.rerun()

        df = st.session_state.df
        if df is not None:
            st.markdown(
                f'<div class="dscard">📄 <b>{html.escape(str(st.session_state.file_name))}</b><br>'
                f'{len(df):,} rows · {df.shape[1]} columns</div>', unsafe_allow_html=True)
            if st.button("🗑️  Clear chat", use_container_width=True, key="side_clear"):
                st.session_state.messages = []
                st.rerun()

        st.markdown('<div class="side-foot">Built for PromptWars × Narayana 2026</div>', unsafe_allow_html=True)


def _welcome() -> None:
    _section("🧭", "How it works", PINK, ORANGE)
    steps = [("📤", "1 · Upload", "Drop any CSV in the sidebar and get an instant overview.", PINK, ORANGE),
             ("💬", "2 · Ask", "Type your question in plain English. No code, no formulas.", BLUE, PURPLE),
             ("📈", "3 · Understand", "Get a chart, a table and a short explanation.", GREEN, CYAN)]
    for col, (icon, title, body, c1, c2) in zip(st.columns(3), steps):
        col.markdown(
            f'<div class="step" style="--c1:{c1};--c2:{c2}"><div class="step-ico">{icon}</div>'
            f'<h4>{title}</h4><p>{body}</p></div>', unsafe_allow_html=True)
    st.write("")
    left, _ = st.columns([1, 2])
    if left.button("✨  Try it with demo data", type="primary", use_container_width=True, key="main_demo"):
        _load_demo()
        st.rerun()
    st.caption("👈 Or upload your own CSV from the sidebar.")


def _overview(df: pd.DataFrame) -> None:
    summary = summarize_dataframe(df)
    n_numeric = len(df.select_dtypes("number").columns)
    kpis = [("🧮", f"{summary['n_rows']:,}", "Rows", PINK, ORANGE),
            ("🧱", f"{summary['n_columns']:,}", "Columns", BLUE, PURPLE),
            ("🔢", f"{n_numeric:,}", "Numeric columns", GREEN, CYAN),
            ("🕳️", f"{sum(summary['missing'].values()):,}", "Missing cells", ORANGE, "#F87171")]
    for col, args in zip(st.columns(4), kpis):
        col.markdown(_kpi(*args), unsafe_allow_html=True)

    _section("🗂️", "Explore your data", BLUE, PURPLE)
    tab_preview, tab_summary = st.tabs(["📄  Preview", "📈  Summary"])
    with tab_preview:
        st.dataframe(df.head(50), use_container_width=True)
    with tab_summary:
        dtype_df = pd.DataFrame({
            "column": list(summary["dtypes"].keys()),
            "dtype": list(summary["dtypes"].values()),
            "missing": [summary["missing"][c] for c in summary["dtypes"]]})
        st.markdown("**Dtypes and missing values**")
        st.dataframe(dtype_df, use_container_width=True, hide_index=True)
        st.markdown("**Basic stats**")
        st.dataframe(summary["stats"], use_container_width=True)


def _starters(df: pd.DataFrame) -> None:
    _section("💡", "Try asking", ORANGE, PINK)
    qs = _starter_questions(df)
    for row in range(0, len(qs), 2):
        for col, (i, q) in zip(st.columns(2), enumerate(qs[row:row + 2], start=row)):
            if col.button(f"{STARTER_ICONS[i % 4]}  {q}", key=f"starter_{i}", use_container_width=True):
                st.session_state.pending_question = q
                st.rerun()


# ------------------------------------------------------------------- main ----
def main() -> None:
    st.set_page_config(page_title=f"{APP_NAME} – {TAGLINE}", page_icon="📊", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    _init_state()
    _sidebar()
    _hero()

    df = st.session_state.df
    if df is None:
        _welcome()
        return

    _overview(df)
    _starters(df)

    _section("🗨️", "Ask your data", PINK, PURPLE)
    for i, message in enumerate(st.session_state.messages):
        avatar = "🙋" if message["role"] == "user" else "✨"
        with st.chat_message(message["role"], avatar=avatar):
            if message["role"] == "user":
                st.markdown(message["content"])
            else:
                _render_assistant(message, str(i))

    typed = st.chat_input("Ask about your data… e.g. Which city has the highest sales?")
    pending = st.session_state.pop("pending_question", None)
    question = typed or pending
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user", avatar="🙋"):
            st.markdown(question)

        with st.chat_message("assistant", avatar="✨"):
            with st.spinner("✨ Gemini is analysing your data…"):
                try:
                    reply = _run_question(question, df)
                except Exception as exc:
                    reply = {"role": "assistant", "code": None, "result": None, "fig": None,
                             "error": str(exc), "explanation": None}
            _render_assistant(reply, str(len(st.session_state.messages)))

        st.session_state.messages.append(reply)


if __name__ == "__main__":
    main()