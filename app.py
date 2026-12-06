"""Prompt2Insights — Streamlit chat for CSV questions via Gemini."""

from __future__ import annotations

import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analysis import execute_analysis_code, schema_and_sample, summarize_dataframe
from llm import explain_result, generate_analysis_code, repair_analysis_code

APP_NAME = "Prompt2Insights"
TAGLINE = "From prompt to insights in seconds"


def _init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "df" not in st.session_state:
        st.session_state.df = None
    if "file_id" not in st.session_state:
        st.session_state.file_id = None


def _render_result(result) -> None:
    if result is None:
        return
    if isinstance(result, pd.DataFrame):
        st.dataframe(result, use_container_width=True)
    elif isinstance(result, pd.Series):
        st.dataframe(result.to_frame(), use_container_width=True)
    else:
        st.write(result)


def _render_fig(fig) -> None:
    if fig is None:
        return
    if isinstance(fig, go.Figure):
        st.plotly_chart(fig, use_container_width=True)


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

    return {
        "role": "assistant",
        "code": code,
        "result": execution["result"],
        "fig": execution["fig"],
        "error": execution["error"],
        "explanation": explanation,
    }


def main() -> None:
    st.set_page_config(page_title=APP_NAME, page_icon="✨", layout="wide")
    _init_state()

    st.title(APP_NAME)
    st.caption(TAGLINE)

    if not os.environ.get("GEMINI_API_KEY"):
        st.warning(
            "Set the `GEMINI_API_KEY` environment variable before asking questions."
        )

    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded is not None:
        file_id = f"{uploaded.name}:{uploaded.size}"
        if file_id != st.session_state.file_id:
            st.session_state.df = pd.read_csv(uploaded)
            st.session_state.file_id = file_id
            st.session_state.messages = []

    df = st.session_state.df
    if df is None:
        st.info("Upload a CSV to preview the data and start asking questions.")
        return

    summary = summarize_dataframe(df)
    st.subheader("Data preview")
    st.dataframe(df.head(50), use_container_width=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{summary['n_rows']:,}")
    c2.metric("Columns", f"{summary['n_columns']:,}")
    c3.metric("Missing cells", f"{sum(summary['missing'].values()):,}")

    with st.expander("Data summary", expanded=True):
        dtype_df = pd.DataFrame(
            {
                "column": list(summary["dtypes"].keys()),
                "dtype": list(summary["dtypes"].values()),
                "missing": [summary["missing"][col] for col in summary["dtypes"]],
            }
        )
        st.markdown("**Dtypes and missing values**")
        st.dataframe(dtype_df, use_container_width=True, hide_index=True)
        st.markdown("**Basic stats**")
        st.dataframe(summary["stats"], use_container_width=True)

    st.subheader("Ask a question")
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(message["content"])
                continue
            if message.get("error"):
                st.error(f"Could not run the generated analysis.\n\n{message['error']}")
                if message.get("code"):
                    with st.expander("Generated code"):
                        st.code(message["code"], language="python")
                continue
            if message.get("explanation"):
                st.markdown(message["explanation"])
            _render_fig(message.get("fig"))
            _render_result(message.get("result"))
            if message.get("code"):
                with st.expander("Generated code"):
                    st.code(message["code"], language="python")

    question = st.chat_input("Ask about your data…")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing with Gemini…"):
                try:
                    reply = _run_question(question, df)
                except Exception as exc:
                    reply = {
                        "role": "assistant",
                        "code": None,
                        "result": None,
                        "fig": None,
                        "error": str(exc),
                        "explanation": None,
                    }

            if reply["error"]:
                st.error(f"Could not run the generated analysis.\n\n{reply['error']}")
                if reply.get("code"):
                    with st.expander("Generated code"):
                        st.code(reply["code"], language="python")
            else:
                if reply.get("explanation"):
                    st.markdown(reply["explanation"])
                _render_fig(reply.get("fig"))
                _render_result(reply.get("result"))
                if reply.get("code"):
                    with st.expander("Generated code"):
                        st.code(reply["code"], language="python")

        st.session_state.messages.append(reply)


if __name__ == "__main__":
    main()
