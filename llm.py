"""Gemini client: generate analysis code, retry on errors, explain results."""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
from google import genai

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# Keep a process-wide Client. google-genai closes the HTTP session when the
# last reference is dropped (or when used as a context manager), which raises
# "Cannot send a request, as the client has been closed".
_CLIENT: genai.Client | None = None


def _client() -> genai.Client:
    global _CLIENT
    if _CLIENT is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Export it before starting the app."
            )
        _CLIENT = genai.Client(api_key=api_key)
    return _CLIENT


def generate_content(prompt: str) -> str:
    response = _client().models.generate_content(model=MODEL_NAME, contents=prompt)
    return (response.text or "").strip()


def generate_analysis_code(question: str, schema_block: str) -> str:
    prompt = f"""You are a data analyst writing Python for pandas and plotly.

The user question:
{question}

The dataframe is already loaded as `df`. Schema and sample rows:
{schema_block}

Return ONLY Python code. Do not explain. Do not wrap the answer in markdown unless you use a python code fence.

Rules:
- Use only the names `df`, `pd`, `px`, and `go` (pandas, plotly.express, plotly.graph_objects).
- Do not import anything. Do not read files. Do not call the network.
- You MUST assign the main answer to a variable named `result` (a pandas DataFrame, Series, or a scalar).
- Optionally assign a plotly figure to `fig` when a chart helps.
- Prefer grouping, aggregations, filters, and clear column names.
"""
    return generate_content(prompt)


def repair_analysis_code(
    question: str, schema_block: str, previous_code: str, error: str
) -> str:
    prompt = f"""The previous Python analysis code failed. Fix it.

User question:
{question}

Dataframe schema and sample rows:
{schema_block}

Previous code:
{previous_code}

Error:
{error}

Return ONLY corrected Python code that uses `df`, `pd`, `px`, and `go`.
Assign `result` (DataFrame, Series, or scalar). Optionally assign `fig` (plotly figure).
Do not import modules. Do not explain.
"""
    return generate_content(prompt)


def explain_result(question: str, result: Any) -> str:
    preview = _format_result_for_prompt(result)
    prompt = f"""In 2-3 sentences, explain the analysis result for a non-technical reader.

Question: {question}

Result:
{preview}

Be specific about numbers and patterns. Do not write code.
"""
    return generate_content(prompt)


def _format_result_for_prompt(result: Any, max_rows: int = 20) -> str:
    if result is None:
        return "(no result)"
    if isinstance(result, pd.DataFrame):
        return result.head(max_rows).to_string()
    if isinstance(result, pd.Series):
        return result.head(max_rows).to_string()
    return str(result)
