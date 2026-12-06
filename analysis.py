"""Data summary and restricted execution of Gemini-generated analysis code."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

SAFE_BUILTINS = {
    "True": True,
    "False": False,
    "None": None,
    "abs": abs,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "print": print,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "type": type,
    "zip": zip,
}


def summarize_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Return row/column counts, dtypes, missing values, and basic stats."""
    missing = df.isna().sum()
    return {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "columns": list(df.columns.astype(str)),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing": {col: int(count) for col, count in missing.items()},
        "stats": df.describe(include="all").transpose(),
    }


def schema_and_sample(df: pd.DataFrame, n: int = 5) -> str:
    """Column schema plus the first n rows, for the Gemini prompt."""
    dtypes = "\n".join(f"- {col}: {dtype}" for col, dtype in df.dtypes.items())
    sample = df.head(n).to_csv(index=False)
    return (
        f"Number of rows: {len(df)}\n"
        f"Number of columns: {df.shape[1]}\n"
        f"Column schema:\n{dtypes}\n\n"
        f"First {min(n, len(df))} sample rows (CSV):\n{sample}"
    )


def extract_python_code(text: str) -> str:
    """Pull Python out of markdown fences if Gemini wraps the reply."""
    if not text:
        return ""
    fenced = re.search(r"```(?:python)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()
    return text.strip()


def execute_analysis_code(code: str, df: pd.DataFrame) -> dict[str, Any]:
    """Run generated code in a namespace limited to df, pd, px, and go.

    Returns keys: result, fig, error.
    """
    namespace: dict[str, Any] = {
        "__builtins__": SAFE_BUILTINS,
        "df": df.copy(),
        "pd": pd,
        "px": px,
        "go": go,
    }
    try:
        exec(extract_python_code(code), namespace, namespace)
    except Exception as exc:
        return {"result": None, "fig": None, "error": f"{type(exc).__name__}: {exc}"}

    return {
        "result": namespace.get("result"),
        "fig": namespace.get("fig"),
        "error": None,
    }
