"""Credit Risk Dashboard: browse the project's notebooks and results.

Run from the repository root:
    streamlit run dashboard/app.py
"""
import base64
import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
OUT = ROOT / "outputs"

st.set_page_config(page_title="Credit Risk Dashboard", page_icon="📊", layout="wide")


# ---------- notebook rendering ----------

def joined(value):
    return "".join(value) if isinstance(value, list) else (value or "")


def render_output(output):
    kind = output.get("output_type")
    if kind == "stream":
        text = joined(output.get("text"))
        if output.get("name") == "stderr":
            if text.strip():
                st.caption(text[-1500:])
        else:
            st.code(text, language=None)
        return
    if kind == "error":
        st.error(f"{output.get('ename')}: {output.get('evalue')}")
        return
    data = output.get("data", {})
    if "image/png" in data:
        st.image(base64.b64decode(joined(data["image/png"])))
    elif "text/html" in data and "<table" in joined(data["text/html"]) and "<script" not in joined(data["text/html"]):
        st.markdown(joined(data["text/html"]), unsafe_allow_html=True)
    elif "text/markdown" in data:
        st.markdown(joined(data["text/markdown"]))
    elif "text/plain" in data:
        st.code(joined(data["text/plain"]), language=None)


def render_notebook(notebook, show_code):
    cells = notebook.get("cells", [])
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    if code_cells and not any(c.get("outputs") for c in code_cells):
        st.warning("This notebook has no saved outputs. Run it in Jupyter (Run All, then save) and reload it here.")
    for cell in cells:
        source = joined(cell.get("source"))
        if cell.get("cell_type") == "markdown":
            st.markdown(source)
        elif cell.get("cell_type") == "code":
            if show_code and source.strip():
                with st.expander("Code", expanded=False):
                    st.code(source, language="python")
            for output in cell.get("outputs", []):
                render_output(output)


def sections(notebook):
    """Markdown headings, used for the table of contents."""
    heads = []
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") == "markdown":
            for line in joined(cell.get("source")).splitlines():
                if line.startswith("#"):
                    heads.append(line)
    return heads


# ---------- sidebar: choose a notebook ----------

st.sidebar.title("📊 Credit Risk Dashboard")
st.sidebar.caption("Home Credit Default Risk · Bisma Nawaz & Aima Rashid")

source = st.sidebar.radio("Notebook source", ["Project notebooks", "Upload a notebook"])
notebook, notebook_name = None, None
if source == "Project notebooks":
    files = sorted(NOTEBOOKS.glob("[0-9]*.ipynb"))
    if files:
        choice = st.sidebar.selectbox("Notebook", files, format_func=lambda p: p.stem.replace("_", " "))
        notebook, notebook_name = json.loads(choice.read_text(encoding="utf-8")), choice.name
    else:
        st.sidebar.info("No notebooks found in notebooks/.")
else:
    uploaded = st.sidebar.file_uploader("Upload an executed .ipynb", type="ipynb")
    if uploaded is not None:
        try:
            notebook, notebook_name = json.loads(uploaded.getvalue().decode("utf-8")), uploaded.name
        except (UnicodeDecodeError, json.JSONDecodeError):
            st.sidebar.error("That file is not a valid notebook.")
show_code = st.sidebar.toggle("Show code cells", value=False)

if notebook is not None:
    with st.sidebar.expander("Sections", expanded=True):
        for head in sections(notebook):
            level = len(head) - len(head.lstrip("#"))
            st.markdown(("&nbsp;" * 4 * (level - 1)) + head.lstrip("# "), unsafe_allow_html=True)


# ---------- main area ----------

overview, notebook_tab, predictions_tab = st.tabs(["Overview", "Notebook", "Predictions"])

with overview:
    st.title("Credit Default Risk Prediction")
    metrics_file, board_file = OUT / "metrics.json", OUT / "leaderboard.csv"
    if metrics_file.is_file() and board_file.is_file():
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        board = pd.read_csv(board_file)
        winner = metrics["selected_model"]
        test = metrics["models"][winner]["test"]
        a, b, c, d = st.columns(4)
        a.metric("Selected model", winner)
        b.metric("Holdout ROC-AUC", f"{test['roc_auc']:.4f}")
        c.metric("Tuned F1 (class 1)", f"{test['tuned']['f1']:.4f}")
        d.metric("Training default rate", f"{metrics['eda']['default_rate']:.2%}")

        st.subheader("Model leaderboard")
        view = board[["model", "configuration", "cv_roc_auc", "cv_std", "test_roc_auc", "default_f1",
                      "tuned_threshold", "tuned_precision", "tuned_recall", "tuned_f1", "log_loss", "brier"]]
        st.dataframe(view.round(4), hide_index=True, width="stretch")
        st.bar_chart(board.set_index("model")[["cv_roc_auc", "test_roc_auc"]], horizontal=True)

        st.subheader("Key figures")
        figures = OUT / "figures"
        left, right = st.columns(2)
        for i, name in enumerate(["target.png", "roc.png", "default_rates.png", "precision_recall.png",
                                  "correlations.png", "importance.png"]):
            if (figures / name).is_file():
                (left if i % 2 == 0 else right).image(str(figures / name), caption=name.removesuffix(".png").replace("_", " "))
    else:
        st.info("No results yet. Run the notebooks in notebooks/ (01 to 05) to create outputs/metrics.json and leaderboard.csv.")

with notebook_tab:
    if notebook is None:
        st.info("Pick a project notebook or upload one in the sidebar.")
    else:
        st.caption(f"Showing **{notebook_name}**")
        render_notebook(notebook, show_code)

with predictions_tab:
    file = OUT / "predictions.csv"
    if file.is_file():
        predictions = pd.read_csv(file)
        st.subheader("Default probability for unlabeled applications")
        threshold = None
        if (OUT / "metrics.json").is_file():
            m = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
            threshold = m["models"][m["selected_model"]]["validation_threshold"]
        cut = st.slider("Flag applicants above probability", 0.0, 1.0, float(round(threshold or 0.5, 3)), 0.005)
        flagged = predictions["TARGET"].ge(cut)
        a, b = st.columns(2)
        a.metric("Applications", f"{len(predictions):,}")
        b.metric("Flagged at this threshold", f"{flagged.sum():,} ({flagged.mean():.1%})")
        counts = pd.cut(predictions["TARGET"], bins=[i / 20 for i in range(21)], include_lowest=True).value_counts().sort_index()
        st.bar_chart(pd.DataFrame({"applications": counts.values}, index=[f"{iv.left:.2f}" for iv in counts.index]))
        lookup = st.text_input("Look up an application ID (SK_ID_CURR)")
        if lookup.strip().isdigit():
            row = predictions[predictions["SK_ID_CURR"].eq(int(lookup))]
            if len(row):
                st.dataframe(row, hide_index=True)
            else:
                st.warning("ID not found.")
        st.dataframe(predictions.sort_values("TARGET", ascending=False).head(100), hide_index=True, width="stretch")
    else:
        st.info("predictions.csv is created by notebook 05.")
