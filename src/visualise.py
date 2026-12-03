"""Matplotlib figures used by the Streamlit app and saved to outputs/visualisations/."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend for servers; must be set before importing pyplot
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR

# Categorical palette (blue, orange) chosen for colour-blind separation.
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax, title: str, xlabel: str = "", ylabel: str = ""):
    """Apply the shared minimal style: left-aligned title, light grid, no box."""
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK, pad=12)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _fig(figsize=(6.4, 3.8)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("white")
    return fig, ax


def plot_price_distribution(df: pd.DataFrame):
    """Histogram of rents, counting each property once even if it has several records."""
    prices = df.drop_duplicates("property_id")["price_kes"] / 1000
    fig, ax = _fig()
    ax.hist(prices, bins=30, color=BLUE, edgecolor="white", linewidth=1)
    _style(ax, "Monthly rent distribution", "Rent (KSh thousand)", "Number of properties")
    fig.tight_layout()
    return fig


def plot_location_counts(df: pd.DataFrame):
    counts = df.drop_duplicates("property_id")["property_location"].value_counts()
    fig, ax = _fig((7.2, 4))
    ax.bar(counts.index, counts.values, color=BLUE)
    _style(ax, "Properties by location", "", "Number of properties")
    ax.tick_params(axis="x", rotation=60)
    fig.tight_layout()
    return fig


def plot_rent_by_location(df: pd.DataFrame):
    """Median rent per area (one row per property), to check price levels make sense."""
    medians = (df.drop_duplicates("property_id").groupby("property_location")["price_kes"]
               .median().sort_values() / 1000)
    fig, ax = _fig((6.4, 5.2))
    ax.barh(medians.index, medians.values, color=BLUE)
    _style(ax, "Median monthly rent by area", "Rent (KSh thousand)", "")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID)
    fig.tight_layout()
    return fig


def plot_property_types(df: pd.DataFrame):
    counts = df.drop_duplicates("property_id")["property_type"].value_counts()
    fig, ax = _fig((5, 3.8))
    bars = ax.bar(counts.index, counts.values, color=BLUE, width=0.5)
    ax.bar_label(bars, color=INK, padding=3)
    _style(ax, "Properties by type", "", "Number of properties")
    fig.tight_layout()
    return fig


def plot_target_distribution(df: pd.DataFrame):
    """Label counts per record, since each label belongs to a renter-property pair."""
    counts = df["suitable"].value_counts().reindex(["Yes", "No"]).fillna(0)
    fig, ax = _fig((5, 3.8))
    bars = ax.bar(["Suitable", "Not suitable"], counts.values, color=[BLUE, ORANGE], width=0.5)
    ax.bar_label(bars, color=INK, padding=3)
    _style(ax, "Target balance (suitable)", "", "Number of records")
    fig.tight_layout()
    return fig


def plot_price_by_suitability(df: pd.DataFrame):
    """Stacked histogram of rent by label, showing how suitability varies with price."""
    fig, ax = _fig()
    bins = np.linspace(df["price_kes"].min(), df["price_kes"].max(), 11) / 1000
    yes = df.loc[df["suitable"] == "Yes", "price_kes"] / 1000
    no = df.loc[df["suitable"] == "No", "price_kes"] / 1000
    ax.hist([yes, no], bins=bins, stacked=True, color=[BLUE, ORANGE],
            edgecolor="white", linewidth=2, label=["Suitable", "Not suitable"])
    _style(ax, "Rent by suitability label", "Rent (KSh thousand)", "Number of records")
    ax.legend(frameon=False, labelcolor=MUTED)
    fig.tight_layout()
    return fig


def plot_confusion_matrix(cm, title: str):
    cm = np.array(cm)
    fig, ax = _fig((4.6, 3.9))
    ax.imshow(cm, cmap="Blues", vmin=0)
    labels = ["Not suitable", "Suitable"]
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted", color=MUTED)
    ax.set_ylabel("Actual", color=MUTED)
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK, pad=12)
    for (i, j), v in np.ndenumerate(cm):
        # White text on dark cells and dark text on light cells keeps counts readable.
        ax.text(j, i, str(v), ha="center", va="center", fontsize=16,
                color="white" if v > cm.max() / 2 else INK)
    ax.tick_params(colors=MUTED, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    return fig


def plot_model_comparison(cv: dict):
    """Grouped bars of mean cross-validated metrics, with +/-1 std error bars."""
    models = list(cv)
    metrics = ["accuracy", "precision", "recall", "f1"]
    # With the usual three models: baseline grey, comparison orange, primary model blue.
    colours = [GREY, ORANGE, BLUE][-len(models):] if len(models) <= 3 else [BLUE] * len(models)
    fig, ax = _fig((7.2, 4))
    width = 0.8 / len(models)
    for k, name in enumerate(models):
        means = [cv[name][m]["mean"] for m in metrics]
        stds = [cv[name][m]["std"] for m in metrics]
        ax.bar(np.arange(len(metrics)) + k * width, means, width * 0.9, yerr=stds,
               color=colours[k], label=name, error_kw={"ecolor": MUTED, "capsize": 3, "lw": 1})
    ax.set_xticks(np.arange(len(metrics)) + width * (len(models) - 1) / 2,
                  [m.capitalize() if m != "f1" else "F1" for m in metrics])
    ax.set_ylim(0, 1.15)
    _style(ax, "Cross-validated metrics (mean +/- std)", "", "Score")
    ax.legend(frameon=False, labelcolor=MUTED, ncol=len(models), loc="upper center")
    fig.tight_layout()
    return fig


def plot_feature_importance(importances: list[dict], top_n: int = 10):
    top = importances[:top_n][::-1]
    fig, ax = _fig((6.4, 4))
    ax.barh([d["feature"] for d in top], [d["importance"] for d in top], color=BLUE)
    _style(ax, "Random Forest feature importance", "Importance (impurity-based)", "")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID)
    fig.tight_layout()
    return fig


def save_all_figures(df: pd.DataFrame, metrics: dict, out_dir: Path = FIGURES_DIR) -> list[Path]:
    """Write every figure to PNG files and return their paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    figures = {
        "price_distribution.png": plot_price_distribution(df),
        "properties_by_location.png": plot_location_counts(df),
        "rent_by_location.png": plot_rent_by_location(df),
        "property_types.png": plot_property_types(df),
        "target_distribution.png": plot_target_distribution(df),
        "price_by_suitability.png": plot_price_by_suitability(df),
        "model_comparison_cv.png": plot_model_comparison(metrics["cross_validation"]),
        "confusion_matrix_random_forest.png": plot_confusion_matrix(
            metrics["holdout"]["Random Forest"]["confusion_matrix"],
            "Random Forest - hold-out confusion matrix"),
        "feature_importance.png": plot_feature_importance(metrics["feature_importance"]),
    }
    paths = []
    for filename, fig in figures.items():
        path = out_dir / filename
        fig.savefig(path, dpi=160, facecolor="white")
        plt.close(fig)
        paths.append(path)
    return paths
