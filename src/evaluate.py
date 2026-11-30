"""Metrics and figures. Figures are PNGs with labeled axes and no in-plot titles
(captions go in the report)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)

# Fixed categorical order (one color + one marker per subtype, never cycled).
SUBTYPE_COLORS = {"LumA": "#257de0", "LumB": "#f47230", "Her2": "#00b894", "Basal": "#f2a600"}
SUBTYPE_MARKERS = {"LumA": "o", "LumB": "s", "Her2": "^", "Basal": "D"}
FALLBACK_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT = "#333333"
GRID = "#e5e5e5"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#999999")
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)


def _color(cls, i):
    return SUBTYPE_COLORS.get(cls, FALLBACK_COLORS[i % len(FALLBACK_COLORS)])


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# ------------------------------------------------------------------ metrics

def compute_metrics(y_true, y_pred, classes):
    labels = list(range(len(classes)))
    recalls = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    metrics = {
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }
    metrics.update({f"recall_{c}": r for c, r in zip(classes, recalls)})
    return metrics


def summarize_seeds(per_seed, group_cols=("model", "classifier")):
    """Mean +/- std across seeds for every numeric metric column."""
    metric_cols = [c for c in per_seed.columns if c not in (*group_cols, "seed")]
    grouped = per_seed.groupby(list(group_cols))[metric_cols]
    mean, std = grouped.mean(), grouped.std(ddof=1)
    n = per_seed.groupby(list(group_cols))["seed"].nunique().rename("n_seeds")
    formatted = mean.round(3).astype(str) + " ± " + std.round(3).astype(str)
    return formatted.join(n).reset_index(), mean, std


# ------------------------------------------------------------------ figures

def plot_training_curves(history, path, warmup_epochs=None, best_epoch=None):
    """Train/val loss per epoch. For the VAE, the KL warm-up period is shaded."""
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(history["epoch"], history["train_loss"], color="#257de0", lw=2, label="Train")
    ax.plot(history["epoch"], history["val_loss"], color="#f47230", lw=2, label="Validation")
    if warmup_epochs:
        ax.axvspan(1, warmup_epochs, color="#999999", alpha=0.12, lw=0, label="KL warm-up (β: 0→1)")
    if best_epoch is not None:
        ax.axvline(best_epoch, color="#666666", lw=1, ls="--", label=f"Best epoch ({best_epoch})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(axis="y", color=GRID, lw=0.8)
    _style(ax)
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, path)


def plot_reconstruction_curves(histories, path):
    """Per-gene validation MSE for several models on one shared axis (AE vs VAE)."""
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for i, (name, h) in enumerate(histories.items()):
        ax.plot(h["epoch"], h["val_recon_mse"], color=FALLBACK_COLORS[i], lw=2, label=name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation reconstruction MSE (per gene)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    _style(ax)
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, path)


def plot_confusion_matrix(y_true, y_pred, classes, path):
    """Counts with row-normalized color (row = true subtype, so the diagonal is recall)."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.4, 3.9))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]}\n{cm_norm[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if cm_norm[i, j] > 0.6 else TEXT)
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted subtype")
    ax.set_ylabel("True PAM50 subtype")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Fraction of true class", color=TEXT, fontsize=8)
    cbar.ax.tick_params(labelsize=8)
    ax.tick_params(colors=TEXT, labelsize=9)
    return _save(fig, path), cm


def plot_latent_umap(Z_train, y_train, Z_test, y_test, classes, path, seed=0):
    """UMAP fit on training latents only; test latents are projected with the same map.

    Train points are small and faint; test points are larger with a dark edge.
    Subtype is encoded by both color and marker shape.
    """
    import umap

    reducer = umap.UMAP(n_neighbors=15, min_dist=0.3, random_state=seed)
    E_train = reducer.fit_transform(Z_train)
    E_test = reducer.transform(Z_test)

    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    for i, cls in enumerate(classes):
        tr, te = y_train == i, y_test == i
        ax.scatter(E_train[tr, 0], E_train[tr, 1], s=10, alpha=0.35, color=_color(cls, i),
                   marker=SUBTYPE_MARKERS.get(cls, "o"), lw=0)
        ax.scatter(E_test[te, 0], E_test[te, 1], s=34, alpha=0.95, color=_color(cls, i),
                   marker=SUBTYPE_MARKERS.get(cls, "o"), edgecolors="#222222", linewidths=0.6,
                   label=cls)
    # second legend entry type: split
    ax.scatter([], [], s=10, color="#999999", alpha=0.5, lw=0, label="Train (faint)")
    ax.scatter([], [], s=34, color="#999999", edgecolors="#222222", linewidths=0.6, label="Test (outlined)")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_xticks([])
    ax.set_yticks([])
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    return _save(fig, path)
