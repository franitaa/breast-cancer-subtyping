"""Baselines and evaluation for PAM50 subtype classification (TCGA-BRCA).

Run after preprocess_tcga.py:
    python -m pip install pandas numpy scikit-learn pyarrow matplotlib umap-learn
    python baselines.py

Reads the files written by preprocess_tcga.py in data/processed/ and writes
everything to results/baselines/:
    results_table.csv          one row per model: test macro-F1, accuracy, balanced accuracy
    best_hyperparameters.json  what was picked on the validation set
    confusion_<model>.png      row-normalized confusion matrix on the test set
    report_<model>.txt         per-class precision / recall / F1 on the test set
    embedding_umap.png         2-D view of the expression data colored by subtype
                               (falls back to PCA if umap-learn is not installed)

Models (hyperparameters picked by macro-F1, final models trained on train, scored once on test):
    1. Logistic regression on all 5,000 genes
    2. PCA + logistic regression (same pipeline as an AE/VAE latent, but linear)
    3. Supervised MLP on all genes (mean +/- sample std over 3 seeds; alpha picked on
       validation macro-F1 averaged over the seeds)

Logistic regression and PCA + logistic regression are deterministic: one run each, no std.
The MLP uses early stopping (15% of the training set held out per fit, patience 15).

Choosing C: all logistic regressions (here, in evaluate_latent and in beyond_pam50.py) pick
C by stratified 5-fold cross-validation on train + validation pooled (697 tumors), not on
the 123-tumor validation set alone, whose macro-F1 differences between C values were
smaller than one tumor. The final model is then trained on the training set only, as
before, and the test set is used once. select_C() starts from LR_C_GRID and extends it by
factors of 10 while an edge value is strictly the best (between 1e-8 and 1e4); a warning is
printed if the chosen C is still at an edge. For PCA + logistic regression, PCA is refit
inside each fold. The MLP keeps alpha selection on the validation set (3 seeds averaged).

The VAE can be scored with exactly the same protocol:
    from baselines import evaluate_latent
    evaluate_latent("VAE latent", Z_train, y_train, Z_val, y_val, Z_test, y_test)
where Z_* are the encoder outputs (e.g. the mean vector mu) for each split.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

SUBTYPES = ["LumA", "LumB", "Her2", "Basal"]
PROJECT_ROOT = Path(__file__).resolve().parent

LR_C_GRID = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
PCA_DIM_GRID = [8, 16, 32, 64, 128]
MLP_ALPHA_GRID = [1e-4, 1e-3, 1e-2, 1e-1]
MLP_SEEDS = [0, 1, 2]
CV_FOLDS = 5


# ---------------------------------------------------------------- data

def load_split(data_dir, split):
    X = pd.read_parquet(data_dir / f"X_{split}_scaled.parquet")
    y = pd.read_csv(data_dir / f"y_{split}.csv")
    if X.index.tolist() != y["sample_id"].tolist():
        raise ValueError(f"{split}: sample IDs in X and y are not aligned")
    return X.to_numpy(dtype=np.float32), y["subtype"].to_numpy(), X.index


def load_data(data_dir):
    splits = {}
    for split in ["train", "validation", "test"]:
        splits[split] = load_split(data_dir, split)
        X, y, _ = splits[split]
        counts = pd.Series(y).value_counts().reindex(SUBTYPES, fill_value=0)
        print(f"{split:>10}: {X.shape[0]} samples x {X.shape[1]} genes | "
              + ", ".join(f"{k} {v}" for k, v in counts.items()))
    return splits


# ---------------------------------------------------------------- metrics

def scores(y_true, y_pred):
    return {
        "macro_f1": f1_score(y_true, y_pred, labels=SUBTYPES, average="macro"),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }


def save_test_outputs(name, y_true, y_pred, out_dir):
    slug = name.lower().replace(" ", "_").replace("+", "plus").replace("/", "_")
    report = classification_report(y_true, y_pred, labels=SUBTYPES, digits=3, zero_division=0)
    (out_dir / f"report_{slug}.txt").write_text(f"{name} (test set)\n\n{report}")
    plot_confusion(name, y_true, y_pred, out_dir / f"confusion_{slug}.png")


def plot_confusion(name, y_true, y_pred, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = confusion_matrix(y_true, y_pred, labels=SUBTYPES)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(SUBTYPES)):
        for j in range(len(SUBTYPES)):
            color = "white" if cm_norm[i, j] > 0.6 else "black"
            ax.text(j, i, f"{cm_norm[i, j]:.2f}\n(n={cm[i, j]})",
                    ha="center", va="center", fontsize=8, color=color)
    ax.set_xticks(range(len(SUBTYPES)), SUBTYPES)
    ax.set_yticks(range(len(SUBTYPES)), SUBTYPES)
    ax.set_xlabel("Predicted subtype")
    ax.set_ylabel("True PAM50 subtype")
    ax.set_title(name, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- models

def logistic(C, seed=0):
    return LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=seed)


def check_grid_edge(name, C, grid=None):
    """Warn when the selected C sits at the edge of the grid (the optimum may lie outside it)."""
    grid = LR_C_GRID if grid is None else grid
    if C in (min(grid), max(grid)):
        print(f"  WARNING [{name}]: selected C={C:g} is at the edge of the grid "
              f"{[float(f'{c:g}') for c in sorted(grid)]}")


def select_C(score, name="", floor=1e-8, ceiling=1e4, warn=True):
    """Pick C maximizing score(C) (the mean cross-validated macro-F1). Starts from LR_C_GRID
    and, while an edge value is strictly the best, adds C/10 or C*10 (within floor..ceiling).
    Returns (best_C, {C: score})."""
    val = {C: score(C) for C in LR_C_GRID}
    while True:
        Cs = sorted(val)
        best = max(Cs, key=lambda c: (val[c], -c))  # ties: smallest C
        if best == Cs[0] and val[Cs[0]] > val[Cs[1]] and Cs[0] / 10 >= floor:
            val[Cs[0] / 10] = score(Cs[0] / 10)
        elif best == Cs[-1] and val[Cs[-1]] > val[Cs[-2]] and Cs[-1] * 10 <= ceiling:
            val[Cs[-1] * 10] = score(Cs[-1] * 10)
        else:
            break
    if warn:
        check_grid_edge(name, best, list(val))
    return best, val


def cv_folds(y, seed=0):
    """Stratified CV folds (train_idx, test_idx) over the pooled train + validation labels."""
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def cv_logistic_score(X, y, labels=None, folds=None, transform=None):
    """Return C -> mean macro-F1 of class-weighted logistic regression over the CV folds.
    X, y are train + validation pooled. transform(X_fit, X_eval), if given, is refit in
    each fold (e.g. PCA) and returns the transformed (X_fit, X_eval)."""
    labels = SUBTYPES if labels is None else labels
    folds = cv_folds(y) if folds is None else folds
    cache = []
    for tr, te in folds:
        Xa, Xb = (X[tr], X[te]) if transform is None else transform(X[tr], X[te])
        cache.append((Xa, y[tr], Xb, y[te]))

    def score(C):
        return float(np.mean([f1_score(yb, logistic(C).fit(Xa, ya).predict(Xb), labels=labels,
                                       average="macro") for Xa, ya, Xb, yb in cache]))
    return score


class _DecodedMLP:
    """MLP trained on integer labels (works around a scikit-learn 1.6 early-stopping bug
    with string labels) that still predicts subtype names."""

    def __init__(self, mlp, encoder):
        self.mlp, self.encoder = mlp, encoder

    def predict(self, X):
        return self.encoder.inverse_transform(self.mlp.predict(X))


def fit_mlp(alpha, seed, X, y):
    encoder = LabelEncoder().fit(SUBTYPES)
    y_int = encoder.transform(y)
    mlp = MLPClassifier(hidden_layer_sizes=(256, 64), alpha=alpha, learning_rate_init=1e-3,
                        batch_size=64, max_iter=300, early_stopping=True,
                        validation_fraction=0.15, n_iter_no_change=15, random_state=seed)
    weights = compute_sample_weight("balanced", y_int)
    try:
        mlp.fit(X, y_int, sample_weight=weights)
    except TypeError:
        # scikit-learn < 1.7 has no sample_weight for MLPClassifier: fall back to unweighted
        mlp = MLPClassifier(**mlp.get_params())
        mlp.fit(X, y_int)
    return _DecodedMLP(mlp, encoder)


def run_logistic(splits):
    (Xtr, ytr, _), (Xva, yva, _), (Xte, yte, _) = splits["train"], splits["validation"], splits["test"]
    X, y = np.vstack([Xtr, Xva]), np.concatenate([ytr, yva])
    best_C, cv = select_C(cv_logistic_score(X, y), "Logistic regression")
    model = logistic(best_C).fit(Xtr, ytr)
    return model.predict(Xva), model.predict(Xte), {"C": best_C, "cv_macro_f1": cv[best_C]}


def run_pca_logistic(splits):
    (Xtr, ytr, _), (Xva, yva, _), (Xte, yte, _) = splits["train"], splits["validation"], splits["test"]
    X, y = np.vstack([Xtr, Xva]), np.concatenate([ytr, yva])
    folds = cv_folds(y)
    max_dim = min(Xtr.shape) - 1
    best, best_f1 = None, -1.0
    for dim in [d for d in PCA_DIM_GRID if d <= max_dim]:
        def pca_transform(Xa, Xb, dim=dim):
            p = PCA(n_components=dim, random_state=0).fit(Xa)
            return p.transform(Xa), p.transform(Xb)
        C, cv = select_C(cv_logistic_score(X, y, folds=folds, transform=pca_transform), warn=False)
        if cv[C] > best_f1:
            best, best_f1, best_grid = (dim, C), cv[C], list(cv)
    dim, C = best
    check_grid_edge(f"PCA {dim} + logistic regression", C, best_grid)
    pca = PCA(n_components=dim, random_state=0).fit(Xtr)
    model = logistic(C).fit(pca.transform(Xtr), ytr)
    return (model.predict(pca.transform(Xva)), model.predict(pca.transform(Xte)),
            {"n_components": dim, "C": C, "cv_macro_f1": best_f1,
             "explained_variance": float(pca.explained_variance_ratio_.sum())})


def run_mlp(splits):
    """Pick alpha by validation macro-F1 averaged over all seeds, then keep those runs."""
    (Xtr, ytr, _), (Xva, yva, _), (Xte, yte, _) = splits["train"], splits["validation"], splits["test"]
    runs_by_alpha, val = {}, {}
    for a in MLP_ALPHA_GRID:
        models = [fit_mlp(a, seed, Xtr, ytr) for seed in MLP_SEEDS]
        runs_by_alpha[a] = [(m.predict(Xva), m.predict(Xte)) for m in models]
        val[a] = float(np.mean([scores(yva, pv)["macro_f1"] for pv, _ in runs_by_alpha[a]]))
    best_alpha = max(val, key=val.get)
    return runs_by_alpha[best_alpha], {"alpha": best_alpha, "hidden_layers": [256, 64],
                                       "seeds": MLP_SEEDS, "alpha_chosen_on": "mean val macro-F1 over seeds"}


def evaluate_latent(name, Z_train, y_train, Z_val, y_val, Z_test, y_test, out_dir=None):
    """Score any learned representation (e.g. VAE mu) with the same protocol as PCA + LR:
    C by 5-fold CV on train + validation, final model trained on train, scored once on test."""
    Z = np.vstack([np.asarray(Z_train), np.asarray(Z_val)])
    y = np.concatenate([np.asarray(y_train), np.asarray(y_val)])
    best_C, cv = select_C(cv_logistic_score(Z, y), name)
    model = logistic(best_C).fit(Z_train, y_train)
    pred_test = model.predict(Z_test)
    row = {"model": name, "n_features": Z_train.shape[1], "runs": "1 (deterministic)",
           "best_C": best_C, "cv_macro_f1": cv[best_C],
           "val_macro_f1": scores(y_val, model.predict(Z_val))["macro_f1"],
           **{f"test_{k}": v for k, v in scores(y_test, pred_test).items()}}
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        save_test_outputs(name, y_test, pred_test, out_dir)
    return row


# ---------------------------------------------------------------- embedding plot

def plot_embedding(splits, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X = np.vstack([splits[s][0] for s in ["train", "validation", "test"]])
    y = np.concatenate([splits[s][1] for s in ["train", "validation", "test"]])
    Z50 = PCA(n_components=min(50, min(X.shape) - 1), random_state=0).fit_transform(X)
    try:
        import umap
        Z = umap.UMAP(n_neighbors=15, min_dist=0.3, random_state=0).fit_transform(Z50)
        method, path = "UMAP", out_dir / "embedding_umap.png"
    except ImportError:
        print("umap-learn not installed: plotting the first two PCA components instead")
        Z = Z50[:, :2]
        method, path = "PCA", out_dir / "embedding_pca.png"

    colors = {"LumA": "#1f77b4", "LumB": "#17becf", "Her2": "#d62728", "Basal": "#2ca02c"}
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    for subtype in SUBTYPES:
        mask = y == subtype
        ax.scatter(Z[mask, 0], Z[mask, 1], s=8, alpha=0.75, c=colors[subtype],
                   label=f"{subtype} (n={mask.sum()})")
    ax.set_xlabel(f"{method} 1")
    ax.set_ylabel(f"{method} 2")
    ax.set_title(f"TCGA-BRCA expression ({X.shape[1]} genes), {method}", fontsize=10)
    ax.legend(fontsize=8, markerscale=2, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("Saved:", path)


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "processed")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results" / "baselines")
    parser.add_argument("--no-embedding", action="store_true", help="skip the UMAP/PCA plot")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    splits = load_data(args.data_dir)
    yva, yte = splits["validation"][1], splits["test"][1]
    rows, best_params = [], {}

    print("\n[1/3] Logistic regression on all genes")
    pred_val, pred_test, params = run_logistic(splits)
    best_params["Logistic regression"] = params
    rows.append({"model": "Logistic regression", "n_features": splits["train"][0].shape[1],
                 "runs": "1 (deterministic)", "best_C": params["C"],
                 "cv_macro_f1": params["cv_macro_f1"],
                 "val_macro_f1": scores(yva, pred_val)["macro_f1"],
                 **{f"test_{k}": v for k, v in scores(yte, pred_test).items()}})
    save_test_outputs("Logistic regression", yte, pred_test, args.out_dir)

    print("[2/3] PCA + logistic regression")
    pred_val, pred_test, params = run_pca_logistic(splits)
    best_params["PCA + logistic regression"] = params
    rows.append({"model": "PCA + logistic regression", "n_features": params["n_components"],
                 "runs": "1 (deterministic)", "best_C": params["C"],
                 "cv_macro_f1": params["cv_macro_f1"],
                 "val_macro_f1": scores(yva, pred_val)["macro_f1"],
                 **{f"test_{k}": v for k, v in scores(yte, pred_test).items()}})
    save_test_outputs("PCA + logistic regression", yte, pred_test, args.out_dir)

    print("[3/3] MLP (3 seeds)")
    runs, params = run_mlp(splits)
    best_params["MLP"] = params
    test_runs = [scores(yte, pt) for _, pt in runs]
    row = {"model": "MLP", "n_features": splits["train"][0].shape[1],
           "runs": f"{len(MLP_SEEDS)} seeds", "best_C": "-", "cv_macro_f1": np.nan,
           "val_macro_f1": float(np.mean([scores(yva, pv)["macro_f1"] for pv, _ in runs]))}
    for k in ["macro_f1", "accuracy", "balanced_accuracy"]:
        values = [r[k] for r in test_runs]
        row[f"test_{k}"] = float(np.mean(values))
        row[f"test_{k}_std"] = float(np.std(values, ddof=1))  # sample std, as in the AE/VAE summary
    rows.append(row)
    save_test_outputs("MLP", yte, runs[0][1], args.out_dir)  # confusion matrix from seed 0

    table = pd.DataFrame(rows)
    table_path = args.out_dir / "results_table.csv"
    table.round(4).to_csv(table_path, index=False)
    (args.out_dir / "best_hyperparameters.json").write_text(json.dumps(best_params, indent=2))

    print("\nTest-set results (LR C by 5-fold CV on train+val; MLP alpha on validation):")
    cols = ["model", "n_features", "runs", "best_C", "cv_macro_f1", "val_macro_f1", "test_macro_f1",
            "test_accuracy", "test_balanced_accuracy"]
    print(table[cols].round(3).to_string(index=False))
    print("MLP: mean over seeds", MLP_SEEDS, "| sample std (ddof=1) of test macro-F1 =",
          round(row["test_macro_f1_std"], 3))
    print("\nSaved:", table_path)

    if not args.no_embedding:
        plot_embedding(splits, args.out_dir)


if __name__ == "__main__":
    main()
