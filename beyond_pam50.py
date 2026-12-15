"""Beyond PAM50: three analyses for the final report (BME 6790, Project 2).

Run from the repo folder after preprocess_tcga.py, next to baselines.py:
    python beyond_pam50.py

It needs data/processed/ (X_*_scaled.parquet, y_*.csv) and, for part 3,
data/raw/BRCA_clinicalMatrix, both written by preprocess_tcga.py.
Everything is saved to results/beyond_pam50/.

1. PAM50 gene ablation
   PAM50 labels are computed from 50 genes that our models also see, so part of
   the classification task is circular. We remove those genes from the 5,000 and
   score logistic regression and PCA (32 components) + logistic regression again,
   with the same splits and protocol as baselines.py. It also writes the reduced
   dataset to data/processed_no_pam50/ (same file format) and, if
   configs/default.yaml exists, configs/no_pam50.yaml, so the AE/VAE can be
   retrained without PAM50 genes:
       python -m src.train --config configs/no_pam50.yaml
   (configs/no_pam50.yaml is generated locally: don't commit it.)
   Interpretation: genes co-expressed with the PAM50 genes (ER targets, mitotic genes)
   carry the same signal, so a small drop shows the signal is redundant, not that our
   labels are independent of the PAM50 genes.

2. Proliferation and Luminal A/B errors
   Luminal B tumors proliferate more than Luminal A (clinically: Ki-67). We score
   each test tumor with the mean expression of the 11-gene proliferation signature
   used with PAM50 (Nielsen et al., 2010) and plot it for LumA and LumB, marking
   the tumors logistic regression misclassifies. Mann-Whitney U tests compare LumA vs
   LumB, and misclassified vs correctly classified tumors within each subtype.

3. Clinical (IHC) subtypes, defined independently of gene expression
   From the clinical matrix, each tumor gets an immunohistochemistry group from its
   ER, PR and HER2 receptor status: HR+/HER2-, HER2+ or triple-negative. We then
   ask how well each representation predicts it: the PAM50 label alone, all genes,
   genes without PAM50, and PCA. A learned latent can be added with
   evaluate_representation() (see the bottom of this docstring).

Uncertainty: every test macro-F1 comes with a 95% bootstrap CI (2,000 resamples of the
test set), and comparisons use a paired bootstrap (same resampled tumors for both models)
for the difference against a reference row. All logistic regressions pick C as in
baselines.py: 5-fold CV on train + validation pooled, final model trained on train only.

Scoring a learned latent (e.g. the VAE mean) on the IHC task, from Python:
    from beyond_pam50 import load_ihc_task, evaluate_representation
    task = load_ihc_task()                      # labels aligned to the processed splits
    evaluate_representation("VAE latent", Z_train, Z_val, Z_test, task)
where Z_* are the encoder outputs for the train / validation / test tumors, in the
same order as the rows of X_*_scaled.parquet.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from scipy.stats import mannwhitneyu
from sklearn.metrics import accuracy_score, f1_score, recall_score

from baselines import SUBTYPES, cv_logistic_score, load_data, select_C

PROJECT_ROOT = Path(__file__).resolve().parent
SPLITS = ["train", "validation", "test"]
PCA_DIM = 32
N_BOOT = 2000

# The 50 PAM50 genes (Parker et al., 2009), with older symbols used in some datasets.
PAM50_GENES = {
    "ACTR3B": [], "ANLN": [], "BAG1": [], "BCL2": [], "BIRC5": [], "BLVRA": [],
    "CCNB1": [], "CCNE1": [], "CDC20": [], "CDC6": [], "CDH3": [], "CENPF": [],
    "CEP55": [], "CXXC5": [], "EGFR": [], "ERBB2": [], "ESR1": [], "EXO1": [],
    "FGFR4": [], "FOXA1": [], "FOXC1": [], "GPR160": [], "GRB7": [], "KIF2C": [],
    "KRT14": [], "KRT17": [], "KRT5": [], "MAPT": [], "MDM2": [], "MELK": [],
    "MIA": [], "MKI67": [], "MLPH": [], "MMP11": [], "MYBL2": [], "MYC": [],
    "NAT1": [], "NDC80": ["KNTC2"], "NUF2": ["CDCA1"], "ORC6": ["ORC6L"],
    "PGR": [], "PHGDH": [], "PTTG1": [], "RRM2": [], "SFRP1": [], "SLC39A6": [],
    "TMEM45B": [], "TYMS": [], "UBE2C": [], "UBE2T": [],
}
assert len(PAM50_GENES) == 50

# 11-gene proliferation signature used with PAM50 (Nielsen et al., 2010).
PROLIFERATION_GENES = {
    "BIRC5": [], "CCNB1": [], "CDC20": [], "NUF2": ["CDCA1"], "CEP55": [],
    "NDC80": ["KNTC2"], "MKI67": [], "PTTG1": [], "RRM2": [], "TYMS": [], "UBE2C": [],
}

IHC_GROUPS = ["HR+/HER2-", "HER2+", "Triple-negative"]


# ---------------------------------------------------------------- helpers

def find_genes(columns, gene_dict):
    """Map each gene (or one of its aliases) to the column that holds it, if any."""
    upper = {c.upper(): c for c in columns}
    found = {}
    for gene, aliases in gene_dict.items():
        for name in [gene] + aliases:
            if name.upper() in upper:
                found[gene] = upper[name.upper()]
                break
    return found


def gene_columns(data_dir):
    return pd.read_parquet(data_dir / "X_train_scaled.parquet").columns.tolist()


def tune_logistic(Xtr, ytr, Xva, yva, labels, name=""):
    """Class-weighted logistic regression; C by 5-fold CV on train + validation pooled
    (baselines.select_C), final model trained on train. Returns (model, C, CV macro-F1)."""
    X, y = np.vstack([Xtr, Xva]), np.concatenate([np.asarray(ytr), np.asarray(yva)])
    best_C, cv = select_C(cv_logistic_score(X, y, labels), name or f"{Xtr.shape[1]} features")
    best_f1 = cv[best_C]
    model = LogisticRegression(C=best_C, class_weight="balanced", max_iter=5000, random_state=0)
    return model.fit(Xtr, ytr), best_C, best_f1


def _macro_f1_and_recall(cm):
    """Macro-F1 and per-class recall from confusion matrices of shape (..., k, k)."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype(float)
    support, predicted = cm.sum(axis=-1), cm.sum(axis=-2)
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(support + predicted > 0, 2 * tp / (support + predicted), 0.0)
        recall = np.where(support > 0, tp / support, 0.0)
    return f1.mean(axis=-1), recall


def _boot_confusions(y_true, y_pred, labels, idx):
    """Confusion matrices for each bootstrap resample (rows of idx)."""
    code = {label: i for i, label in enumerate(labels)}
    k = len(labels)
    t = np.array([code.get(v, -1) for v in y_true])
    p = np.array([code.get(v, -1) for v in y_pred])
    t, p = t[idx], p[idx]
    ok = (t >= 0) & (p >= 0)
    flat = np.where(ok, t * k + p, k * k)
    counts = np.apply_along_axis(np.bincount, 1, flat, minlength=k * k + 1)[:, :k * k]
    return counts.reshape(len(idx), k, k)


def bootstrap(y_true, y_pred, labels, ref_pred=None, focus=None, n_boot=N_BOOT, seed=0):
    """95% CI of test macro-F1 and, if ref_pred is given, of the paired difference
    (this model minus the reference) on the same resampled tumors."""
    idx = np.random.default_rng(seed).integers(0, len(y_true), (n_boot, len(y_true)))
    f1, rec = _macro_f1_and_recall(_boot_confusions(y_true, y_pred, labels, idx))
    out = {"test_macro_f1_ci_low": np.percentile(f1, 2.5),
           "test_macro_f1_ci_high": np.percentile(f1, 97.5)}
    if ref_pred is not None:
        f1_ref, rec_ref = _macro_f1_and_recall(_boot_confusions(y_true, ref_pred, labels, idx))
        d = f1 - f1_ref
        out.update({"delta_vs_ref": f1_score(y_true, y_pred, labels=labels, average="macro")
                    - f1_score(y_true, ref_pred, labels=labels, average="macro"),
                    "delta_ci_low": np.percentile(d, 2.5), "delta_ci_high": np.percentile(d, 97.5)})
        if focus is not None:
            j = labels.index(focus)
            dr = rec[:, j] - rec_ref[:, j]
            out.update({f"delta_recall_{focus}_ci_low": np.percentile(dr, 2.5),
                        f"delta_recall_{focus}_ci_high": np.percentile(dr, 97.5)})
    return {k: round(float(v), 4) for k, v in out.items()}


def score_row(name, condition, n_features, y_true, y_pred, labels, best_C, cv_f1,
              ref_pred=None, ref_name=None, focus=None):
    row = {
        "representation": name, "genes": condition, "n_features": n_features,
        "best_C": best_C, "cv_macro_f1": round(cv_f1, 4),
        "test_macro_f1": round(f1_score(y_true, y_pred, labels=labels, average="macro"), 4),
        "test_accuracy": round(accuracy_score(y_true, y_pred), 4),
    }
    recalls = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    for label, r in zip(labels, recalls):
        row[f"recall_{label}"] = round(r, 3)
    row.update(bootstrap(np.asarray(y_true), np.asarray(y_pred), labels,
                         None if ref_pred is None else np.asarray(ref_pred), focus))
    row["reference"] = ref_name or "-"
    if ref_pred is not None:
        row["test_predictions_changed"] = int((np.asarray(y_pred) != np.asarray(ref_pred)).sum())
    return row


def print_table(table, labels):
    cols = ["representation", "genes", "n_features", "best_C", "cv_macro_f1", "test_macro_f1",
            "test_macro_f1_ci_low", "test_macro_f1_ci_high", "test_accuracy"]
    cols += [f"recall_{g}" for g in labels]
    cols += [c for c in ["reference", "delta_vs_ref", "delta_ci_low", "delta_ci_high",
                         "test_predictions_changed"] if c in table]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(table[cols].to_string(index=False))


# ---------------------------------------------------------------- 1. ablation

def run_ablation(data_dir, out_dir, write_reduced=True):
    print("\n=== 1. PAM50 gene ablation ===")
    splits = load_data(data_dir)
    genes = gene_columns(data_dir)
    found = find_genes(genes, PAM50_GENES)
    missing = sorted(set(PAM50_GENES) - set(found))
    print(f"PAM50 genes among the {len(genes)} selected genes: {len(found)} of 50")
    if missing:
        print("Not in the selected genes (already absent):", ", ".join(missing))
    pam50_cols = set(found.values())
    keep = np.array([g not in pam50_cols for g in genes])

    (Xtr, ytr, _), (Xva, yva, _), (Xte, yte, _) = (splits[s] for s in SPLITS)
    rows, ref = [], {}
    pca_name = f"PCA ({PCA_DIM}) + logistic regression"
    for condition, mask in [("all genes", np.ones_like(keep)), ("without PAM50 genes", keep)]:
        tr, va, te = Xtr[:, mask], Xva[:, mask], Xte[:, mask]
        is_ref = condition == "all genes"
        model, C, vf1 = tune_logistic(tr, ytr, va, yva, SUBTYPES, f"LR, {condition}")
        pred = model.predict(te)
        rows.append(score_row("Logistic regression", condition, tr.shape[1], yte, pred, SUBTYPES,
                              C, vf1, None if is_ref else ref["lr"], None if is_ref else "all genes"))
        ref.setdefault("lr", pred)
        pca = PCA(n_components=PCA_DIM, random_state=0).fit(tr)
        model, C, vf1 = tune_logistic(pca.transform(tr), ytr, pca.transform(va), yva, SUBTYPES,
                                      f"PCA, {condition}")
        pred = model.predict(pca.transform(te))
        rows.append(score_row(pca_name, condition, PCA_DIM, yte, pred, SUBTYPES, C, vf1,
                              None if is_ref else ref["pca"], None if is_ref else "all genes"))
        ref.setdefault("pca", pred)

    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "ablation_results.csv", index=False)
    print_table(table, SUBTYPES)
    plot_ablation(table, out_dir / "ablation_macro_f1.png")

    if write_reduced:
        write_reduced_dataset(data_dir, pam50_cols)
    return table


def plot_ablation(table, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    reps = table["representation"].unique().tolist()
    conditions = ["all genes", "without PAM50 genes"]
    colors = {"all genes": "#2A6F7C", "without PAM50 genes": "#C2416B"}
    fig, ax = plt.subplots(figsize=(6.4, 4))
    width = 0.36
    for i, cond in enumerate(conditions):
        vals = [table[(table.representation == r) & (table.genes == cond)]["test_macro_f1"].iloc[0]
                for r in reps]
        xs = np.arange(len(reps)) + (i - 0.5) * width
        bars = ax.bar(xs, vals, width, color=colors[cond], label=cond)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(reps)), reps, fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Test macro-F1")
    ax.set_title("Subtype classification with and without the 50 PAM50 genes", fontsize=10, pad=24)
    ax.legend(frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("Saved:", path)


def write_reduced_dataset(data_dir, drop_cols):
    out = PROJECT_ROOT / "data" / "processed_no_pam50"
    out.mkdir(parents=True, exist_ok=True)
    for s in SPLITS:
        X = pd.read_parquet(data_dir / f"X_{s}_scaled.parquet")
        X.drop(columns=[c for c in X.columns if c in drop_cols]).to_parquet(out / f"X_{s}_scaled.parquet")
        pd.read_csv(data_dir / f"y_{s}.csv").to_csv(out / f"y_{s}.csv", index=False)
    print("Saved reduced dataset (for the AE/VAE):", out)

    default_cfg = PROJECT_ROOT / "configs" / "default.yaml"
    if default_cfg.exists():
        text = default_cfg.read_text()
        text = re.sub(r"processed_dir:\s*\S+", "processed_dir: data/processed_no_pam50", text)
        text = re.sub(r"results_dir:\s*\S+", "results_dir: results/no_pam50", text)
        (PROJECT_ROOT / "configs" / "no_pam50.yaml").write_text(text)
        print("Saved configs/no_pam50.yaml (generated locally, don't commit it) ->"
              " python -m src.train --config configs/no_pam50.yaml")
    else:
        print(f"WARNING: {default_cfg} not found, so configs/no_pam50.yaml was not written. "
              "Copy the AE/VAE config and set processed_dir: data/processed_no_pam50.")


# ---------------------------------------------------------------- 2. proliferation

def run_proliferation(data_dir, out_dir):
    print("\n=== 2. Proliferation and Luminal A/B errors ===")
    splits = load_data(data_dir)
    genes = gene_columns(data_dir)
    found = find_genes(genes, PROLIFERATION_GENES)
    print(f"Proliferation genes among the selected genes: {len(found)} of {len(PROLIFERATION_GENES)}"
          f" ({', '.join(found)})")
    if len(found) < 3:
        print("Too few proliferation genes in the selected genes: skipping part 2.")
        return None
    idx = [genes.index(c) for c in found.values()]

    (Xtr, ytr, _), (Xva, yva, _), (Xte, yte, ids) = (splits[s] for s in SPLITS)
    model, C, _ = tune_logistic(Xtr, ytr, Xva, yva, SUBTYPES, "LR, all genes")
    pred = model.predict(Xte)
    score = Xte[:, idx].mean(axis=1)

    df = pd.DataFrame({"sample_id": list(ids), "true": yte, "predicted": pred,
                       "proliferation_score": score})
    df["correct"] = df["true"] == df["predicted"]
    df.to_csv(out_dir / "proliferation_scores.csv", index=False)

    lum = df[df["true"].isin(["LumA", "LumB"])]
    summary = (lum.assign(group=lambda d: d["true"] + " predicted " + d["predicted"])
                  .groupby("group")["proliferation_score"].agg(["count", "mean"]).round(3))
    print(summary.to_string())
    summary.to_csv(out_dir / "proliferation_summary.csv")

    tests = [mann_whitney("True LumA vs true LumB", lum[lum["true"] == "LumA"]["proliferation_score"],
                          lum[lum["true"] == "LumB"]["proliferation_score"])]
    for subtype in ["LumA", "LumB"]:
        d = lum[lum["true"] == subtype]
        tests.append(mann_whitney(f"True {subtype}: misclassified vs correct",
                                  d[~d["correct"]]["proliferation_score"],
                                  d[d["correct"]]["proliferation_score"]))
    tests = pd.DataFrame(tests)
    tests.to_csv(out_dir / "proliferation_tests.csv", index=False)
    print("\nMann-Whitney U tests (two-sided):")
    print(tests.to_string(index=False))

    plot_proliferation(lum, out_dir / "proliferation_luminal_errors.png")
    return summary


def mann_whitney(name, a, b):
    """Two-sided Mann-Whitney U test with the rank-biserial effect size."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    row = {"comparison": name, "n_1": len(a), "n_2": len(b),
           "median_1": round(float(np.median(a)), 3) if len(a) else np.nan,
           "median_2": round(float(np.median(b)), 3) if len(b) else np.nan}
    if len(a) == 0 or len(b) == 0:
        return {**row, "U": np.nan, "p_value": np.nan, "rank_biserial": np.nan}
    res = mannwhitneyu(a, b, alternative="two-sided")
    return {**row, "U": float(res.statistic), "p_value": float(f"{res.pvalue:.3g}"),
            "rank_biserial": round(float(2 * res.statistic / (len(a) * len(b)) - 1), 3)}


def plot_proliferation(lum, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    for i, subtype in enumerate(["LumA", "LumB"]):
        d = lum[lum["true"] == subtype]
        ax.boxplot(d["proliferation_score"], positions=[i], widths=0.5, showfliers=False,
                   medianprops={"color": "#14213D"}, boxprops={"color": "#8A94A6"},
                   whiskerprops={"color": "#8A94A6"}, capprops={"color": "#8A94A6"})
        x = i + rng.uniform(-0.15, 0.15, len(d))
        ok = d["correct"].to_numpy()
        ax.scatter(x[ok], d["proliferation_score"][ok], s=22, color="#2A6F7C", alpha=0.75,
                   label="Correct" if i == 0 else None)
        ax.scatter(x[~ok], d["proliferation_score"][~ok], s=60, color="#E07B39", marker="X",
                   edgecolor="#14213D", linewidth=0.6, label="Misclassified" if i == 0 else None)
    ax.set_xticks([0, 1], ["True LumA", "True LumB"])
    ax.set_ylabel("Proliferation score\n(mean of 11 genes, standardized)")
    ax.set_title("Luminal tumors: proliferation vs. classification errors", fontsize=10)
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("Saved:", path)


# ---------------------------------------------------------------- 3. IHC subtypes

def _status(value):
    """Normalize a receptor status to 1 (positive), 0 (negative) or None."""
    if not isinstance(value, str):
        return None
    v = value.strip().lower()
    if v.startswith("positive"):
        return 1
    if v.startswith("negative"):
        return 0
    return None  # equivocal, indeterminate, not evaluated, missing


def _pick(clinical, *patterns):
    """First column whose lowercase name contains every word of a pattern."""
    for pattern in patterns:
        words = pattern.lower().split()
        for col in clinical.columns:
            if all(w in col.lower() for w in words):
                return col
    return None


def ihc_groups(clinical):
    """HR+/HER2-, HER2+ or triple-negative from ER, PR and HER2 status (IHC, with FISH for HER2)."""
    cols = {
        "er": _pick(clinical, "breast_carcinoma_estrogen_receptor_status", "er_status"),
        "pr": _pick(clinical, "breast_carcinoma_progesterone_receptor_status", "pr_status"),
        "her2_ihc": _pick(clinical, "her2_neu_immunohistochemistry_receptor_status"),
        "her2_fish": _pick(clinical, "her2_neu_in_situ_hybrid_outcome", "her2_neu_in_situ"),
        "er_2012": _pick(clinical, "er_status_nature2012"),
        "pr_2012": _pick(clinical, "pr_status_nature2012"),
        "her2_2012": _pick(clinical, "her2_final_status_nature2012"),
    }
    print("Clinical columns used:", {k: v for k, v in cols.items() if v})
    if not (cols["er"] or cols["er_2012"]) or not (cols["her2_ihc"] or cols["her2_2012"]):
        raise KeyError("ER or HER2 status columns not found in the clinical matrix. Receptor-related "
                       "columns: " + ", ".join(c for c in clinical.columns
                                                if re.search(r"receptor|her2|er_status|pr_status", c, re.I)))

    def get(row, key, fallback):
        v = _status(row[cols[key]]) if cols[key] else None
        if v is None and cols[fallback]:
            v = _status(row[cols[fallback]])
        return v

    groups = {}
    for sample, row in clinical.iterrows():
        er, pr = get(row, "er", "er_2012"), get(row, "pr", "pr_2012")
        ihc = _status(row[cols["her2_ihc"]]) if cols["her2_ihc"] else None
        fish = _status(row[cols["her2_fish"]]) if cols["her2_fish"] else None
        if ihc == 1 or fish == 1:
            her2 = 1
        elif (ihc == 0 and fish != 1) or (fish == 0 and ihc != 1):
            her2 = 0
        else:
            her2 = _status(row[cols["her2_2012"]]) if cols["her2_2012"] else None

        if her2 == 1:
            groups[sample] = "HER2+"
        elif her2 == 0 and (er == 1 or pr == 1):
            groups[sample] = "HR+/HER2-"
        elif her2 == 0 and er == 0 and pr == 0:
            groups[sample] = "Triple-negative"
    return pd.Series(groups, name="ihc_group")


def load_ihc_task(data_dir=None, clinical_path=None):
    data_dir = data_dir or PROJECT_ROOT / "data" / "processed"
    clinical_path = clinical_path or PROJECT_ROOT / "data" / "raw" / "BRCA_clinicalMatrix"
    clinical = pd.read_csv(clinical_path, sep="\t", index_col=0, low_memory=False)
    groups = ihc_groups(clinical)
    task = {}
    for s in SPLITS:
        X = pd.read_parquet(data_dir / f"X_{s}_scaled.parquet")
        y = pd.read_csv(data_dir / f"y_{s}.csv")
        g = groups.reindex(X.index)
        keep = g.notna().to_numpy()
        task[s] = {"keep": keep, "X": X.to_numpy(dtype=np.float32)[keep],
                   "pam50": y["subtype"].to_numpy()[keep], "ihc": g.to_numpy()[keep],
                   "genes": X.columns.tolist()}
    return task


def evaluate_representation(name, Z_train, Z_val, Z_test, task, condition="-"):
    """Score any representation (all rows of each split, in X_*_scaled order) on the IHC task."""
    Zs = [np.asarray(Z)[task[s]["keep"]] for Z, s in zip([Z_train, Z_val, Z_test], SPLITS)]
    y = [task[s]["ihc"] for s in SPLITS]
    model, C, vf1 = tune_logistic(Zs[0], y[0], Zs[1], y[1], IHC_GROUPS, name)
    return score_row(name, condition, Zs[0].shape[1], y[2], model.predict(Zs[2]), IHC_GROUPS, C, vf1,
                     ref_pred=pam50_label_predictions(task), ref_name="PAM50 label only",
                     focus="HER2+")


def pam50_onehot(task):
    return [np.stack([(task[s]["pam50"] == c).astype(float) for c in SUBTYPES], axis=1)
            for s in SPLITS]


def pam50_label_predictions(task):
    """Test predictions of the IHC group from the PAM50 label alone (the reference row)."""
    onehot, y = pam50_onehot(task), [task[s]["ihc"] for s in SPLITS]
    model, _, _ = tune_logistic(onehot[0], y[0], onehot[1], y[1], IHC_GROUPS, "PAM50 label")
    return model.predict(onehot[2])


def run_ihc(data_dir, out_dir, clinical_path):
    print("\n=== 3. Clinical (IHC) subtypes ===")
    if not clinical_path.exists():
        print(f"{clinical_path} not found: skipping part 3 (run preprocess_tcga.py first).")
        return None
    task = load_ihc_task(data_dir, clinical_path)

    counts = pd.DataFrame({s: pd.Series(task[s]["ihc"]).value_counts() for s in SPLITS}).fillna(0).astype(int)
    counts = counts.reindex(IHC_GROUPS).fillna(0).astype(int)
    print("Tumors with a determinable IHC group:\n" + counts.to_string())
    counts.to_csv(out_dir / "ihc_group_counts.csv")
    crosstab = pd.crosstab(pd.Series(np.concatenate([task[s]["pam50"] for s in SPLITS]), name="PAM50"),
                           pd.Series(np.concatenate([task[s]["ihc"] for s in SPLITS]), name="IHC group"))
    crosstab.to_csv(out_dir / "ihc_vs_pam50_crosstab.csv")
    print(crosstab.to_string())

    rows = []
    # PAM50 label alone (one-hot) as the predictor
    onehot = pam50_onehot(task)
    y = [task[s]["ihc"] for s in SPLITS]
    model, C, vf1 = tune_logistic(onehot[0], y[0], onehot[1], y[1], IHC_GROUPS, "PAM50 label")
    ref_pred = model.predict(onehot[2])
    rows.append(score_row("PAM50 label only", "-", len(SUBTYPES), y[2], ref_pred, IHC_GROUPS, C, vf1))
    cmp = {"ref_pred": ref_pred, "ref_name": "PAM50 label only", "focus": "HER2+"}

    genes = task["train"]["genes"]
    pam50_cols = set(find_genes(genes, PAM50_GENES).values())
    keep = np.array([g not in pam50_cols for g in genes])
    for condition, mask in [("all genes", np.ones_like(keep)), ("without PAM50 genes", keep)]:
        X = [task[s]["X"][:, mask] for s in SPLITS]
        model, C, vf1 = tune_logistic(X[0], y[0], X[1], y[1], IHC_GROUPS, f"LR, {condition}")
        rows.append(score_row("Logistic regression", condition, X[0].shape[1], y[2], model.predict(X[2]),
                              IHC_GROUPS, C, vf1, **cmp))
        pca = PCA(n_components=PCA_DIM, random_state=0).fit(X[0])
        Z = [pca.transform(x) for x in X]
        model, C, vf1 = tune_logistic(Z[0], y[0], Z[1], y[1], IHC_GROUPS, f"PCA, {condition}")
        rows.append(score_row(f"PCA ({PCA_DIM}) + logistic regression", condition, PCA_DIM, y[2],
                              model.predict(Z[2]), IHC_GROUPS, C, vf1, **cmp))

    # Receptor genes only: the mRNA of the genes whose proteins IHC stains (plus GRB7, on the ERBB2 amplicon)
    receptor = find_genes(genes, {"ESR1": [], "PGR": [], "ERBB2": [], "GRB7": []})
    print("Receptor genes found:", ", ".join(receptor) or "none")
    if receptor:
        ridx = [genes.index(c) for c in receptor.values()]
        R = [task[s]["X"][:, ridx] for s in SPLITS]
        model, C, vf1 = tune_logistic(R[0], y[0], R[1], y[1], IHC_GROUPS, "receptor genes")
        rows.append(score_row("Receptor genes only", "+".join(receptor), len(ridx), y[2],
                              model.predict(R[2]), IHC_GROUPS, C, vf1, **cmp))
        RP = [np.hstack([r, o]) for r, o in zip(R, onehot)]
        model, C, vf1 = tune_logistic(RP[0], y[0], RP[1], y[1], IHC_GROUPS, "PAM50 + receptor genes")
        rows.append(score_row("PAM50 label + receptor genes", "+".join(receptor), RP[0].shape[1], y[2],
                              model.predict(RP[2]), IHC_GROUPS, C, vf1, **cmp))

    # PAM50 label + all genes (the label adds what PAM50 knows; the genes add what it discards)
    XP = [np.hstack([task[s]["X"], o]) for s, o in zip(SPLITS, onehot)]
    model, C, vf1 = tune_logistic(XP[0], y[0], XP[1], y[1], IHC_GROUPS, "PAM50 + all genes")
    rows.append(score_row("PAM50 label + logistic regression", "all genes", XP[0].shape[1], y[2],
                          model.predict(XP[2]), IHC_GROUPS, C, vf1, **cmp))

    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "ihc_results.csv", index=False)
    print("Macro-F1 with 95% bootstrap CI; delta = paired bootstrap difference vs the PAM50 label"
          " (HER2+ recall difference CI in ihc_results.csv)")
    print_table(table, IHC_GROUPS)
    return table


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "processed")
    parser.add_argument("--clinical", type=Path,
                        default=PROJECT_ROOT / "data" / "raw" / "BRCA_clinicalMatrix")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results" / "beyond_pam50")
    parser.add_argument("--parts", type=int, nargs="+", default=[1, 2, 3], choices=[1, 2, 3])
    parser.add_argument("--no-reduced-dataset", action="store_true",
                        help="don't write data/processed_no_pam50/")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if 1 in args.parts:
        run_ablation(args.data_dir, args.out_dir, write_reduced=not args.no_reduced_dataset)
    if 2 in args.parts:
        run_proliferation(args.data_dir, args.out_dir)
    if 3 in args.parts:
        run_ihc(args.data_dir, args.out_dir, args.clinical)
    print("\nAll outputs in", args.out_dir)


if __name__ == "__main__":
    main()
