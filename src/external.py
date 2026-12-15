"""External validation on METABRIC (Illumina HT-12 microarray) of models trained on TCGA-BRCA RNA-seq.

Questions answered
  1. Normalization: how much does platform shift matter?  The same TCGA-trained models are
     applied after three normalizations of the METABRIC genes:
        naive      TCGA training mean/scale applied to raw METABRIC log2 intensities
        zscore     per-gene z-score inside METABRIC
        quantile   per-gene quantile map of METABRIC onto the TCGA training distribution
     (zscore / quantile use the METABRIC expression matrix only, never its labels.)
  2. Agreement with a *different* typing method: METABRIC ships PAM50 (genefu, on this
     microarray) and the independent 3-gene classifier (ER/HER2/proliferation, `THREEGENE`).
     We score how well each labeling recovers the 3-gene groups.
  3. Outcome: separation of disease-specific survival (multi-group log-rank) by each labeling,
     and, inside the Luminal A / B decision, whether the TCGA-trained model separates survival
     among samples that METABRIC's PAM50 puts in the same class (and vice versa).

    python -m src.external --metabric-dir data/raw/metabric_dl/brca_metabric
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from scipy.stats import chi2
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score

import baselines
from src.data import load_processed, resolve
from src.models import SupervisedVAE
from src.train import get_device, load_config

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CLASSES = ["LumA", "LumB", "Her2", "Basal"]
# The 50 PAM50 genes (Parker et al. 2009), only used to report how many are missing from METABRIC.
PAM50_GENES = set("""ACTR3B ANLN BAG1 BCL2 BIRC5 BLVRA CCNB1 CCNE1 CDC20 CDC6 CDH3 CENPF CEP55 CXXC5 EGFR ERBB2
ESR1 EXO1 FGFR4 FOXA1 FOXC1 GPR160 GRB7 KIF2C KRT14 KRT17 KRT5 MAPT MDM2 MELK MIA MKI67 MLPH MMP11 MYBL2 MYC
NAT1 NDC80 NUF2 ORC6 PGR PHGDH PTTG1 RRM2 SFRP1 SLC39A6 TMEM45B TYMS UBE2C UBE2T""".split())

THREEGENE_MAP = {"ER+/HER2- Low Prolif": "LumA", "ER+/HER2- High Prolif": "LumB",
                 "HER2+": "Her2", "ER-/HER2-": "Basal"}


# ----------------------------------------------------------------------------- data

def load_metabric(mdir, genes):
    mdir = Path(mdir)
    patient = pd.read_csv(mdir / "data_clinical_patient.txt", sep="\t", comment="#")
    expr = pd.read_csv(mdir / "data_mrna_illumina_microarray.txt", sep="\t")
    expr = expr.drop(columns="Entrez_Gene_Id").dropna(subset=["Hugo_Symbol"])
    expr = expr.groupby("Hugo_Symbol").mean()          # a few symbols have several probes
    clin = patient.set_index("PATIENT_ID")
    clin = clin[clin["CLAUDIN_SUBTYPE"].isin(CLASSES) & clin.index.isin(expr.columns)].copy()
    clin["pam50"] = clin["CLAUDIN_SUBTYPE"]
    clin["threegene"] = clin["THREEGENE"].map(THREEGENE_MAP)
    clin["time"] = clin["OS_MONTHS"]
    clin["event"] = (clin["VITAL_STATUS"] == "Died of Disease").astype(int)  # other deaths censored
    clin = clin.dropna(subset=["time", "VITAL_STATUS"])
    X = expr[clin.index].T                              # samples x genes
    present = [g for g in genes if g in X.columns]
    print(f"METABRIC: {len(clin)} samples with a 4-class PAM50 label; "
          f"{len(present)}/{len(genes)} model genes measured")
    return X.reindex(columns=genes), clin, len(present)


def normalize(X, how, scaler, ref_z):
    """X: samples x model-genes (NaN where the gene is absent). Missing genes become 0 (= TCGA mean)."""
    v = X.to_numpy(dtype=np.float64)
    if how == "naive":
        z = (v - scaler.mean_) / scaler.scale_
    elif how == "zscore":
        z = (v - np.nanmean(v, 0)) / np.nanstd(v, 0)
    elif how == "quantile":
        z = np.full_like(v, np.nan)
        q = np.linspace(0, 1, 201)
        for j in range(v.shape[1]):
            col = v[:, j]
            ok = ~np.isnan(col)
            if ok.sum() < 10:
                continue
            ranks = (np.argsort(np.argsort(col[ok])) + 0.5) / ok.sum()
            z[ok, j] = np.interp(ranks, q, np.quantile(ref_z[:, j], q))
    else:
        raise ValueError(how)
    z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
    return z.astype(np.float32)


# ----------------------------------------------------------------------------- survival

def logrank(time, event, group):
    """Multi-group log-rank test. Returns (chi2, df, p)."""
    time, event, group = np.asarray(time), np.asarray(event), np.asarray(group)
    labels = [g for g in np.unique(group) if (group == g).sum() > 0]
    if len(labels) < 2:
        return np.nan, 0, np.nan
    O = np.zeros(len(labels)); E = np.zeros(len(labels))
    V = np.zeros((len(labels), len(labels)))
    for t in np.unique(time[event == 1]):
        at_risk = time >= t
        n = at_risk.sum()
        d = ((time == t) & (event == 1)).sum()
        n_g = np.array([(at_risk & (group == g)).sum() for g in labels])
        d_g = np.array([((time == t) & (event == 1) & (group == g)).sum() for g in labels])
        O += d_g
        E += d * n_g / n
        if n > 1:
            w = d * (n - d) / (n * n * (n - 1))
            V += w * (np.diag(n_g * n) - np.outer(n_g, n_g))
    k = len(labels) - 1
    diff = (O - E)[:k]
    stat = float(diff @ np.linalg.pinv(V[:k, :k]) @ diff)
    return stat, k, float(chi2.sf(stat, k))


def km_curve(time, event):
    ts = np.unique(time[event == 1]); surv, s = [], 1.0
    for t in ts:
        n = (time >= t).sum(); d = ((time == t) & (event == 1)).sum()
        s *= 1 - d / n; surv.append(s)
    return np.r_[0, ts], np.r_[1, surv]


# ----------------------------------------------------------------------------- models

def load_supervised(sup_dir, device):
    models = []
    for f in sorted((sup_dir / "ckpt").glob("*.pt")):
        ck = torch.load(f, map_location="cpu", weights_only=False)
        m = ck["config"]["model"]
        net = SupervisedVAE(len(ck["genes"]), len(ck["classes"]), tuple(m["hidden_dims"]), m["latent_dim"],
                            m["dropout"], m["batch_norm"])
        net.load_state_dict(ck["state_dict"])
        models.append(net.to(device).eval())
    return models, ck["classes"], ck["genes"]


@torch.no_grad()
def ensemble_predict(models, Z, device, classes):
    xt = torch.as_tensor(Z).to(device)
    probs = np.stack([torch.softmax(m.predict_logits(xt), 1).cpu().numpy() for m in models])
    per_seed = [np.array(classes)[p.argmax(1)] for p in probs]
    return np.array(classes)[probs.mean(0).argmax(1)], per_seed


def tcga_baselines(processed_dir):
    """Baselines exactly as baselines.py defines them: hyperparameters come from its own
    run_logistic / run_pca_logistic (picked on TCGA validation macro-F1), then the same
    models are refit on TCGA train and applied to METABRIC. PCA(32) restricts the dimension grid
    to the latent size. Returns {name: (predict_fn, params)}."""
    splits = baselines.load_data(resolve(processed_dir))
    Xtr, ytr, _ = splits["train"]
    out = {}
    _, _, p = baselines.run_logistic(splits)
    lr = baselines.logistic(p["C"]).fit(Xtr, ytr)
    out["LR (all genes)"] = (lr.predict, p)

    def pca_model(params):
        pca = baselines.PCA(n_components=params["n_components"], random_state=0).fit(Xtr)
        clf = baselines.logistic(params["C"]).fit(pca.transform(Xtr), ytr)
        return lambda Z: clf.predict(pca.transform(Z))

    _, _, p = baselines.run_pca_logistic(splits)
    out[f"PCA{p['n_components']} + LR"] = (pca_model(p), p)
    grid = baselines.PCA_DIM_GRID
    baselines.PCA_DIM_GRID = [32]
    try:
        _, _, p32 = baselines.run_pca_logistic(splits)
    finally:
        baselines.PCA_DIM_GRID = grid
    if p32["n_components"] != p["n_components"]:
        out["PCA32 + LR"] = (pca_model(p32), p32)
    return out


def macro_f1(ref, pred):
    return f1_score(ref, pred, labels=CLASSES, average="macro")


def boot_diff(ref, pred_a, pred_b, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(ref), len(ref))
        d.append(macro_f1(ref[i], pred_a[i]) - macro_f1(ref[i], pred_b[i]))
    return np.percentile(d, [2.5, 97.5])


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metabric-dir", default="data/raw/metabric_dl/brca_metabric")
    ap.add_argument("--supervised-dir", default="results/supervised")
    ap.add_argument("--out-dir", default="results/external")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()

    out = resolve(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    device = get_device()
    data = load_processed(cfg["data"]["processed_dir"], cfg["data"]["classes"])
    import joblib
    scaler = joblib.load(resolve("artifacts/tcga_brca_standard_scaler.joblib"))
    models, classes, genes = load_supervised(resolve(args.supervised_dir), device)
    assert list(genes) == list(data.genes), "checkpoint genes differ from the processed TCGA genes"
    print(f"Loaded {len(models)} supervised VAEs; classes {classes}")

    X, clin, n_present = load_metabric(args.metabric_dir, list(genes))
    base_models = tcga_baselines(cfg["data"]["processed_dir"])
    pca_name = next(k for k in base_models if k.startswith("PCA"))   # the dimension baselines.py selects
    ref_z = data.splits["train"].X

    # ---- missing genes: what happens to the model genes METABRIC does not measure
    assert list(X.columns) == list(genes), "METABRIC columns are not in the trained model's gene order"
    assert X.shape[1] == models[0].n_genes == data.n_genes, "METABRIC input width differs from the model's"
    missing = X.columns[X.isna().all()]
    pam_missing = sorted(set(missing) & PAM50_GENES)
    ranks = pd.read_csv(resolve("artifacts/selected_genes_top5000.csv")).set_index("gene")["variance_rank"]
    pd.DataFrame({"gene": missing, "tcga_variance_rank": ranks.reindex(missing).to_numpy(),
                  "is_pam50": [g in PAM50_GENES for g in missing]}).to_csv(out / "missing_genes.csv", index=False)
    print(f"\n{len(missing)} of {len(genes)} model genes are not measured in METABRIC "
          f"({len(pam_missing)} PAM50: {', '.join(pam_missing) or 'none'}). "
          "After normalization they are set to 0 (= the TCGA training mean) for every sample, "
          "so they carry no information; input order and width are asserted above.")
    # Sensitivity: the same zeroing applied to the TCGA test set, which has no platform shift.
    miss_idx = [list(genes).index(g) for g in missing]
    X_te = data.splits["test"].X.copy()
    X_te_zero = X_te.copy(); X_te_zero[:, miss_idx] = 0.0
    te_labels = np.array(data.classes)[data.splits["test"].y]
    sens = []
    for label, Xt in (("all genes present", X_te), ("missing genes zeroed", X_te_zero)):
        pred, _ = ensemble_predict(models, Xt, device, classes)
        row = {"TCGA test input": label, "Supervised VAE (ensemble)": macro_f1(te_labels, pred)}
        for k, (f, _) in base_models.items():
            row[k] = macro_f1(te_labels, f(Xt))
        sens.append(row)
    sens = pd.DataFrame(sens)
    sens.to_csv(out / "missing_gene_sensitivity_tcga_test.csv", index=False)
    print("TCGA test macro-F1 with and without the METABRIC-missing genes zeroed\n" + sens.round(3).to_string(index=False))

    pam, tg = clin["pam50"].to_numpy(), clin["threegene"]
    has3 = tg.notna().to_numpy()
    rows, preds_store = [], {}
    for how in ("naive", "zscore", "quantile"):
        Z = normalize(X, how, scaler, ref_z)
        ens, per_seed = ensemble_predict(models, Z, device, classes)
        methods = {"Supervised VAE (ensemble)": ens}
        methods.update({k: f(Z) for k, (f, _) in base_models.items()})
        for name, p in methods.items():
            preds_store[(how, name)] = p
            row = {"normalization": how, "method": name,
                   "f1_vs_metabric_pam50": macro_f1(pam, p),
                   "acc_vs_metabric_pam50": accuracy_score(pam, p),
                   "f1_vs_threegene": macro_f1(tg[has3].to_numpy(), p[has3]),
                   "logrank_chi2_dss": logrank(clin["time"], clin["event"], p)[0]}
            if name.startswith("Supervised"):
                row["f1_vs_pam50_seed_mean"] = np.mean([macro_f1(pam, s) for s in per_seed])
                row["f1_vs_pam50_seed_std"] = np.std([macro_f1(pam, s) for s in per_seed], ddof=1)
            rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(out / "agreement_by_normalization.csv", index=False)
    print("\nTCGA-trained models applied to METABRIC (n=%d; 3-gene reference n=%d)\n" % (len(clin), has3.sum())
          + res.round(3).to_string(index=False))

    # Choose the normalization from agreement with PAM50 *labels*? That would use METABRIC labels, so we
    # fix 'zscore' a priori (simplest cohort-level correction) and show the others as a sensitivity check.
    how = "zscore"
    p_model = preds_store[(how, "Supervised VAE (ensemble)")]
    ref_tg, ref_pam = tg[has3].to_numpy(), pam[has3]

    # -- agreement with the independent 3-gene method: METABRIC PAM50 vs the model
    lo, hi = boot_diff(ref_tg, p_model[has3], ref_pam)
    agree = pd.DataFrame([{
        "reference": "THREEGENE (independent method)",
        "f1_metabric_pam50": macro_f1(ref_tg, ref_pam),
        "f1_supervised_vae": macro_f1(ref_tg, p_model[has3]),
        "difference_model_minus_pam50": macro_f1(ref_tg, p_model[has3]) - macro_f1(ref_tg, ref_pam),
        "ci95_low": lo, "ci95_high": hi, "n": int(has3.sum())}])
    agree.to_csv(out / "vs_threegene.csv", index=False)
    print("\nAgainst the 3-gene classifier (normalization=zscore)\n" + agree.round(3).to_string(index=False))

    # -- survival: global and Luminal-pair cross-stratification
    t, e = clin["time"].to_numpy(), clin["event"].to_numpy()
    surv = []
    for name, lab in [("METABRIC PAM50", pam), ("Supervised VAE", p_model),
                      ("LR (all genes)", preds_store[(how, "LR (all genes)")]),
                      ("PCA + LR (baselines.py)", preds_store[(how, pca_name)])]:
        s, df, p = logrank(t, e, lab)
        surv.append({"labeling": name, "logrank_chi2": s, "df": df, "p": p})
    lum = np.isin(pam, ["LumA", "LumB"]) & np.isin(p_model, ["LumA", "LumB"])
    for name, split_by, within in [("model split within PAM50 LumA", p_model, "LumA"),
                                   ("model split within PAM50 LumB", p_model, "LumB")]:
        m = (pam == within) & np.isin(p_model, ["LumA", "LumB"])
        s, df, p = logrank(t[m], e[m], split_by[m]); surv.append(
            {"labeling": name, "logrank_chi2": s, "df": df, "p": p, "n": int(m.sum())})
    for within in ("LumA", "LumB"):
        m = (p_model == within) & np.isin(pam, ["LumA", "LumB"])
        s, df, p = logrank(t[m], e[m], pam[m]); surv.append(
            {"labeling": f"PAM50 split within model {within}", "logrank_chi2": s, "df": df, "p": p,
             "n": int(m.sum())})
    surv = pd.DataFrame(surv)
    surv.to_csv(out / "survival_logrank.csv", index=False)
    print("\nDisease-specific survival, log-rank (normalization=zscore)\n" + surv.round(4).to_string(index=False))

    # -- disagreement table
    ct = pd.crosstab(pd.Series(pam, name="METABRIC PAM50"), pd.Series(p_model, name="model"))
    ct.to_csv(out / "pam50_vs_model_crosstab.csv")
    print("\nMETABRIC PAM50 (rows) vs supervised VAE (columns)\n" + ct.to_string())

    # -- figures
    colors = {"LumA": "#1f77b4", "LumB": "#ff7f0e", "Her2": "#2ca02c", "Basal": "#d62728"}
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)
    for a, (title, lab) in zip(ax[:2], [("METABRIC PAM50", pam), ("Supervised VAE (TCGA-trained)", p_model)]):
        for c in CLASSES:
            m = lab == c
            x, y = km_curve(t[m], e[m]); a.step(x / 12, y, where="post", color=colors[c], label=f"{c} (n={m.sum()})")
        a.set_title(title); a.set_xlabel("Years"); a.set_xlim(0, 20); a.legend(fontsize=8)
    ax[0].set_ylabel("Disease-specific survival")
    for grp, ls, col in [("PAM50 LumA, model LumA", "-", colors["LumA"]),
                         ("PAM50 LumA, model LumB", "--", colors["LumB"]),
                         ("PAM50 LumB, model LumA", ":", colors["LumA"]),
                         ("PAM50 LumB, model LumB", "-", colors["LumB"])]:
        pa, mo = grp.split(", ")[0][-4:], grp.split(", ")[1][-4:]
        m = (pam == pa) & (p_model == mo)
        if m.sum() > 5:
            x, y = km_curve(t[m], e[m]); ax[2].step(x / 12, y, where="post", ls=ls, color=col, label=f"{grp} (n={m.sum()})")
    ax[2].set_title("Luminal samples by PAM50 x model"); ax[2].set_xlabel("Years"); ax[2].set_xlim(0, 20)
    ax[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "survival_km.png", dpi=150); plt.close(fig)

    json.dump({"n_samples": int(len(clin)), "genes_measured": n_present, "genes_model": len(genes),
               "normalization_for_headline": how}, open(out / "run_info.json", "w"), indent=2)
    print("\nSaved to", out)


if __name__ == "__main__":
    main()
