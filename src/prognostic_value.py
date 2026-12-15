"""Does the learned latent carry survival information beyond the PAM50 label? (METABRIC)

The question the PAM50 agreement numbers cannot answer: those use PAM50 as the reference, and the model is
trained on PAM50 labels, so "agreement" is circular. Survival is an independent outcome.

For each representation we fit Cox proportional-hazards models for disease-specific survival and compare
  base:      age + PAM50 subtype (METABRIC CLAUDIN_SUBTYPE, 4 classes)
  extended:  base + the first k principal components of the representation
by a likelihood-ratio test (df = k) and by the change in cross-validated concordance index (C-index).

Representations (all computed from METABRIC expression normalized per gene, as in src.external):
  supervised VAE  mean latent of each of the 5 trained seeds (results/supervised/ckpt)
  plain VAE       lambda=0 ablation trained here with the same settings, one per seed
  PCA (TCGA)      PCA fit on the TCGA training set (the unsupervised linear baseline), same k

For the VAEs the k components are the PCs of the 32-d latent within METABRIC (no labels used). The headline
is k=5 (fixed before running); k=3 and k=10 are sensitivity checks.

Run: python -m src.prognostic_value
"""
import argparse
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from scipy.stats import chi2
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold

from src.data import load_processed, resolve
from src.external import CLASSES, load_metabric, load_supervised, normalize
from src.supervised import train_one
from src.train import get_device, load_config

KS = [3, 5, 10]
HEADLINE_K = 5
CV_REPEATS = 5
CV_FOLDS = 5


def design(clin, extra=None):
    d = pd.DataFrame({"time": clin["time"].to_numpy(), "event": clin["event"].to_numpy(),
                      "age": clin["AGE_AT_DIAGNOSIS"].to_numpy()}, index=clin.index)
    for c in CLASSES[1:]:                                   # LumA is the reference level
        d[f"pam50_{c}"] = (clin["pam50"] == c).astype(float).to_numpy()
    if extra is not None:
        for j in range(extra.shape[1]):
            d[f"rep{j}"] = extra[:, j]
    cols = [c for c in d.columns if c not in ("time", "event")]
    d[cols] = (d[cols] - d[cols].mean()) / d[cols].std()    # unit scale, so one penalty-free fit is well conditioned
    return d


def fit(d):
    return CoxPHFitter().fit(d, "time", "event")


def cv_cindex(d_base, d_ext, seed):
    """Per-fold C-index of both models on the same held-out folds (repeated stratified K-fold)."""
    out = []
    for r in range(CV_REPEATS):
        skf = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=seed * 100 + r)
        for tr, te in skf.split(d_base, d_base["event"]):
            res = []
            for d in (d_base, d_ext):
                m = fit(d.iloc[tr])
                res.append(concordance_index(d.iloc[te]["time"], -m.predict_partial_hazard(d.iloc[te]),
                                             d.iloc[te]["event"]))
            out.append(res)
    out = np.array(out)
    return out[:, 0], out[:, 1]


def evaluate(name, rep, k, clin, base_d, base_ll, base_c, seed):
    comp = PCA(k, random_state=0).fit_transform(rep) if rep.shape[1] > k else rep[:, :k]
    d = design(clin, comp)
    ll = fit(d).log_likelihood_
    lr = 2 * (ll - base_ll)
    c_base, c_ext = cv_cindex(base_d, d, seed)
    return {"representation": name, "k": k, "seed": seed, "lr_chi2": lr, "lr_df": k,
            "lr_p": float(chi2.sf(lr, k)), "cindex_base": c_base.mean(), "cindex_ext": c_ext.mean(),
            "delta_cindex": (c_ext - c_base).mean(), "delta_cindex_fold_sd": (c_ext - c_base).std()}


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metabric-dir", default="data/raw/metabric_dl/brca_metabric")
    ap.add_argument("--supervised-dir", default="results/supervised")
    ap.add_argument("--out-dir", default="results/prognostic_value")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()

    out = resolve(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    device = get_device()
    data = load_processed(cfg["data"]["processed_dir"], cfg["data"]["classes"])
    scaler = joblib.load(resolve("artifacts/tcga_brca_standard_scaler.joblib"))
    models, classes, genes = load_supervised(resolve(args.supervised_dir), device)
    assert list(genes) == list(data.genes)

    X, clin, _ = load_metabric(args.metabric_dir, list(genes))
    Z = normalize(X, "zscore", scaler, data.splits["train"].X)
    keep = clin["AGE_AT_DIAGNOSIS"].notna().to_numpy() & (clin["time"] > 0).to_numpy()
    clin, Z = clin[keep], Z[keep]
    print(f"{len(clin)} patients, {int(clin['event'].sum())} disease-specific deaths")

    base_d = design(clin)
    base = fit(base_d)
    base_ll = base.log_likelihood_
    print(f"base model (age + PAM50): log-lik {base_ll:.1f}")

    reps = []   # (name, seed, matrix)
    with torch.no_grad():
        for seed, m in zip(args.seeds, models):
            reps.append(("Supervised VAE", seed, m.encode(torch.as_tensor(Z).to(device)).cpu().numpy()))
    for seed in args.seeds:
        plain, _ = train_one(cfg, data, device, seed, 0.0, 1.0)
        plain.eval()
        with torch.no_grad():
            reps.append(("Plain VAE (lambda=0)", seed, plain.encode(torch.as_tensor(Z).to(device)).cpu().numpy()))
    pca = PCA(max(KS), random_state=0).fit(data.splits["train"].X)
    reps.append(("PCA (TCGA-fit)", 0, pca.transform(Z)))

    rows = []
    for name, seed, rep in reps:
        for k in KS:
            rows.append(evaluate(name, rep, k, clin, base_d, base_ll, None, seed))
            r = rows[-1]
            print(f"{name:<22} seed={seed} k={k:<2} LR chi2={r['lr_chi2']:6.1f} p={r['lr_p']:.3g} "
                  f"dC={r['delta_cindex']:+.4f}", flush=True)
    per = pd.DataFrame(rows)
    per.to_csv(out / "per_seed.csv", index=False)
    summ = (per.groupby(["representation", "k"])
            .agg(n_seeds=("seed", "count"), lr_chi2=("lr_chi2", "mean"), lr_p_median=("lr_p", "median"),
                 cindex_base=("cindex_base", "mean"), cindex_ext=("cindex_ext", "mean"),
                 delta_cindex=("delta_cindex", "mean"), delta_cindex_seed_sd=("delta_cindex", "std"),
                 delta_cindex_fold_sd=("delta_cindex_fold_sd", "mean")).reset_index())
    summ.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nAdded value over age + PAM50 (disease-specific survival, METABRIC)\n" + summ.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
