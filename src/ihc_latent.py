"""Can the supervised VAE latent recover receptor-defined (IHC) groups when the PAM50 genes are removed?

Uses the task from beyond_pam50.py (IHC group: HR+/HER2-, HER2+, Triple-negative; reference "PAM50 label only")
on data/processed_no_pam50 (the 39 PAM50 genes inside the top 5,000 removed, 4,961 inputs). The supervised VAE
is still trained on PAM50 *labels*, so it can see PAM50 information through the labels but not through the genes.
Controls on the same inputs: the plain VAE (lambda=0), PCA32 and logistic regression on the genes.

Prerequisite (fixed lambda=100, beta=1 from the main CV; no new selection on these inputs):
    python preprocess_tcga.py --exclude-pam50
    python -m src.supervised --config configs/no_pam50.yaml --seeds 0 1 2 3 4 --lam 100 --beta 1 \
        --results-dir results/supervised_no_pam50
Run: python -m src.ihc_latent
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA

from beyond_pam50 import (IHC_GROUPS, SPLITS, evaluate_representation, load_ihc_task, pam50_label_predictions,
                          pam50_onehot, score_row, tune_logistic)
from src.data import load_processed, resolve
from src.external import load_supervised
from src.supervised import train_one
from src.train import get_device, load_config


def encode(model, X, device):
    model.eval()
    with torch.no_grad():
        return model.encode(torch.as_tensor(X, dtype=torch.float32).to(device)).cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/no_pam50.yaml")
    ap.add_argument("--supervised-dir", default="results/supervised_no_pam50")
    ap.add_argument("--out-dir", default="results/ihc_latent")
    ap.add_argument("--clinical", default="data/raw/BRCA_clinicalMatrix")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()

    out = resolve(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    device = get_device()
    data = load_processed(cfg["data"]["processed_dir"], cfg["data"]["classes"])
    task = load_ihc_task(resolve(cfg["data"]["processed_dir"]), resolve(args.clinical))
    models, _, genes = load_supervised(resolve(args.supervised_dir), device)
    assert list(genes) == list(data.genes) == task["train"]["genes"], "gene order differs between runs"
    y = [task[s]["ihc"] for s in SPLITS]
    raw = [data.splits[s].X for s in ("train", "val", "test")]
    print("Tumors with an IHC group (train/val/test):", [len(v) for v in y])

    ref = pam50_label_predictions(task)
    cmp = {"ref_pred": ref, "ref_name": "PAM50 label only", "focus": "HER2+"}
    rows = []
    onehot = pam50_onehot(task)
    m, C, vf1 = tune_logistic(onehot[0], y[0], onehot[1], y[1], IHC_GROUPS, "PAM50 label")
    rows.append(score_row("PAM50 label only", "-", onehot[0].shape[1], y[2], m.predict(onehot[2]), IHC_GROUPS, C, vf1))

    X = [task[s]["X"] for s in SPLITS]
    m, C, vf1 = tune_logistic(X[0], y[0], X[1], y[1], IHC_GROUPS, "LR genes")
    rows.append(score_row("Logistic regression", "no PAM50 genes", X[0].shape[1], y[2], m.predict(X[2]),
                          IHC_GROUPS, C, vf1, **cmp))
    pca = PCA(32, random_state=0).fit(X[0])
    Z = [pca.transform(x) for x in X]
    m, C, vf1 = tune_logistic(Z[0], y[0], Z[1], y[1], IHC_GROUPS, "PCA32")
    rows.append(score_row("PCA (32) + logistic regression", "no PAM50 genes", 32, y[2], m.predict(Z[2]),
                          IHC_GROUPS, C, vf1, **cmp))

    def latent_rows(label, encoders):
        for seed, enc in encoders:
            Zs = [enc(x) for x in raw]
            r = evaluate_representation(f"{label} (seed {seed})", *Zs, task, "no PAM50 genes")
            r["representation"] = label
            r["seed"] = seed
            rows.append(r)

    latent_rows("Supervised VAE latent (32)", [(s, lambda x, m=m: encode(m, x, device))
                                               for s, m in zip(args.seeds, models)])
    plain = []
    for s in args.seeds:
        pm, _ = train_one(cfg, data, device, s, 0.0, 1.0)
        plain.append((s, lambda x, m=pm: encode(m, x, device)))
    latent_rows("Plain VAE latent (32, lambda=0)", plain)

    table = pd.DataFrame(rows)
    table.to_csv(out / "ihc_latent_per_seed.csv", index=False)
    cols = ["test_macro_f1", "test_accuracy", "recall_HER2+"]
    summ = (table.groupby("representation", sort=False)[cols].agg(["mean", "std"]).round(3))
    summ.to_csv(out / "ihc_latent_summary.csv")
    pd.set_option("display.width", 200)
    print("\nIHC-group macro-F1 on TCGA test, PAM50 genes removed from the inputs\n" + summ.to_string())


if __name__ == "__main__":
    main()
