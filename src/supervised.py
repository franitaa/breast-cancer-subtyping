"""Joint (nothing frozen) supervised VAE for PAM50 subtyping, compared against PCA baselines.

For every (lambda, beta) in the grid and every seed:
  1. train SupervisedVAE end to end (reconstruction + beta*KL + lambda*cross-entropy);
     early stopping on the validation joint loss once the KL warm-up is over;
  2. score the dense classification head, and a logistic regression on the latent
     means (the same protocol as the earlier frozen-latent experiments), on val and test.
The (lambda, beta) pair is chosen by mean *validation* macro-F1 of the head, never by test.
lambda = 0 is the ablation: the same network with no label signal (a plain VAE).

PCA + logistic regression and logistic regression on all genes are scored on the same
splits (deterministic, so no seed spread), and a paired bootstrap over test samples gives
a 95% interval for the macro-F1 difference between the chosen model and PCA.

    python -m src.supervised --seeds 0 1 2 3 4
"""

import argparse
import copy
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from src.data import load_processed, resolve
from src.models import SupervisedVAE
from src.train import (beta_at, class_weights, fit_logreg, get_device, load_config,
                       make_loader, set_seed)

LAMBDAS = [0.0, 0.1, 1.0, 10.0]
BETAS = [0.1, 1.0]


def macro_f1(y, pred, n_classes):
    return f1_score(y, pred, labels=list(range(n_classes)), average="macro")


def build(cfg, data, device):
    m = cfg["model"]
    return SupervisedVAE(data.n_genes, len(data.classes), tuple(m["hidden_dims"]), m["latent_dim"],
                         m["dropout"], m["batch_norm"]).to(device)


def run_epoch(model, loader, device, beta, lam, weight, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals, n_seen = {}, 0
    with torch.set_grad_enabled(training):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            losses = model.loss(xb, model(xb), beta=beta, lam=lam, y=yb, class_weight=weight)
            if training:
                optimizer.zero_grad()
                losses["loss"].backward()
                optimizer.step()
            for k, v in losses.items():
                totals[k] = totals.get(k, 0.0) + float(v) * len(xb)
            n_seen += len(xb)
    return {k: v / n_seen for k, v in totals.items()}


def train_one(cfg, data, device, seed, lam, beta):
    set_seed(seed)
    t, v = cfg["train"], cfg["vae"]
    tr, va = data.splits["train"], data.splits["val"]
    model = build(cfg, data, device)
    opt = torch.optim.Adam(model.parameters(), lr=t["learning_rate"], weight_decay=t["weight_decay"])
    weight = torch.tensor(class_weights(tr.y, len(data.classes)), dtype=torch.float32, device=device)
    train_loader = make_loader([tr.X, tr.y.astype(np.int64)], t["batch_size"], shuffle=True, seed=seed)
    val_loader = make_loader([va.X, va.y.astype(np.int64)], t["batch_size"], shuffle=False)

    warmup = v["warmup_epochs"]
    best, best_state, best_epoch, waited = float("inf"), None, None, 0
    for epoch in range(1, t["max_epochs"] + 1):
        b = beta * min(1.0, (epoch - 1) / warmup) if warmup > 0 else beta
        run_epoch(model, train_loader, device, b, lam, weight, opt)
        # validation loss at the final beta so it is comparable across epochs
        val = run_epoch(model, val_loader, device, beta, lam, weight)
        if epoch > warmup:
            if val["loss"] < best - t["min_delta"]:
                best, best_epoch, waited = val["loss"], epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                waited += 1
                if waited >= t["patience"]:
                    break
    model.load_state_dict(best_state)
    return model.eval(), best_epoch


@torch.no_grad()
def forward_all(model, X, device):
    xt = torch.as_tensor(X).to(device)
    return model.encoder(xt)[0].cpu().numpy(), model.predict_logits(xt).cpu().numpy()


def evaluate_model(model, data, device, cfg, seed, lam):
    n = len(data.classes)
    Z, pred = {}, {}
    for name, s in data.splits.items():
        Z[name], logits = forward_all(model, s.X, device)
        pred[name] = logits.argmax(1)
    tr, va, te = (data.splits[k] for k in ("train", "val", "test"))
    logreg, _ = fit_logreg(Z["train"], tr.y, Z["val"], va.y, cfg["classifier"]["logreg_C_grid"], seed)
    lr_pred = {k: logreg.predict(Z[k]) for k in ("val", "test")}
    row = {
        "val_f1_head": macro_f1(va.y, pred["val"], n) if lam > 0 else np.nan,
        "test_f1_head": macro_f1(te.y, pred["test"], n) if lam > 0 else np.nan,
        "val_f1_logreg": macro_f1(va.y, lr_pred["val"], n),
        "test_f1_logreg": macro_f1(te.y, lr_pred["test"], n),
        "test_recon_mse": float(((model(torch.as_tensor(te.X).to(device))["recon"].detach().cpu().numpy()
                                  - te.X) ** 2).mean()),
    }
    return row, {"head": pred["test"], "logreg": lr_pred["test"]}


def pca_baselines(data, cfg, n_classes):
    """PCA(k) + logistic regression for several k (k and C picked on val), and LR on all genes."""
    tr, va, te = (data.splits[k] for k in ("train", "val", "test"))
    grid, out = cfg["classifier"]["logreg_C_grid"], {}

    def lr(C):
        return LogisticRegression(C=C, max_iter=5000, class_weight="balanced")

    def best_of(Ztr, Zva, Zte):
        scored = []
        for C in grid:
            m = lr(C).fit(Ztr, tr.y)
            scored.append((macro_f1(va.y, m.predict(Zva), n_classes), C, m))
        f1, C, m = max(scored, key=lambda r: r[0])
        return f1, C, m.predict(Zte)

    for k in (32, 64):
        pca = PCA(n_components=k, random_state=0).fit(tr.X)
        sc = StandardScaler().fit(pca.transform(tr.X))
        f = lambda X: sc.transform(pca.transform(X))
        val_f1, C, pred = best_of(f(tr.X), f(va.X), f(te.X))
        out[f"PCA{k} + LR"] = {"val_f1": val_f1, "C": C, "pred": pred}
    val_f1, C, pred = best_of(tr.X, va.X, te.X)
    out["LR (all genes)"] = {"val_f1": val_f1, "C": C, "pred": pred}
    return out


def paired_bootstrap(y, preds_a, pred_b, n_classes, n_boot=2000, seed=0):
    """95% CI of macro-F1(A) - macro-F1(B), resampling test samples; A is averaged over seeds."""
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        a = np.mean([macro_f1(y[idx], p[idx], n_classes) for p in preds_a])
        diffs.append(a - macro_f1(y[idx], pred_b[idx], n_classes))
    return np.percentile(diffs, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--results-dir", default="results/supervised")
    ap.add_argument("--max-epochs", type=int)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.max_epochs:
        cfg["train"]["max_epochs"] = args.max_epochs
    device = get_device()
    data = load_processed(cfg["data"]["processed_dir"], cfg["data"]["classes"])
    n = len(data.classes)
    out_dir = resolve(args.results_dir)
    (out_dir / "ckpt").mkdir(parents=True, exist_ok=True)
    te = data.splits["test"]

    rows, preds = [], {}
    for lam, beta in itertools.product(LAMBDAS, BETAS):
        for seed in args.seeds:
            model, best_epoch = train_one(cfg, data, device, seed, lam, beta)
            row, p = evaluate_model(model, data, device, cfg, seed, lam)
            rows.append({"lambda": lam, "beta": beta, "seed": seed, "best_epoch": best_epoch, **row})
            preds[(lam, beta, seed)] = p
            torch.save({"state_dict": model.state_dict(), "genes": data.genes, "classes": data.classes,
                        "config": cfg, "lambda": lam, "beta": beta, "seed": seed},
                       out_dir / "ckpt" / f"lam{lam}_beta{beta}_seed{seed}.pt")
            print(f"lam={lam:<5} beta={beta:<4} seed={seed} epoch={best_epoch:<3} "
                  f"val_head={row['val_f1_head']:.3f} test_head={row['test_f1_head']:.3f} "
                  f"test_logreg={row['test_f1_logreg']:.3f}", flush=True)

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(out_dir / "per_seed_grid.csv", index=False)
    grid = per_seed.groupby(["lambda", "beta"]).agg(
        val_f1_head=("val_f1_head", "mean"), test_f1_head=("test_f1_head", "mean"),
        test_f1_head_std=("test_f1_head", "std"), val_f1_logreg=("val_f1_logreg", "mean"),
        test_f1_logreg=("test_f1_logreg", "mean"), test_f1_logreg_std=("test_f1_logreg", "std"),
        test_recon_mse=("test_recon_mse", "mean")).reset_index()
    grid.to_csv(out_dir / "grid_summary.csv", index=False)
    print("\nGrid (mean over seeds; selection uses val columns only)\n" + grid.round(3).to_string(index=False))

    # choose by validation macro-F1 of the head (lambda > 0 only)
    sup = grid[grid["lambda"] > 0]
    chosen = sup.loc[sup["val_f1_head"].idxmax()]
    lam, beta = float(chosen["lambda"]), float(chosen["beta"])
    print(f"\nChosen on validation: lambda={lam}, beta={beta}")
    json.dump({"lambda": lam, "beta": beta, "seeds": args.seeds}, open(out_dir / "chosen.json", "w"))

    # keep only the chosen checkpoints
    for f in (out_dir / "ckpt").glob("*.pt"):
        if not f.name.startswith(f"lam{lam}_beta{beta}_"):
            f.unlink()

    base = pca_baselines(data, cfg, n)
    chosen_preds = [preds[(lam, beta, s)]["head"] for s in args.seeds]
    lines = []
    for name, b in base.items():
        f1 = macro_f1(te.y, b["pred"], n)
        lo, hi = paired_bootstrap(te.y, chosen_preds, b["pred"], n)
        lines.append({"baseline": name, "val_f1": b["val_f1"], "test_f1": f1,
                      "supervised_minus_baseline": np.mean([macro_f1(te.y, p, n) for p in chosen_preds]) - f1,
                      "ci95_low": lo, "ci95_high": hi})
    table = pd.DataFrame(lines)
    table.to_csv(out_dir / "vs_baselines.csv", index=False)

    vae0 = per_seed[(per_seed["lambda"] == 0) & (per_seed["beta"] == beta)]
    print("\nTest macro-F1 (mean ± std over seeds)")
    print(f"  SupervisedVAE head   (lambda={lam}, beta={beta}): "
          f"{per_seed[(per_seed['lambda']==lam)&(per_seed['beta']==beta)]['test_f1_head'].mean():.3f} ± "
          f"{per_seed[(per_seed['lambda']==lam)&(per_seed['beta']==beta)]['test_f1_head'].std():.3f}")
    print(f"  Plain VAE + logreg   (lambda=0, beta={beta}):        "
          f"{vae0['test_f1_logreg'].mean():.3f} ± {vae0['test_f1_logreg'].std():.3f}")
    print("\nSupervised head vs baselines (paired bootstrap over test samples)\n" + table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
