"""Joint (nothing frozen) supervised VAE for PAM50 subtyping, compared against PCA baselines.

Stage 1, model selection (test split never touched): 5-fold stratified cross-validation on
train + validation pooled (697 samples; validation alone has 123 and could not separate the
settings). For each (lambda, beta) in the grid, SupervisedVAE is trained end to end
(reconstruction + beta*KL + lambda*cross-entropy, early stopping on the held-out fold's joint
loss once the KL warm-up is over) and the dense head is scored on the held-out fold. The
loss terms and their gradients on the encoder are logged for every run.
Stage 2, final model: the chosen (lambda, beta), and lambda = 0 with the same beta (the same
network with no label signal, i.e. a plain VAE), are trained on the original train split with
the original validation split for early stopping, for every seed, and scored once on test.

PCA + logistic regression and logistic regression on all genes are scored with the *same
functions as baselines.py* (run_logistic / run_pca_logistic; no re-implementation), plus a
PCA(32) row at the latent size. Learned latents are also scored with baselines.evaluate_latent
(the protocol used for PCA), next to the dense head. A paired bootstrap over test samples gives
a 95% interval for the macro-F1 difference between the chosen head and each baseline.
The share of each loss term (and of its gradient on the encoder) is saved to loss_contributions.csv.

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
from sklearn.metrics import f1_score

import baselines
from sklearn.model_selection import StratifiedKFold
from src.data import ExpressionData, Split, load_processed, resolve
from src.models import SupervisedVAE
from src.train import (beta_at, class_weights, fit_logreg, get_device, load_config,
                       make_loader, set_seed)

LAMBDAS = [0.1, 1.0, 10.0, 100.0]   # lambda = 0 is run separately as the ablation
BETAS = [0.1, 1.0]
CV_FOLDS = 5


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


def loss_contributions(model, data, device, lam, beta):
    """Size of each loss term, and of its gradient on the encoder, on the training set (eval mode).

    The terms are those of SupervisedVAE.loss: recon (mean squared error), beta*KL/n_genes and
    lambda*CE. Gradient norms are taken over the encoder parameters, the part of the network all
    three terms share, so grad_ce_over_recon says how strongly the label pulls the latent space
    compared with reconstruction.
    """
    tr = data.splits["train"]
    x = torch.as_tensor(tr.X).to(device)
    y = torch.as_tensor(tr.y.astype(np.int64)).to(device)
    weight = torch.tensor(class_weights(tr.y, len(data.classes)), dtype=torch.float32, device=device)
    model.eval()
    out = model(x)
    mu, logvar = out["mu"], out["logvar"]
    terms = {
        "recon": ((out["recon"] - x) ** 2).mean(),
        "kl": beta * (-0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(dim=1)).mean() / model.n_genes,
        "ce": lam * torch.nn.functional.cross_entropy(out["logits"], y, weight=weight),
    }
    params = [p for p in model.encoder.parameters() if p.requires_grad]
    row = {f"term_{k}": float(v) for k, v in terms.items()}
    total = sum(float(v) for v in terms.values())
    for k, v in terms.items():
        row[f"share_{k}"] = float(v) / total
        if lam == 0 and k == "ce":
            row["gradnorm_ce"] = 0.0
            continue
        grads = torch.autograd.grad(v, params, retain_graph=True, allow_unused=True)
        row[f"gradnorm_{k}"] = float(torch.sqrt(sum((g ** 2).sum() for g in grads if g is not None)))
    row["grad_ce_over_recon"] = row["gradnorm_ce"] / row["gradnorm_recon"]
    return row


def evaluate_model(model, data, device, cfg, seed, lam, beta):
    n = len(data.classes)
    names = np.array(data.classes)
    Z, pred = {}, {}
    for name, s in data.splits.items():
        Z[name], logits = forward_all(model, s.X, device)
        pred[name] = logits.argmax(1)
    tr, va, te = (data.splits[k] for k in ("train", "val", "test"))
    # same protocol as the earlier AE/VAE experiments (standardized latent, config C grid)
    logreg, _ = fit_logreg(Z["train"], tr.y, Z["val"], va.y, cfg["classifier"]["logreg_C_grid"], seed)
    lr_pred = {k: logreg.predict(Z[k]) for k in ("val", "test")}
    # same protocol as PCA + LR in baselines.py (raw latent, baselines.LR_C_GRID)
    base = baselines.evaluate_latent("latent", Z["train"], names[tr.y], Z["val"], names[va.y],
                                     Z["test"], names[te.y])
    row = {
        "val_f1_head": macro_f1(va.y, pred["val"], n) if lam > 0 else np.nan,
        "test_f1_head": macro_f1(te.y, pred["test"], n) if lam > 0 else np.nan,
        "val_f1_logreg": macro_f1(va.y, lr_pred["val"], n),
        "test_f1_logreg": macro_f1(te.y, lr_pred["test"], n),
        "val_f1_latent_baseline_protocol": base["val_macro_f1"],
        "test_f1_latent_baseline_protocol": base["test_macro_f1"],
        "test_recon_mse": float(((model(torch.as_tensor(te.X).to(device))["recon"].detach().cpu().numpy()
                                  - te.X) ** 2).mean()),
        **loss_contributions(model, data, device, lam, beta),
    }
    return row, {"head": pred["test"], "logreg": lr_pred["test"]}


def baseline_predictions(processed_dir, classes):
    """Baselines scored by the functions in baselines.py itself, so the protocol cannot drift.

    Returns {name: {"val_f1", "pred" (test, as class indices), "params"}}.
    PCA(32) reuses run_pca_logistic with the dimension grid restricted to 32 (the latent size).
    """
    splits = baselines.load_data(resolve(processed_dir))
    idx = {c: i for i, c in enumerate(classes)}
    yva = splits["validation"][1]

    def pack(fn):
        pv, pt, params = fn(splits)
        return {"val_f1": baselines.scores(yva, pv)["macro_f1"],
                "pred": np.array([idx[v] for v in pt]), "params": params}

    out = {"LR (all genes)": pack(baselines.run_logistic),
           "PCA (best dim) + LR": pack(baselines.run_pca_logistic)}
    grid = baselines.PCA_DIM_GRID
    baselines.PCA_DIM_GRID = [32]
    try:
        out["PCA32 + LR"] = pack(baselines.run_pca_logistic)
    finally:
        baselines.PCA_DIM_GRID = grid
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


def cv_select(cfg, data, device, out_dir, seed=0):
    """Stage 1: choose (lambda, beta) by cross-validation on train + validation."""
    tr, va = data.splits["train"], data.splits["val"]
    X, y = np.concatenate([tr.X, va.X]), np.concatenate([tr.y, va.y])
    ids = list(tr.sample_ids) + list(va.sample_ids)
    folds = list(StratifiedKFold(CV_FOLDS, shuffle=True, random_state=seed).split(X, y))
    n = len(data.classes)
    rows = []
    for lam, beta in itertools.product(LAMBDAS, BETAS):
        for k, (i_tr, i_va) in enumerate(folds):
            fold = ExpressionData(
                splits={"train": Split(X[i_tr], y[i_tr], [ids[j] for j in i_tr]),
                        "val": Split(X[i_va], y[i_va], [ids[j] for j in i_va])},
                genes=data.genes, classes=data.classes)
            model, best_epoch = train_one(cfg, fold, device, seed, lam, beta)
            _, logits = forward_all(model, fold.splits["val"].X, device)
            f1 = macro_f1(y[i_va], logits.argmax(1), n)
            rows.append({"lambda": lam, "beta": beta, "fold": k, "best_epoch": best_epoch,
                         "cv_f1_head": f1, **loss_contributions(model, fold, device, lam, beta)})
            print(f"CV lam={lam:<5} beta={beta:<4} fold={k} epoch={best_epoch:<3} f1={f1:.3f} "
                  f"ce_share={rows[-1]['share_ce']:.3f} grad_ce/recon={rows[-1]['grad_ce_over_recon']:.2f}",
                  flush=True)
    per_fold = pd.DataFrame(rows)
    per_fold.to_csv(out_dir / "cv_per_fold.csv", index=False)
    summary = per_fold.groupby(["lambda", "beta"]).agg(
        cv_f1_mean=("cv_f1_head", "mean"), cv_f1_std=("cv_f1_head", "std"),
        best_epoch=("best_epoch", "mean"), share_recon=("share_recon", "mean"), share_kl=("share_kl", "mean"),
        share_ce=("share_ce", "mean"), gradnorm_recon=("gradnorm_recon", "mean"),
        gradnorm_kl=("gradnorm_kl", "mean"), gradnorm_ce=("gradnorm_ce", "mean"),
        grad_ce_over_recon=("grad_ce_over_recon", "mean")).reset_index()
    summary.to_csv(out_dir / "cv_summary_and_loss_contributions.csv", index=False)
    print(f"\n{CV_FOLDS}-fold CV on train+validation (test untouched); shares are of the training loss\n"
          + summary.round(4).to_string(index=False))
    best = summary.loc[summary["cv_f1_mean"].idxmax()]
    return float(best["lambda"]), float(best["beta"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--results-dir", default="results/supervised")
    ap.add_argument("--max-epochs", type=int)
    ap.add_argument("--lam", type=float, help="fixed lambda (skips CV selection; use with --beta)")
    ap.add_argument("--beta", type=float, help="fixed beta (skips CV selection; use with --lam)")
    args = ap.parse_args()
    if (args.lam is None) != (args.beta is None):
        ap.error("--lam and --beta must be given together")

    cfg = load_config(args.config)
    if args.max_epochs:
        cfg["train"]["max_epochs"] = args.max_epochs
    device = get_device()
    data = load_processed(cfg["data"]["processed_dir"], cfg["data"]["classes"])
    n = len(data.classes)
    out_dir = resolve(args.results_dir)
    (out_dir / "ckpt").mkdir(parents=True, exist_ok=True)
    te = data.splits["test"]

    if args.lam is not None:
        lam, beta, how = args.lam, args.beta, "fixed on the command line (no CV)"
    else:
        lam, beta = cv_select(cfg, data, device, out_dir)
        how = f"{CV_FOLDS}-fold CV on train+val"
    print(f"\nSelection: lambda={lam}, beta={beta} ({how})")
    json.dump({"lambda": lam, "beta": beta, "seeds": args.seeds, "selection": how},
              open(out_dir / "chosen.json", "w"))

    rows, preds = [], {}
    for name, l in [("supervised", lam), ("ablation_lambda0", 0.0)]:
        for seed in args.seeds:
            model, best_epoch = train_one(cfg, data, device, seed, l, beta)
            row, p = evaluate_model(model, data, device, cfg, seed, l, beta)
            rows.append({"run": name, "lambda": l, "beta": beta, "seed": seed, "best_epoch": best_epoch, **row})
            preds[(name, seed)] = p
            if name == "supervised":
                torch.save({"state_dict": model.state_dict(), "genes": data.genes, "classes": data.classes,
                            "config": cfg, "lambda": l, "beta": beta, "seed": seed},
                           out_dir / "ckpt" / f"lam{l}_beta{beta}_seed{seed}.pt")
            print(f"{name:<17} seed={seed} epoch={best_epoch:<3} val_head={row['val_f1_head']:.3f} "
                  f"test_head={row['test_f1_head']:.3f} test_latent_baseline_protocol="
                  f"{row['test_f1_latent_baseline_protocol']:.3f}", flush=True)
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(out_dir / "final_per_seed.csv", index=False)
    # remove checkpoints from an earlier selection
    for f in (out_dir / "ckpt").glob("*.pt"):
        if not f.name.startswith(f"lam{lam}_beta{beta}_"):
            f.unlink()

    base = baseline_predictions(cfg["data"]["processed_dir"], data.classes)
    json.dump({k: v["params"] for k, v in base.items()}, open(out_dir / "baseline_params.json", "w"), indent=2)
    sup = per_seed[per_seed["run"] == "supervised"]
    abl = per_seed[per_seed["run"] == "ablation_lambda0"]
    head_preds = [preds[("supervised", s)]["head"] for s in args.seeds]
    head_f1 = [macro_f1(te.y, p, n) for p in head_preds]

    lines = []
    for name, b in base.items():
        f1 = macro_f1(te.y, b["pred"], n)
        lo, hi = paired_bootstrap(te.y, head_preds, b["pred"], n)
        lines.append({"baseline": name, "params": json.dumps(b["params"]), "val_f1": b["val_f1"], "test_f1": f1,
                      "head_minus_baseline": np.mean(head_f1) - f1, "ci95_low": lo, "ci95_high": hi})
    table = pd.DataFrame(lines)
    table.to_csv(out_dir / "vs_baselines.csv", index=False)

    ms = lambda d, c: f"{d[c].mean():.3f} ± {d[c].std():.3f}"
    print(f"\nTest macro-F1 over seeds {args.seeds} (lambda={lam}, beta={beta})")
    print(f"  Supervised VAE, dense head                         {ms(sup, 'test_f1_head')}")
    print(f"  Supervised VAE latent + LR (baselines.py protocol) {ms(sup, 'test_f1_latent_baseline_protocol')}")
    print(f"  Plain VAE (lambda=0) latent + LR (baselines.py)    {ms(abl, 'test_f1_latent_baseline_protocol')}")
    print("\nHead vs baselines scored by baselines.py (paired bootstrap over test samples)\n"
          + table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
