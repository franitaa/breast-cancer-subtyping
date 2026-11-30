"""Training loops for the AE / VAE and the latent-space classifiers.

Pipeline for one seed and one model type:
  1. Train the AE or VAE on the training split (labels not used), early stopping
     on validation loss; save the best checkpoint.
  2. Freeze the encoder and encode every split to its latent mean.
  3. Train two classifiers on the training latents (class-weighted):
     logistic regression (C picked on validation macro-F1) and a 1-hidden-layer MLP
     (early stopping on validation loss).
  4. Score each classifier once on the test split; save confusion matrices,
     training curves and a UMAP of the latent space.

Command line:
    python -m src.train --config configs/default.yaml            # all seeds in the config
    python -m src.train --seeds 0 --models vae --max-epochs 5    # quick check
"""

import argparse
import copy
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src import evaluate
from src.data import load_processed, resolve
from src.models import LatentMLP, architecture_table, build_model, classifier_architecture_table

MODEL_NAMES = {"ae": "Autoencoder", "vae": "VAE"}


# ------------------------------------------------------------------ setup

def load_config(path="configs/default.yaml"):
    with open(resolve(path)) as f:
        return yaml.safe_load(f)


def get_device():
    """CUDA if available, then Apple MPS, else CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    """Seed Python, NumPy and PyTorch. GPU kernels (CUDA/MPS) can still add tiny
    run-to-run differences; CPU runs are reproducible."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def make_loader(arrays, batch_size, shuffle, seed=0):
    tensors = [torch.as_tensor(a) for a in arrays]
    n = len(tensors[0])
    # BatchNorm cannot train on a batch of size 1; drop it only in that case.
    drop_last = shuffle and n % batch_size == 1
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle,
                      drop_last=drop_last, generator=generator)


# ------------------------------------------------------------------ AE / VAE

def beta_at(epoch, vae_cfg):
    """Linear KL warm-up: beta = 0 at epoch 1, reaches beta_max after `warmup_epochs`."""
    warmup = vae_cfg["warmup_epochs"]
    if warmup <= 0:
        return vae_cfg["beta_max"]
    return vae_cfg["beta_max"] * min(1.0, (epoch - 1) / warmup)


def _run_epoch(model, loader, device, beta, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals, n_seen = {}, 0
    with torch.set_grad_enabled(training):
        for (xb,) in loader:
            xb = xb.to(device)
            out = model(xb)
            losses = model.loss(xb, out, beta=beta)
            if training:
                optimizer.zero_grad()
                losses["loss"].backward()
                optimizer.step()
            for k, v in losses.items():
                totals[k] = totals.get(k, 0.0) + float(v) * len(xb)
            n_seen += len(xb)
    return {k: v / n_seen for k, v in totals.items()}


def train_representation(model_type, data, cfg, device, seed, out_dir=None, max_epochs=None):
    """Train an AE or VAE with early stopping on validation loss.

    For the VAE, early stopping only starts once the KL warm-up has finished:
    while beta is still rising the validation loss rises by construction, so
    losses from different beta values are not comparable.
    """
    set_seed(seed)
    tcfg, vcfg = cfg["train"], cfg["vae"]
    model = build_model(model_type, data.n_genes, cfg["model"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=tcfg["learning_rate"],
                                 weight_decay=tcfg["weight_decay"])
    train_loader = make_loader([data.splits["train"].X], tcfg["batch_size"], shuffle=True, seed=seed)
    val_loader = make_loader([data.splits["val"].X], tcfg["batch_size"], shuffle=False)

    max_epochs = max_epochs or tcfg["max_epochs"]
    es_start = vcfg["warmup_epochs"] + 1 if model.variational else 1
    best_loss, best_epoch, best_state, waited = float("inf"), None, None, 0
    history = []

    for epoch in range(1, max_epochs + 1):
        beta = beta_at(epoch, vcfg) if model.variational else None
        tr = _run_epoch(model, train_loader, device, beta, optimizer)
        va = _run_epoch(model, val_loader, device, beta)
        row = {"epoch": epoch, "beta": beta}
        row.update({f"train_{k}": v for k, v in tr.items()})
        row.update({f"val_{k}": v for k, v in va.items()})
        history.append(row)

        if epoch >= es_start:
            if va["loss"] < best_loss - tcfg["min_delta"]:
                best_loss, best_epoch, waited = va["loss"], epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                waited += 1
                if waited >= tcfg["patience"]:
                    break

    if best_state is None:  # run ended before early stopping could start (e.g. a short smoke test)
        best_epoch, best_state = epoch, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    history = pd.DataFrame(history)

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": best_state,
            "model_type": model_type,
            "n_genes": data.n_genes,
            "genes": data.genes,
            "classes": data.classes,
            "config": cfg,
            "seed": seed,
            "best_epoch": best_epoch,
        }, out_dir / "best.pt")
        history.to_csv(out_dir / "history.csv", index=False)
    return model, history, best_epoch


def load_checkpoint(path, device=None):
    ckpt = torch.load(path, map_location=device or "cpu", weights_only=False)
    model = build_model(ckpt["model_type"], ckpt["n_genes"], ckpt["config"]["model"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device or "cpu").eval(), ckpt


@torch.no_grad()
def encode(model, X, device, batch_size=256):
    """Latent means for every row of X with the encoder frozen (eval mode, no gradients)."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return np.concatenate([
        model.encode(xb.to(device)).cpu().numpy()
        for (xb,) in make_loader([X], batch_size, shuffle=False)
    ])


@torch.no_grad()
def reconstruction_mse(model, X, device):
    model.eval()
    xt = torch.as_tensor(X).to(device)
    return float(((model(xt)["recon"] - xt) ** 2).mean())


# ------------------------------------------------------------------ classifiers

def class_weights(y, n_classes):
    """Balanced weights n / (k * count_c), the same formula as sklearn's class_weight='balanced'."""
    counts = np.bincount(y, minlength=n_classes)
    return len(y) / (n_classes * np.maximum(counts, 1))


def fit_logreg(Z_tr, y_tr, Z_va, y_va, C_grid, seed):
    """Standardize latents (fit on train) + class-balanced logistic regression; C picked on val macro-F1."""
    best = None
    for C in C_grid:
        clf = make_pipeline(StandardScaler(), LogisticRegression(
            C=C, class_weight="balanced", max_iter=5000, random_state=seed))
        clf.fit(Z_tr, y_tr)
        f1 = f1_score(y_va, clf.predict(Z_va), average="macro")
        if best is None or f1 > best[0]:
            best = (f1, C, clf)
    return best[2], {"C": best[1], "val_macro_f1": best[0]}


def fit_mlp(Z_tr, y_tr, Z_va, y_va, n_classes, ccfg, device, seed):
    """1-hidden-layer MLP with class-weighted cross-entropy and early stopping on val loss."""
    set_seed(seed)
    scaler = StandardScaler().fit(Z_tr)
    Z_tr_s, Z_va_s = scaler.transform(Z_tr).astype(np.float32), scaler.transform(Z_va).astype(np.float32)
    model = LatentMLP(Z_tr.shape[1], n_classes, ccfg["mlp_hidden"], ccfg["mlp_dropout"]).to(device)
    weights = torch.tensor(class_weights(y_tr, n_classes), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=ccfg["mlp_learning_rate"],
                                 weight_decay=ccfg["mlp_weight_decay"])
    train_loader = make_loader([Z_tr_s, y_tr], ccfg["mlp_batch_size"], shuffle=True, seed=seed)
    Zv, yv = torch.as_tensor(Z_va_s, device=device), torch.as_tensor(y_va, device=device)

    best_loss, best_state, waited, history = float("inf"), None, 0, []
    for epoch in range(1, ccfg["mlp_max_epochs"] + 1):
        model.train()
        total = 0.0
        for zb, yb in train_loader:
            zb, yb = zb.to(device), yb.to(device)
            loss = loss_fn(model(zb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss) * len(zb)
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(Zv), yv))
        history.append({"epoch": epoch, "train_loss": total / len(Z_tr_s), "val_loss": val_loss})
        if val_loss < best_loss:
            best_loss, best_epoch, best_state, waited = val_loss, epoch, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if waited >= ccfg["mlp_patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()

    def predict(Z):
        with torch.no_grad():
            z = torch.as_tensor(scaler.transform(Z).astype(np.float32), device=device)
            return model(z).argmax(dim=1).cpu().numpy()

    info = {"best_epoch": best_epoch, "val_macro_f1": f1_score(y_va, predict(Z_va), average="macro")}
    return model, predict, pd.DataFrame(history), info


# ------------------------------------------------------------------ report tables

def training_parameters_table(cfg, model_type):
    t, v, c = cfg["train"], cfg["vae"], cfg["classifier"]
    loss = ("MSE (mean over genes)" if model_type == "ae"
            else "Sum of squared error over genes + β·KL(q(z|x) || N(0, I))")
    rows = [
        ("Model", MODEL_NAMES[model_type]),
        ("Reconstruction loss", loss),
        ("Optimizer", f"{t['optimizer'].capitalize()} (weight decay {t['weight_decay']})"),
        ("Learning rate", t["learning_rate"]),
        ("Batch size", t["batch_size"]),
        ("Max epochs", t["max_epochs"]),
        ("Early stopping", f"validation loss, patience {t['patience']}"),
    ]
    if model_type == "vae":
        rows += [("KL weight β", f"linear warm-up 0 → {v['beta_max']} over {v['warmup_epochs']} epochs"),
                 ("Early stopping starts", f"after warm-up (epoch {v['warmup_epochs'] + 1})")]
    rows += [
        ("Classifier input", "frozen encoder latent means, standardized on train"),
        ("Logistic regression", f"class_weight=balanced, C ∈ {c['logreg_C_grid']} picked on val macro-F1"),
        ("MLP classifier", f"latent → {c['mlp_hidden']} (ReLU, dropout {c['mlp_dropout']}) → classes; "
                           f"class-weighted cross-entropy, Adam lr {c['mlp_learning_rate']}, "
                           f"batch {c['mlp_batch_size']}, early stopping patience {c['mlp_patience']}"),
    ]
    return pd.DataFrame(rows, columns=["Parameter", "Value"])


# ------------------------------------------------------------------ experiment

def run_experiment(cfg, seed, data=None, device=None, results_dir=None, models=None, max_epochs=None):
    """Train each representation model for one seed and evaluate both classifiers on test.
    Returns one row per (model, classifier)."""
    data = data or load_processed(cfg["data"]["processed_dir"], cfg["data"]["classes"])
    device = device or get_device()
    results_dir = resolve(results_dir or cfg["experiment"]["results_dir"])
    models = models or cfg["experiment"]["models"]
    tr, va, te = data.splits["train"], data.splits["val"], data.splits["test"]
    rows, histories = [], {}

    for model_type in models:
        out = results_dir / f"seed_{seed}" / model_type
        model, history, best_epoch = train_representation(model_type, data, cfg, device, seed, out, max_epochs)
        histories[MODEL_NAMES[model_type]] = history
        evaluate.plot_training_curves(
            history, out / "training_curves.png", best_epoch=best_epoch,
            warmup_epochs=cfg["vae"]["warmup_epochs"] if model.variational else None)

        Z = {name: encode(model, s.X, device) for name, s in data.splits.items()}
        test_mse = reconstruction_mse(model, te.X, device)
        evaluate.plot_latent_umap(Z["train"], tr.y, Z["test"], te.y, data.classes, out / "latent_umap.png", seed)

        logreg, lr_info = fit_logreg(Z["train"], tr.y, Z["val"], va.y, cfg["classifier"]["logreg_C_grid"], seed)
        _, mlp_predict, mlp_hist, mlp_info = fit_mlp(Z["train"], tr.y, Z["val"], va.y, len(data.classes),
                                                     cfg["classifier"], device, seed)
        mlp_hist.to_csv(out / "mlp_classifier_history.csv", index=False)
        evaluate.plot_training_curves(mlp_hist, out / "mlp_classifier_curves.png", best_epoch=mlp_info["best_epoch"])

        for clf_name, predict, info in [("logreg", logreg.predict, lr_info), ("mlp", mlp_predict, mlp_info)]:
            y_pred = predict(Z["test"])
            _, cm = evaluate.plot_confusion_matrix(te.y, y_pred, data.classes, out / f"confusion_{clf_name}.png")
            metrics = evaluate.compute_metrics(te.y, y_pred, data.classes)
            row = {"model": model_type, "classifier": clf_name, "seed": seed, **metrics,
                   "val_macro_f1": info["val_macro_f1"], "test_recon_mse": test_mse, "ae_best_epoch": best_epoch}
            rows.append(row)
            with open(out / f"metrics_{clf_name}.json", "w") as f:
                json.dump({**row, "selected": {k: v for k, v in info.items() if k != "val_macro_f1"},
                           "confusion_matrix": cm.tolist(), "classes": data.classes}, f, indent=2)

    if len(histories) > 1:
        evaluate.plot_reconstruction_curves(histories, results_dir / f"seed_{seed}" / "reconstruction_curves.png")
    return rows


def run_seeds(cfg, seeds=None, **kwargs):
    """Run every seed and report mean ± std of each test metric across seeds."""
    seeds = seeds or cfg["experiment"]["seeds"]
    results_dir = resolve(kwargs.pop("results_dir", None) or cfg["experiment"]["results_dir"])
    rows = []
    for seed in seeds:
        print(f"=== seed {seed} ===")
        rows += run_experiment(cfg, seed, results_dir=results_dir, **kwargs)
    per_seed = pd.DataFrame(rows)
    summary, _, _ = evaluate.summarize_seeds(per_seed)
    results_dir.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(results_dir / "per_seed_metrics.csv", index=False)
    summary.to_csv(results_dir / "summary_mean_std.csv", index=False)
    return per_seed, summary


def save_report_tables(cfg, n_genes, n_classes, results_dir):
    """Architecture and training-parameter tables (CSV) for the report."""
    results_dir = resolve(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    tables = {}
    for model_type in cfg["experiment"]["models"]:
        tables[f"architecture_{model_type}"] = architecture_table(build_model(model_type, n_genes, cfg["model"]))
        tables[f"training_parameters_{model_type}"] = training_parameters_table(cfg, model_type)
    c = cfg["classifier"]
    tables["architecture_mlp_classifier"] = classifier_architecture_table(
        LatentMLP(cfg["model"]["latent_dim"], n_classes, c["mlp_hidden"], c["mlp_dropout"]))
    for name, table in tables.items():
        table.to_csv(results_dir / f"{name}.csv", index=False)
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--models", nargs="+", choices=["ae", "vae"])
    parser.add_argument("--max-epochs", type=int, help="override for quick checks")
    parser.add_argument("--results-dir")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device()
    print("Device:", device)
    data = load_processed(cfg["data"]["processed_dir"], cfg["data"]["classes"])
    results_dir = args.results_dir or cfg["experiment"]["results_dir"]
    for name, table in save_report_tables(cfg, data.n_genes, len(data.classes), results_dir).items():
        print(f"\n{name}\n{table.to_string(index=False)}")
    per_seed, summary = run_seeds(cfg, args.seeds, data=data, device=device, results_dir=results_dir,
                                  models=args.models, max_epochs=args.max_epochs)
    print("\nTest metrics, mean ± std over seeds\n" + summary.to_string(index=False))


if __name__ == "__main__":
    main()
