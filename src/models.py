"""Autoencoder and variational autoencoder for bulk tumor gene expression.

Data flow (G = number of input genes, default 5,000; L = latent dim, default 32):

    x (G, z-scored log2 expression)
      -> Encoder:  G -> 512 -> 128 -> L        (Linear + BatchNorm + ReLU + Dropout per hidden layer)
      -> latent z  (AE: deterministic code;  VAE: mu and log-variance, z = mu + sigma * eps)
      -> Decoder:  L -> 128 -> 512 -> G        (mirror of the encoder, linear output layer)
      -> x_hat     (reconstruction on the same z-score scale as x)

The encoder and decoder are separate modules so the encoder can later be
pretrained on a larger unlabeled cohort (e.g. TCGA pan-cancer) and its weights
loaded here. The input size G is a constructor argument, so experiments that
drop genes (e.g. the 50 PAM50 genes) or use a different gene set (e.g. METABRIC)
only change `n_genes`.
"""

import pandas as pd
import torch
from torch import nn

ACTIVATIONS = {"relu": nn.ReLU, "none": nn.Identity}


class DenseBlock(nn.Module):
    """Linear -> optional BatchNorm -> activation -> optional Dropout."""

    def __init__(self, in_dim, out_dim, batch_norm=True, activation="relu", dropout=0.0):
        super().__init__()
        self.in_dim, self.out_dim = in_dim, out_dim
        self.activation_name = activation
        self.dropout_p = dropout
        self.use_batch_norm = batch_norm
        self.linear = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim) if batch_norm else nn.Identity()
        self.act = ACTIVATIONS[activation]()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        return self.drop(self.act(self.bn(self.linear(x))))


def _hidden_stack(dims, batch_norm, dropout):
    return nn.Sequential(*[
        DenseBlock(d_in, d_out, batch_norm, "relu", dropout)
        for d_in, d_out in zip(dims[:-1], dims[1:])
    ])


class Encoder(nn.Module):
    """G -> hidden_dims -> latent. Variational encoders have a mu head and a log-variance head."""

    def __init__(self, n_genes, hidden_dims, latent_dim, dropout=0.2, batch_norm=True, variational=False):
        super().__init__()
        self.variational = variational
        self.body = _hidden_stack([n_genes, *hidden_dims], batch_norm, dropout)
        # Latent heads are plain linear layers: no BatchNorm/ReLU/Dropout, so the
        # code can take any real value (needed for a Gaussian mean / log-variance).
        self.mu = DenseBlock(hidden_dims[-1], latent_dim, batch_norm=False, activation="none")
        self.logvar = (
            DenseBlock(hidden_dims[-1], latent_dim, batch_norm=False, activation="none")
            if variational else None
        )

    def forward(self, x):
        h = self.body(x)
        mu = self.mu(h)
        if not self.variational:
            return mu, None
        # Clamp for numerical stability of exp(logvar) early in training.
        return mu, self.logvar(h).clamp(-10.0, 10.0)


class Decoder(nn.Module):
    """latent -> reversed hidden_dims -> G, with a linear output (inputs are z-scores, unbounded)."""

    def __init__(self, n_genes, hidden_dims, latent_dim, dropout=0.2, batch_norm=True):
        super().__init__()
        rev = list(reversed(hidden_dims))
        self.body = _hidden_stack([latent_dim, *rev], batch_norm, dropout)
        self.out = DenseBlock(rev[-1], n_genes, batch_norm=False, activation="none")

    def forward(self, z):
        return self.out(self.body(z))


class Autoencoder(nn.Module):
    """Deterministic autoencoder trained with mean-squared reconstruction error."""

    variational = False

    def __init__(self, n_genes, hidden_dims=(512, 128), latent_dim=32, dropout=0.2, batch_norm=True):
        super().__init__()
        self.n_genes, self.latent_dim = n_genes, latent_dim
        self.encoder = Encoder(n_genes, hidden_dims, latent_dim, dropout, batch_norm, variational=False)
        self.decoder = Decoder(n_genes, hidden_dims, latent_dim, dropout, batch_norm)

    def forward(self, x):
        z, _ = self.encoder(x)
        return {"recon": self.decoder(z), "mu": z}

    def loss(self, x, out, beta=None):
        mse = ((out["recon"] - x) ** 2).mean()
        return {"loss": mse, "recon_mse": mse.detach()}

    @torch.no_grad()
    def encode(self, x):
        """Latent code used as classifier features."""
        return self.encoder(x)[0]


class VAE(nn.Module):
    """Variational autoencoder: q(z|x) = N(mu, diag(sigma^2)), prior p(z) = N(0, I).

    Loss = reconstruction + beta * KL(q(z|x) || p(z)).
    Reconstruction is the squared error summed over genes (a Gaussian
    log-likelihood up to a constant), and KL is summed over latent dimensions;
    both are averaged over the batch. Summing over genes keeps the two terms on
    the same per-sample scale; with a per-element mean, KL would dominate the
    5,000-gene reconstruction and the latent space would collapse to the prior.
    """

    variational = True

    def __init__(self, n_genes, hidden_dims=(512, 128), latent_dim=32, dropout=0.2, batch_norm=True):
        super().__init__()
        self.n_genes, self.latent_dim = n_genes, latent_dim
        self.encoder = Encoder(n_genes, hidden_dims, latent_dim, dropout, batch_norm, variational=True)
        self.decoder = Decoder(n_genes, hidden_dims, latent_dim, dropout, batch_norm)

    @staticmethod
    def reparameterize(mu, logvar):
        # z = mu + sigma * eps keeps sampling differentiable w.r.t. mu and sigma.
        return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)

    def forward(self, x):
        mu, logvar = self.encoder(x)
        # Sample during training; use the mean at eval time (deterministic val loss and features).
        z = self.reparameterize(mu, logvar) if self.training else mu
        return {"recon": self.decoder(z), "mu": mu, "logvar": logvar}

    def loss(self, x, out, beta=1.0):
        sq_err = (out["recon"] - x) ** 2
        recon = sq_err.sum(dim=1).mean()
        mu, logvar = out["mu"], out["logvar"]
        kl = (-0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(dim=1)).mean()
        return {
            "loss": recon + beta * kl,
            "recon": recon.detach(),
            "kl": kl.detach(),
            "recon_mse": sq_err.mean().detach(),  # per-element MSE, comparable with the AE
        }

    @torch.no_grad()
    def encode(self, x):
        """Latent mean mu used as classifier features."""
        return self.encoder(x)[0]


class SupervisedVAE(VAE):
    """VAE with a classification branch on the latent mean (joint training, nothing frozen).

        x -> encoder -> mu, logvar --(z)--> decoder -> x_hat      (reconstruction branch)
                         mu ---------> dense classifier -> logits  (diagnosis branch)

    Loss = mean-per-gene squared error + beta * KL / n_genes + lambda * weighted cross-entropy.
    Dividing the VAE loss by n_genes keeps the reconstruction/KL ratio identical to `VAE`
    (recon summed over genes + beta * KL) while putting lambda on a readable scale:
    lambda = 0 trains the plain VAE, larger lambda pulls label information into the latent space.
    """

    def __init__(self, n_genes, n_classes, hidden_dims=(512, 128), latent_dim=32, dropout=0.2,
                 batch_norm=True, head_hidden=(128, 64), head_dropout=0.2):
        super().__init__(n_genes, hidden_dims, latent_dim, dropout, batch_norm)
        self.n_classes = n_classes
        dims = [latent_dim, *head_hidden]
        self.classifier = nn.Sequential(
            *[DenseBlock(a, b, batch_norm=False, activation="relu", dropout=head_dropout)
              for a, b in zip(dims[:-1], dims[1:])],
            DenseBlock(dims[-1], n_classes, batch_norm=False, activation="none"),
        )

    def forward(self, x):
        out = super().forward(x)
        out["logits"] = self.classifier(out["mu"])
        return out

    def loss(self, x, out, beta=1.0, lam=1.0, y=None, class_weight=None):
        sq_err = (out["recon"] - x) ** 2
        recon = sq_err.mean()
        mu, logvar = out["mu"], out["logvar"]
        kl = (-0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(dim=1)).mean() / self.n_genes
        ce = nn.functional.cross_entropy(out["logits"], y, weight=class_weight)
        return {
            "loss": recon + beta * kl + lam * ce,
            "recon_mse": recon.detach(),
            "kl": kl.detach(),
            "ce": ce.detach(),
        }

    @torch.no_grad()
    def predict_logits(self, x):
        return self.classifier(self.encoder(x)[0])


class LatentMLP(nn.Module):
    """One-hidden-layer classifier on frozen latent features: L -> hidden -> n_classes."""

    def __init__(self, latent_dim, n_classes, hidden=64, dropout=0.2):
        super().__init__()
        self.hidden = DenseBlock(latent_dim, hidden, batch_norm=False, activation="relu", dropout=dropout)
        self.out = DenseBlock(hidden, n_classes, batch_norm=False, activation="none")

    def forward(self, z):
        return self.out(self.hidden(z))  # logits; softmax is inside the cross-entropy loss


def build_model(model_type, n_genes, model_cfg):
    cls = {"ae": Autoencoder, "vae": VAE}[model_type]
    return cls(
        n_genes=n_genes,
        hidden_dims=tuple(model_cfg["hidden_dims"]),
        latent_dim=model_cfg["latent_dim"],
        dropout=model_cfg["dropout"],
        batch_norm=model_cfg["batch_norm"],
    )


def _block_row(part, layer, block):
    return {
        "Part": part,
        "Layer": layer,
        "Input size": block.in_dim,
        "Output size": block.out_dim,
        "BatchNorm": "yes" if block.use_batch_norm else "no",
        "Activation": "ReLU" if block.activation_name == "relu" else "linear",
        "Dropout": block.dropout_p,
        "Parameters": sum(p.numel() for p in block.parameters()),
    }


def architecture_table(model):
    """One row per layer, read from the instantiated model (not from the config)."""
    rows = []
    for i, block in enumerate(model.encoder.body, 1):
        rows.append(_block_row("Encoder", f"Hidden {i}", block))
    if model.variational:
        rows.append(_block_row("Encoder", "mu head", model.encoder.mu))
        rows.append(_block_row("Encoder", "log-variance head", model.encoder.logvar))
        rows.append({
            "Part": "Latent", "Layer": "Reparameterization z = mu + sigma*eps",
            "Input size": model.latent_dim, "Output size": model.latent_dim, "BatchNorm": "no",
            "Activation": "-", "Dropout": 0.0, "Parameters": 0,
        })
    else:
        rows.append(_block_row("Encoder", "Latent code", model.encoder.mu))
    for i, block in enumerate(model.decoder.body, 1):
        rows.append(_block_row("Decoder", f"Hidden {i}", block))
    rows.append(_block_row("Decoder", "Output", model.decoder.out))
    return pd.DataFrame(rows)


def classifier_architecture_table(mlp):
    return pd.DataFrame([
        _block_row("Classifier", "Hidden", mlp.hidden),
        _block_row("Classifier", "Output (logits)", mlp.out),
    ])
