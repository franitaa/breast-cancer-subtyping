"""Load the preprocessed TCGA-BRCA splits written by preprocess_tcga.py.

The matrices are used exactly as produced: no re-splitting, no re-scaling.
Gene selection and standardization were fit on the training split only.

Extension points (not implemented yet):
- Dropping the PAM50 genes: subset `genes` / the X columns here, before the
  model is built, so `n_genes` follows automatically.
- External validation (METABRIC): add a loader that maps the second cohort onto
  the training gene list (and the training scaler) and returns a `Split`.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]

# split name used in code -> suffix used by preprocess_tcga.py
SPLIT_FILES = {"train": "train", "val": "validation", "test": "test"}


@dataclass
class Split:
    X: np.ndarray          # (n_samples, n_genes) float32
    y: np.ndarray          # (n_samples,) int class index
    sample_ids: list


@dataclass
class ExpressionData:
    splits: dict           # "train" / "val" / "test" -> Split
    genes: list
    classes: list

    @property
    def n_genes(self):
        return len(self.genes)


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def load_processed(processed_dir, classes):
    processed_dir = resolve(processed_dir)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    splits, genes = {}, None

    for name, suffix in SPLIT_FILES.items():
        x_path = processed_dir / f"X_{suffix}_scaled.parquet"
        y_path = processed_dir / f"y_{suffix}.csv"
        if not x_path.exists() or not y_path.exists():
            raise FileNotFoundError(
                f"Missing {x_path.name} or {y_path.name} in {processed_dir}. "
                "Run preprocess_tcga.py first."
            )
        X = pd.read_parquet(x_path)
        y = pd.read_csv(y_path)

        if X.index.tolist() != y["sample_id"].tolist():
            raise ValueError(f"{name}: sample IDs in X and y are not aligned")
        if genes is None:
            genes = X.columns.tolist()
        elif X.columns.tolist() != genes:
            raise ValueError(f"{name}: gene columns differ from the training split")
        unknown = set(y["subtype"]) - set(classes)
        if unknown:
            raise ValueError(f"{name}: labels {sorted(unknown)} are not in config classes {classes}")
        if X.isna().any().any():
            raise ValueError(f"{name}: expression matrix contains NaN")

        splits[name] = Split(
            X=X.to_numpy(dtype=np.float32),
            y=y["subtype"].map(class_to_idx).to_numpy(dtype=np.int64),
            sample_ids=X.index.tolist(),
        )

    overlap = set(splits["train"].sample_ids) & (set(splits["val"].sample_ids) | set(splits["test"].sample_ids))
    if overlap:
        raise ValueError(f"{len(overlap)} samples appear in train and in val/test")

    return ExpressionData(splits=splits, genes=genes, classes=list(classes))


def class_counts(data):
    return pd.DataFrame(
        {name: np.bincount(s.y, minlength=len(data.classes)) for name, s in data.splits.items()},
        index=data.classes,
    )
