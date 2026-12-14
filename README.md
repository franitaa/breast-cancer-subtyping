# breast-cancer-subtyping
Autoencoder/VAE models of breast tumor gene expression for PAM50 subtype classification. Trained on TCGA-BRCA, validated on METABRIC, with pan-cancer pretraining and benchmarks against PCA, logistic regression, an MLP and published bulk RNA-seq VAEs.

## Preprocessing

The TCGA preprocessing script is ready. It’s called preprocess_tcga.py. 

From the repo folder, with your Python environment activated, run these two commands:
python -m pip install pandas numpy requests scikit-learn joblib pyarrow
python preprocess_tcga.py

The script downloads the data automatically. For the model and baselines, use the matching X_*_scaled.parquet and y_*.csv files in data/processed/. You should get 574 training, 123 validation, and 124 test samples, with 5,000 genes per sample.

## Models (AE / VAE)

```
src/data.py       load the preprocessed splits (as produced, no re-splitting or re-scaling)
src/models.py     Autoencoder, VAE, latent MLP classifier, architecture table
src/train.py      training loops, early stopping, checkpoints, latent classifiers, multi-seed runner
src/evaluate.py   macro-F1, per-class recall, confusion matrix, training curves, latent UMAP
configs/default.yaml   all hyperparameters
notebooks/model_demo.ipynb   end-to-end demo (local or Colab)
```

Run everything (after `preprocess_tcga.py`):

```
python -m pip install -r requirements.txt
python -m src.train --config configs/default.yaml        # seeds 0, 1, 2 -> results/
```

Outputs go to `results/`: `summary_mean_std.csv` (test metrics, mean ± std over seeds), `per_seed_metrics.csv`, report tables (`architecture_*.csv`, `training_parameters_*.csv`) and, per seed and model, `best.pt`, `history.csv` and PNG figures.

On Colab the notebook clones this private repo using a `GITHUB_TOKEN` Colab secret.
