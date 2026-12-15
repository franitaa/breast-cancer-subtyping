# breast-cancer-subtyping
Autoencoder/VAE models of breast tumor gene expression for PAM50 subtype classification. Trained on TCGA-BRCA, validated on METABRIC, with pan-cancer pretraining and benchmarks against PCA, logistic regression, an MLP and published bulk RNA-seq VAEs.

## Preprocessing

Run TCGA preprocessing from the repository folder with your Python environment activated:

```sh
python -m pip install pandas numpy requests scikit-learn joblib pyarrow
# Original 5,000-gene mode
python preprocess_tcga.py
```

The script downloads raw data automatically when needed. The default keeps the original 5,000 genes selected by training-set variance and writes to `data/processed/` and `artifacts/`.

The proliferation mode uses the 11-gene signature reported by Nielsen et al. (2010), supplementary Table M1: BIRC5, CCNB1, CDC20, CEP55, MKI67, NDC80, NUF2, PTTG1, RRM2, TYMS, and UBE2C. CDCA1 is recognized as an alias for NUF2.

To keep 5,000 features while retaining as much of the original variance-ranked selection as possible, this mode adds four signature genes and replaces the four lowest-ranked genes outside the protected signature. These removed genes are selected by variance rank; they are not necessarily biologically unimportant. MELK is not part of the signature and is not explicitly removed; it remains in the current TCGA-BRCA selection. The added genes are part of the expression signature used to define PAM50 labels, so this is an ablation experiment:

```sh
python preprocess_tcga.py --proliferation
```

It writes to `data/processed_proliferation/` and `artifacts_proliferation/`.

The PAM50-excluded mode starts with the original 5,000 selected genes and removes every matching PAM50 gene without replacement. This tests whether subtype information can still be recovered without direct access to those genes:

```sh
python preprocess_tcga.py --exclude-pam50
```

It writes to `data/processed_no_pam50/` and `artifacts_no_pam50/`. The verified 50-gene panel is based on Parker et al., [“Supervised risk predictor of breast cancer based on intrinsic subtypes”](https://doi.org/10.1200/JCO.2008.18.1370). The symbol matching accounts for CDCA1 as an alias of [NUF2](https://mygene.info/v3/query?q=CDCA1&fields=symbol%2Cprev_symbol&species=human), KNTC2 as an alias of [NDC80](https://mygene.info/v3/query?q=KNTC2&fields=symbol%2Cprev_symbol&species=human), and current symbol [ORC6](https://mygene.info/v3/query?q=ORC6L&fields=symbol%2Cprev_symbol&species=human) matching the PAM50 panel's older ORC6L symbol. The expected overlap with the original top 5,000 is 39 genes, leaving 4,961 features.

All modes use the same patient splits and fit scaling on training data only. For models and baselines, use the matching `X_*_scaled.parquet` and `y_*.csv` files in the corresponding processed-data folder. The original mode produces 574 training, 123 validation, and 124 test samples.

`check_gene_artifacts.py` flags mitochondrial, ribosomal, and histone genes for review; those categories alone do not establish that the genes are technical artifacts.

## Pan-cancer data preparation for unsupervised pretraining

Run the pretraining data preparation after the pan-cancer expression and phenotype files are available in `data/raw/pancancer/`:

```sh
python preprocess_pancancer.py
```

The script uses the UCSC Xena TCGA Pan-Cancer Atlas batch-adjusted IlluminaHiSeq matrix, `EB++AdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena`. Xena documents the values as batch-effects-normalized mRNA with units `log2(norm_value+1)` and column normalization enabled. The script does not apply another log transform; it selects the original 5,000 BRCA features (resolving five numeric Entrez IDs while retaining the original feature names/order), excludes all BRCA patients, imputes missing values with per-gene means over the eligible cohort, and fits a separate `StandardScaler` on those samples. Imputation and scaling parameters are calculated in float64; the saved expression matrix is float32.

In the current reference dataset, mean imputation replaced 311,788 values across 1,120 genes, about 0.72% of the 8,604 × 5,000 matrix. The script warns if the eligible sample count differs from 8,604 and validates output dimensions using the actual eligible sample count and 5,000 features.

The matrix is saved to `data/processed_pancancer/X_pretrain_scaled.parquet`, with aligned phenotype rows in `sample_metadata.csv`. Gene mappings, scaling parameters, the fitted scaler, and the preprocessing record are saved under `artifacts_pancancer/`. Keep this pan-cancer scaler separate from the existing BRCA scaler. Any future BRCA fine-tuning must use the existing BRCA scaler; the transferred encoder will therefore encounter a different standardized input distribution. Future fine-tuning should keep the encoder trainable.

This script prepares data only: pretraining and fine-tuning have not been implemented. The batch-adjusted Pan-Cancer Atlas matrix is not numerically interchangeable with the original TCGA-BRCA HiSeqV2 input. Its batch correction and normalization may affect cross-cohort distributions and biological variation, and upstream batch adjustment may limit claims of complete statistical independence despite zero direct patient overlap. Mean imputation retains samples and features but can shrink variation for genes with missing values. Use the recorded source, imputation details, and scaler when interpreting or applying these inputs.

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

## Baselines

```
python baselines.py        # logistic regression, PCA + logistic regression, MLP -> results/baselines/
```

Every logistic regression picks its regularization strength by 5-fold cross-validation on train + validation. The supervised VAE and METABRIC scripts below score their baselines by calling the functions in `baselines.py`, so all comparisons use the same models.

## Supervised VAE and METABRIC validation

`SupervisedVAE` (in `src/models.py`) adds a dense classification head on the latent mean and trains everything end to end with `reconstruction + beta*KL/n_genes + lambda*cross-entropy`; nothing is frozen, and `lambda=0` is the plain-VAE ablation.

```
python -m src.supervised --seeds 0 1 2 3 4     # CV over (lambda, beta), 5 seeds, comparison with baselines -> results/supervised/
python -m src.external                         # apply the trained models to METABRIC -> results/external/
```

`src.supervised` chooses lambda and beta by 5-fold CV on train + validation (test untouched) and logs each loss term and its gradient on the encoder. Add `--lam 100 --beta 1` to skip the CV and use fixed values.

METABRIC (Illumina microarray) is an external check and is not downloaded automatically. Download `https://datahub.assets.cbioportal.org/brca_metabric.tar.gz` and extract it under `data/raw/metabric_dl/` so that `data/raw/metabric_dl/brca_metabric/data_mrna_illumina_microarray.txt` exists. 689 of the 5,000 model genes are not measured; they are set to 0 (the TCGA training mean) after normalization. Expression is z-scored per gene within METABRIC (the headline setting; naive TCGA scaling and quantile mapping are also reported, and naive scaling fails).

## Does the model add value beyond PAM50?

```
python beyond_pam50.py                                   # PAM50 ablation, proliferation score, IHC groups -> results/beyond_pam50/
python preprocess_tcga.py --exclude-pam50                # inputs without the 39 PAM50 genes in the top 5,000
python -m src.supervised --config configs/no_pam50.yaml --seeds 0 1 2 3 4 --lam 100 --beta 1 \
    --results-dir results/supervised_no_pam50
python -m src.ihc_latent                                 # IHC groups from latents trained without PAM50 genes
python -m src.prognostic_value                           # METABRIC survival: age + PAM50 vs the same plus latent components
```

`src.prognostic_value` needs `results/supervised/` and the METABRIC files above. It requires `lifelines` (in `requirements.txt`).

Summary of the current results (see the PR descriptions for the tables and caveats):
- The supervised signal helps the latent (TCGA test macro-F1 0.82 to 0.885), but the model is not significantly different from logistic regression or PCA, and on METABRIC logistic regression agrees better with PAM50.
- Against an independent 3-gene classifier, the model is worse than the PAM50 labels.
- Expression carries survival and receptor information beyond the PAM50 label, but PCA and the plain VAE capture as much of it as the supervised model.
