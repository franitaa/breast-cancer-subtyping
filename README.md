# breast-cancer-subtyping
Autoencoder/VAE models of breast tumor gene expression for PAM50 subtype classification. Trained on TCGA-BRCA, validated on METABRIC, with pan-cancer pretraining and benchmarks against PCA, logistic regression, an MLP and published bulk RNA-seq VAEs.

Run TCGA preprocessing from the repository folder with your Python environment activated:

```sh
python -m pip install pandas numpy requests scikit-learn joblib pyarrow
# Original 5,000-gene mode
python preprocess_tcga.py
```

The script downloads raw data automatically when needed. The default keeps the original 5,000 genes selected by training-set variance and writes to `data/processed/` and `artifacts/`.

The proliferation mode replaces the four lowest-ranked genes outside the specified proliferation set with four added proliferation genes. This keeps 5,000 features while retaining as much of the original variance-ranked selection as possible. The added genes are part of the expression signature used to define PAM50 labels, so this is an ablation experiment:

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

