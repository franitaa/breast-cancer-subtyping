# breast-cancer-subtyping
Autoencoder/VAE models of breast tumor gene expression for PAM50 subtype classification. Trained on TCGA-BRCA, validated on METABRIC, with pan-cancer pretraining and benchmarks against PCA, logistic regression, an MLP and published bulk RNA-seq VAEs.

The TCGA preprocessing script is ready. It’s called preprocess_tcga.py and is on the urja-data-pipeline branch. 

From the repo folder, with your Python environment activated, run these two commands:
python -m pip install pandas numpy requests scikit-learn joblib pyarrow
python preprocess_tcga.py

The script downloads the data automatically. For the model and baselines, use the matching X_*_scaled.parquet and y_*.csv files in data/processed/. You should get 574 training, 123 validation, and 124 test samples, with 5,000 genes per sample.

