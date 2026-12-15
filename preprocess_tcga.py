import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# PAM50 signature genes from Parker et al. (JCO, 2009).
PAM50_GENES = {
    "ACTR3B", "ANLN", "BAG1", "BCL2", "BIRC5", "BLVRA", "CCNB1", "CCNE1",
    "CDC20", "CDC6", "NUF2", "CDH3", "CENPF", "CEP55", "CXXC5", "EGFR",
    "ERBB2", "ESR1", "EXO1", "FGFR4", "FOXA1", "FOXC1", "GPR160", "GRB7",
    "KIF2C", "NDC80", "KRT14", "KRT17", "KRT5", "MAPT", "MDM2", "MELK",
    "MIA", "MKI67", "MLPH", "MMP11", "MYBL2", "MYC", "NAT1", "ORC6L",
    "PGR", "PHGDH", "PTTG1", "RRM2", "SFRP1", "SLC39A6", "TMEM45B", "TYMS",
    "UBE2C", "UBE2T",
}
PAM50_SYMBOL_ALIASES = {
    "NUF2": "CDCA1",
    "NDC80": "KNTC2",
    "ORC6L": "ORC6",
}
PAM50_EXCLUSION_SYMBOLS = PAM50_GENES | set(PAM50_SYMBOL_ALIASES.values())

# Nielsen et al. (2010), supplementary Table M1.
PROLIFERATION_SIGNATURE = {
    "BIRC5", "CCNB1", "CDC20", "CEP55", "MKI67", "NDC80",
    "NUF2", "PTTG1", "RRM2", "TYMS", "UBE2C",
}
PROLIFERATION_GENE_ALIASES = {"CDCA1": "NUF2"}


def canonical_proliferation_gene(gene):
    return PROLIFERATION_GENE_ALIASES.get(gene, gene)


def select_proliferation_genes(ranked_genes, gene_count):
    original_genes = ranked_genes.head(gene_count).index
    selected_signature = {
        canonical_proliferation_gene(gene) for gene in original_genes
    }
    genes_added = [
        gene for gene in ("CCNB1", "CEP55", "PTTG1", "TYMS")
        if canonical_proliferation_gene(gene) not in selected_signature
    ]
    genes_removed = [
        gene for gene in reversed(original_genes)
        if canonical_proliferation_gene(gene) not in PROLIFERATION_SIGNATURE
    ][:len(genes_added)]
    selected_genes = pd.Index([
        gene for gene in original_genes if gene not in genes_removed
    ] + genes_added)

    if len(selected_genes) != gene_count:
        raise ValueError(
            f"Final gene count is {len(selected_genes)}, expected {gene_count}"
        )
    if selected_genes.nunique() != gene_count:
        raise ValueError("Final gene list contains duplicate genes.")

    selected_signature = [
        canonical_proliferation_gene(gene)
        for gene in selected_genes
        if canonical_proliferation_gene(gene) in PROLIFERATION_SIGNATURE
    ]
    missing_signature = PROLIFERATION_SIGNATURE - set(selected_signature)
    if missing_signature:
        raise ValueError(
            "Missing proliferation genes: " + ", ".join(sorted(missing_signature))
        )
    if len(selected_signature) != len(PROLIFERATION_SIGNATURE):
        raise ValueError(
            "Proliferation signature genes are duplicated after alias resolution."
        )

    for gene in genes_added:
        if gene not in ranked_genes.index:
            raise ValueError(f"Added gene not found in TCGA expression data: {gene}")

    variance_rank = pd.Series(
        range(1, len(ranked_genes) + 1),
        index=ranked_genes.index,
    )
    return (
        selected_genes,
        genes_added,
        genes_removed,
        variance_rank.loc[selected_genes].values,
    )


def main():
    parser = argparse.ArgumentParser(description="Preprocess TCGA-BRCA data.")
    gene_selection = parser.add_mutually_exclusive_group()
    gene_selection.add_argument(
        "--proliferation",
        action="store_true",
        help="Add four proliferation genes and write to proliferation output folders.",
    )
    gene_selection.add_argument(
        "--exclude-pam50",
        action="store_true",
        help="Remove PAM50 genes from the top 5,000 without replacement.",
    )
    args = parser.parse_args()

    print("Setup complete")

    PROJECT_ROOT = Path(__file__).resolve().parent
    RAW_DIR = PROJECT_ROOT / "data" / "raw"
    output_suffix = (
        "_proliferation" if args.proliferation
        else "_no_pam50" if args.exclude_pam50
        else ""
    )
    PROCESSED_DIR = PROJECT_ROOT / "data" / f"processed{output_suffix}"
    ARTIFACTS_DIR = PROJECT_ROOT / f"artifacts{output_suffix}"

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("Raw data folder:", RAW_DIR)
    print("Processed data folder:", PROCESSED_DIR)

    files = {
        "HiSeqV2.gz": (
            "https://tcga.xenahubs.net/download/"
            "TCGA.BRCA.sampleMap/HiSeqV2.gz"
        ),
        "BRCA_clinicalMatrix": (
            "https://tcga.xenahubs.net/download/"
            "TCGA.BRCA.sampleMap/BRCA_clinicalMatrix"
        ),
    }

    for filename, url in files.items():
        destination = RAW_DIR / filename

        if destination.exists() and destination.stat().st_size > 0:
            print(f"{filename} already exists")
            continue

        print(f"Downloading {filename}...")

        with requests.get(url, stream=True) as response:
            response.raise_for_status()

            with open(destination, "wb") as file:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        file.write(chunk)

        print(f"Saved to {destination}")

    for path in RAW_DIR.iterdir():
        size_mb = path.stat().st_size / (1024 ** 2)
        print(f"{path.name}: {size_mb:.2f} MB")

    expression_path = RAW_DIR / "HiSeqV2.gz"
    clinical_path = RAW_DIR / "BRCA_clinicalMatrix"

    expression = pd.read_csv(
        expression_path,
        sep="\t",
        index_col=0,
        compression="gzip"
    )

    clinical = pd.read_csv(
        clinical_path,
        sep="\t",
        low_memory=False
    )

    print("Expression shape:", expression.shape)
    print("Clinical shape:", clinical.shape)

    print("Expression preview:")
    print(expression.iloc[:5, :5])

    print("Clinical preview:")
    print(clinical.iloc[:5, :5])

    print("First expression row names:")
    print(expression.index[:5].tolist())

    print("\nFirst expression column names:")
    print(expression.columns[:5].tolist())

    print("\nClinical columns related to samples or subtypes:")
    relevant_columns = [
        column for column in clinical.columns
        if any(word in column.lower() for word in ["sample", "pam", "subtype"])
    ]

    print(relevant_columns)

    if "sample_type" in clinical.columns:
        print("Sample types:")
        print(clinical["sample_type"].value_counts(dropna=False))
    else:
        print("sample_type was not found")

    if "PAM50Call_RNAseq" in clinical.columns:
        print("PAM50 subtype counts:")
        print(clinical["PAM50Call_RNAseq"].value_counts(dropna=False))
    else:
        print("PAM50Call_RNAseq was not found")

    columns_to_view = [
        "sampleID",
        "sample_type",
        "sample_type_id",
        "PAM50Call_RNAseq"
    ]

    print(clinical[columns_to_view].head(10))

    print("\nSample-type counts:")
    print(clinical["sample_type"].value_counts(dropna=False).to_string())

    print("\nPAM50 subtype counts:")
    print(clinical["PAM50Call_RNAseq"].value_counts(dropna=False).to_string())

    # ML convention: samples are rows and genes are columns.
    expression_samples = expression.T

    # Use the clinical sample identifier as the row index.
    clinical_by_sample = clinical.set_index("sampleID")

    # Keep the expression sample order while finding shared IDs.
    common_samples = expression_samples.index[
        expression_samples.index.isin(clinical_by_sample.index)
    ]

    print("Expression samples:", expression_samples.shape[0])
    print("Clinical records:", clinical_by_sample.shape[0])
    print("Matching samples:", len(common_samples))

    print("\nFirst five matching sample IDs:")
    print(common_samples[:5].tolist())

    # Match both tables to the same samples in the same order.
    X_matched = expression_samples.loc[common_samples]
    metadata_matched = clinical_by_sample.loc[common_samples]

    # Keep the current four-class benchmark. Normal-like has only 23
    # eligible primary tumors in the reviewed cohort.
    valid_subtypes = ["LumA", "LumB", "Basal", "Her2"]

    keep_samples = (
        metadata_matched["sample_type"].eq("Primary Tumor")
        & metadata_matched["PAM50Call_RNAseq"].isin(valid_subtypes)
    )

    X = X_matched.loc[keep_samples]
    y = metadata_matched.loc[keep_samples, "PAM50Call_RNAseq"]

    print("Final samples:", X.shape[0])
    print("Genes:", X.shape[1])

    print("\nFinal subtype counts:")
    print(y.value_counts().to_string())

    patient_ids = X.index.str[:12]

    print("Number of samples:", len(X))
    print("Number of unique patients:", patient_ids.nunique())
    print("Repeated patient samples:", patient_ids.duplicated().sum())

    if patient_ids.has_duplicates:
        raise ValueError("Multiple samples per patient found. Resolve replicates before splitting.")

    # First split: 70% training and 30% temporary.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y
    )

    # Divide the temporary group equally into validation and test sets.
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )

    print("Training samples:", X_train.shape[0])
    print("Validation samples:", X_val.shape[0])
    print("Test samples:", X_test.shape[0])
    print("Total:", X_train.shape[0] + X_val.shape[0] + X_test.shape[0])

    def show_split_counts(name, labels):
        counts = labels.value_counts().reindex(valid_subtypes, fill_value=0)
        percentages = labels.value_counts(normalize=True).reindex(
            valid_subtypes,
            fill_value=0
        ) * 100

        summary = pd.DataFrame({
            "Count": counts,
            "Percentage": percentages.round(1)
        })

        print(f"\n{name}")
        print(summary)

    show_split_counts("Training set", y_train)
    show_split_counts("Validation set", y_val)
    show_split_counts("Test set", y_test)

    train_patients, val_patients, test_patients = (
        set(split.index.str[:12]) for split in (X_train, X_val, X_test)
    )
    if (train_patients & val_patients or train_patients & test_patients
            or val_patients & test_patients):
        raise ValueError("Patient overlap detected between splits.")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Project folder:", PROJECT_ROOT)
    print("Processed-data folder:", PROCESSED_DIR)

    def create_split_manifest(sample_ids, labels, split_name):
        manifest = pd.DataFrame({
            "sample_id": sample_ids,
            "patient_id": sample_ids.str[:12],
            "subtype": labels.loc[sample_ids].values,
            "split": split_name
        })

        return manifest


    train_manifest = create_split_manifest(
        X_train.index,
        y_train,
        "train"
    )

    val_manifest = create_split_manifest(
        X_val.index,
        y_val,
        "validation"
    )

    test_manifest = create_split_manifest(
        X_test.index,
        y_test,
        "test"
    )

    split_manifest = pd.concat(
        [train_manifest, val_manifest, test_manifest],
        ignore_index=True
    )

    print(split_manifest.head())

    print("\nSplit counts:")
    print(split_manifest["split"].value_counts().to_string())

    print("\nTotal samples:", len(split_manifest))
    print("Unique samples:", split_manifest["sample_id"].nunique())
    print("Unique patients:", split_manifest["patient_id"].nunique())

    manifest_path = PROCESSED_DIR / "tcga_brca_split_manifest.csv"

    split_manifest.to_csv(
        manifest_path,
        index=False
    )

    print("Saved:", manifest_path)

    manifest_check = pd.read_csv(manifest_path)

    print("Reopened shape:", manifest_check.shape)
    print(manifest_check.head())

    # Confirm that expression values are numeric.
    X_train_numeric = X_train.apply(pd.to_numeric, errors="coerce")

    print("Missing values after numeric conversion:")
    print(X_train_numeric.isna().sum().sum())

    # Calculate each gene's variance using training samples only.
    training_gene_variance = X_train_numeric.var(axis=0)

    print("Genes evaluated:", len(training_gene_variance))
    print("Genes with zero variance:", (training_gene_variance == 0).sum())

    N_GENES = 5000

    ranked_genes = training_gene_variance.sort_values(ascending=False)
    genes_added = []
    genes_removed = []
    excluded_pam50_genes = []

    if args.proliferation:
        (
            selected_genes,
            genes_added,
            genes_removed,
            variance_ranks,
        ) = select_proliferation_genes(ranked_genes, N_GENES)

        print("Genes added:", genes_added)
        print("Genes removed:", genes_removed)
    elif args.exclude_pam50:
        original_selected_genes = ranked_genes.head(N_GENES).index
        is_pam50 = original_selected_genes.isin(PAM50_EXCLUSION_SYMBOLS)
        excluded_pam50_genes = original_selected_genes[is_pam50].tolist()
        selected_genes = original_selected_genes[~is_pam50]
        variance_ranks = np.arange(1, len(original_selected_genes) + 1)[
            ~is_pam50
        ]

        print("PAM50 genes removed:", len(excluded_pam50_genes))
        print("Removed PAM50 genes:", excluded_pam50_genes)
        if len(excluded_pam50_genes) != 39:
            print(
                "WARNING: expected to remove 39 PAM50 genes, "
                f"but removed {len(excluded_pam50_genes)}."
            )
    else:
        selected_genes = ranked_genes.head(N_GENES).index
        variance_ranks = range(1, len(selected_genes) + 1)

    print("Number of selected genes:", len(selected_genes))
    print("First 10 selected genes:")
    print(selected_genes[:10].tolist())

    X_train_selected = X_train.loc[:, selected_genes].copy()
    X_val_selected = X_val.loc[:, selected_genes].copy()
    X_test_selected = X_test.loc[:, selected_genes].copy()

    print("Training shape:", X_train_selected.shape)
    print("Validation shape:", X_val_selected.shape)
    print("Test shape:", X_test_selected.shape)

    print(
        "Same gene order in all splits:",
        X_train_selected.columns.equals(X_val_selected.columns)
        and X_train_selected.columns.equals(X_test_selected.columns)
    )

    selected_genes_df = pd.DataFrame({
        "gene": selected_genes,
        "training_variance": training_gene_variance.loc[selected_genes].values,
        "variance_rank": variance_ranks
    })

    selected_genes_path = ARTIFACTS_DIR / "selected_genes_top5000.csv"

    def gene_display_label(gene_id):
        if gene_id.startswith("?|"):
            entrez_id = gene_id.split("|", 1)[1]
            return f"Entrez ID {entrez_id} (no symbol in source)"
        return gene_id

    selected_genes_df["display_label"] = selected_genes_df["gene"].map(
        gene_display_label
    )
    selected_genes_df.to_csv(selected_genes_path, index=False)

    print("Saved:", selected_genes_path)
    print(selected_genes_df.head())

    scaler = StandardScaler()

    X_train_scaled_array = scaler.fit_transform(X_train_selected)
    X_val_scaled_array = scaler.transform(X_val_selected)
    X_test_scaled_array = scaler.transform(X_test_selected)

    print("Scaling complete")

    X_train_scaled = pd.DataFrame(
        X_train_scaled_array,
        index=X_train_selected.index,
        columns=selected_genes
    )

    X_val_scaled = pd.DataFrame(
        X_val_scaled_array,
        index=X_val_selected.index,
        columns=selected_genes
    )

    X_test_scaled = pd.DataFrame(
        X_test_scaled_array,
        index=X_test_selected.index,
        columns=selected_genes
    )

    print("Training shape:", X_train_scaled.shape)
    print("Validation shape:", X_val_scaled.shape)
    print("Test shape:", X_test_scaled.shape)

    print(
        "Average training-set gene mean:",
        abs(X_train_scaled.mean(axis=0)).mean()
    )

    print(
        "Average training-set gene standard deviation:",
        X_train_scaled.std(axis=0, ddof=0).mean()
    )

    print("Missing training values:", X_train_scaled.isna().sum().sum())
    print("Missing validation values:", X_val_scaled.isna().sum().sum())
    print("Missing test values:", X_test_scaled.isna().sum().sum())

    scaling_parameters = pd.DataFrame({
        "gene": selected_genes,
        "training_mean": scaler.mean_,
        "training_scale": scaler.scale_
    })

    scaling_parameters_path = (
        ARTIFACTS_DIR / "tcga_brca_scaling_parameters.csv"
    )

    scaler_path = (
        ARTIFACTS_DIR / "tcga_brca_standard_scaler.joblib"
    )

    scaling_parameters.to_csv(
        scaling_parameters_path,
        index=False
    )

    joblib.dump(scaler, scaler_path)

    print("Saved scaling parameters:", scaling_parameters_path)
    print("Saved fitted scaler:", scaler_path)

    X_train_path = PROCESSED_DIR / "X_train_scaled.parquet"
    X_val_path = PROCESSED_DIR / "X_validation_scaled.parquet"
    X_test_path = PROCESSED_DIR / "X_test_scaled.parquet"

    X_train_scaled.to_parquet(X_train_path)
    X_val_scaled.to_parquet(X_val_path)
    X_test_scaled.to_parquet(X_test_path)

    print("Saved:", X_train_path)
    print("Saved:", X_val_path)
    print("Saved:", X_test_path)

    def save_labels(labels, path):
        label_table = pd.DataFrame({
            "sample_id": labels.index,
            "subtype": labels.values
        })

        label_table.to_csv(path, index=False)


    y_train_path = PROCESSED_DIR / "y_train.csv"
    y_val_path = PROCESSED_DIR / "y_validation.csv"
    y_test_path = PROCESSED_DIR / "y_test.csv"

    save_labels(y_train, y_train_path)
    save_labels(y_val, y_val_path)
    save_labels(y_test, y_test_path)

    print("Subtype-label files saved")

    preprocessing_record = {
        "source_cohort": "TCGA-BRCA",
        "expression_dataset": "TCGA.BRCA.sampleMap/HiSeqV2",
        "clinical_dataset": "TCGA.BRCA.sampleMap/BRCA_clinicalMatrix",
        "expression_units": "log2(RSEM + 1)",
        "included_sample_type": "Primary Tumor",
        "included_subtypes": ["LumA", "LumB", "Basal", "Her2"],
        "normal_like_included": False,
        "total_eligible_samples": int(len(X)),
        "unique_patients": int(patient_ids.nunique()),
        "training_samples": int(len(X_train)),
        "validation_samples": int(len(X_val)),
        "test_samples": int(len(X_test)),
        "original_gene_count": int(X.shape[1]),
        "selected_gene_count": int(len(selected_genes)),
        "gene_selection": (
            "Top 5000 genes by training-set variance, with four added "
            "proliferation genes and four lowest-ranked genes outside the "
            "protected proliferation signature removed"
            if args.proliferation
            else (
                "Top 5000 genes by training-set variance, then remove "
                "matching PAM50 genes without replacement"
                if args.exclude_pam50
                else "Top 5000 genes by variance calculated on training set only"
            )
        ),
        "scaling": "StandardScaler fitted on training set only",
        "random_seed": 42
    }

    if args.proliferation:
        preprocessing_record["genes_added"] = genes_added
        preprocessing_record["genes_removed"] = genes_removed
    elif args.exclude_pam50:
        preprocessing_record["pam50_gene_count"] = len(PAM50_GENES)
        preprocessing_record["pam50_genes_removed"] = excluded_pam50_genes

    record_path = ARTIFACTS_DIR / "preprocessing_record.json"

    with open(record_path, "w") as file:
        json.dump(preprocessing_record, file, indent=4)

    print("Saved:", record_path)

    for split, matrix_path, label_path, expected_labels in (
        ("train", X_train_path, y_train_path, y_train),
        ("validation", X_val_path, y_val_path, y_val),
        ("test", X_test_path, y_test_path, y_test),
    ):
        matrix = pd.read_parquet(matrix_path)
        labels = pd.read_csv(label_path)
        if (matrix.index.tolist() != labels["sample_id"].tolist()
                or matrix.index.tolist() != expected_labels.index.tolist()
                or labels["subtype"].tolist() != expected_labels.tolist()):
            raise ValueError(f"{split}: expression rows and labels do not match.")
        if not matrix.columns.equals(selected_genes):
            raise ValueError(f"{split}: saved gene columns or order do not match.")
        if not np.isfinite(matrix.to_numpy()).all():
            raise ValueError(f"{split}: saved expression contains NaN or infinity.")
        print(f"Verified {split}: {matrix.shape}, aligned labels, finite values")

    X_train_check = pd.read_parquet(X_train_path)
    y_train_check = pd.read_csv(y_train_path)

    print("Reopened training matrix:", X_train_check.shape)
    print("Reopened training labels:", y_train_check.shape)

    print(
        "Sample IDs remain aligned:",
        X_train_check.index.tolist()
        == y_train_check["sample_id"].tolist()
    )

    print(
        "Number of genes:",
        X_train_check.shape[1]
    )

    print(
        "Missing expression values:",
        X_train_check.isna().sum().sum()
    )


if __name__ == "__main__":
    main()
