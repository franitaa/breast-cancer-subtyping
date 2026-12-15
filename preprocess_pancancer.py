import json
import os
import re
import tempfile
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "pancancer"
SELECTED_GENES_PATH = PROJECT_ROOT / "artifacts" / "selected_genes_top5000.csv"
BRCA_MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "processed" / "tcga_brca_split_manifest.csv"
)
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed_pancancer"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts_pancancer"
MATRIX_BATCH_SIZE = 256
PARQUET_BATCH_SIZE = 256
REFERENCE_ELIGIBLE_SAMPLE_COUNT = 8604
FEATURE_COUNT = 5000

XENA_HISEQV2_METADATA_URL = (
    "https://legacy.xenahubs.net/download/"
    "TCGA.PANCAN.sampleMap/HiSeqV2.json"
)
XENA_HISEQV2_METADATA = {
    "cohort": "TCGA Pan-Cancer (PANCAN)",
    "dataSubType": "gene expression RNAseq",
    "normalization": "RSEM values; column normalization enabled by UCSC Xena",
    "unit": "log2(normalized_count+1)",
    "colNormalization": True,
    "description": (
        "TCGA pan-cancer gene expression by RNAseq. Values are "
        "log2(x+1) transformed RSEM values."
    ),
    "version": "2016-08-16",
}
XENA_BATCH_ADJUSTED_DATASET = (
    "EB++AdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena"
)
XENA_BATCH_ADJUSTED_METADATA_URL = (
    "https://pancanatlas.xenahubs.net/download/"
    "EB%2B%2BAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.json"
)
XENA_BATCH_ADJUSTED_METADATA = {
    "cohort": "TCGA Pan-Cancer (PANCAN)",
    "label": "Batch effects normalized mRNA data",
    "unit": "log2(norm_value+1)",
    "colNormalization": True,
    "normalization": (
        "Batch effects normalized mRNA values; UCSC Xena metadata "
        "indicates column normalization"
    ),
    "version": "2016-12-29",
}

EXPRESSION_HINTS = ("hiseqv2", "expression", "geneexp")
PHENOTYPE_HINTS = ("phenotype", "clinicalmatrix", "clinical_matrix")
BREAST_PRIMARY_DISEASE = "breast invasive carcinoma"


def find_data_file(directory, name_hints):
    supported_suffixes = (".gz", ".tsv", ".txt", ".xena")
    candidates = [
        path for path in directory.iterdir()
        if path.is_file()
        and path.name.lower().endswith(supported_suffixes)
        and any(hint in path.name.lower() for hint in name_hints)
    ]

    if not candidates:
        raise FileNotFoundError(
            f"No {name_hints[0]} file found in {directory}. "
            "Expected a .gz, .tsv, .txt, or .xena file."
        )
    if len(candidates) > 1:
        filenames = ", ".join(path.name for path in sorted(candidates))
        raise ValueError(f"Multiple candidate files found in {directory}: {filenames}")
    return candidates[0]


def read_expression_axis(expression_path):
    header = pd.read_csv(
        expression_path,
        sep="\t",
        compression="infer",
        nrows=0,
    )
    sample_ids = header.columns[1:].astype(str)

    gene_chunks = pd.read_csv(
        expression_path,
        sep="\t",
        compression="infer",
        usecols=[0],
        chunksize=50000,
    )
    gene_names = pd.concat(
        [chunk.iloc[:, 0].astype(str) for chunk in gene_chunks],
        ignore_index=True,
    )

    return header.columns[0], sample_ids, gene_names


def identify_column(columns, candidates):
    normalized = {
        re.sub(r"[^a-z0-9]", "", str(column).lower()): column
        for column in columns
    }
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    return None


def get_patient_id(sample_id):
    sample_id = str(sample_id)
    if sample_id.startswith("TCGA-") and len(sample_id) >= 12:
        return sample_id[:12]
    return sample_id


def report_expression_metadata(expression_path):
    filename = expression_path.name.lower()
    if XENA_BATCH_ADJUSTED_DATASET.lower() in filename:
        metadata = XENA_BATCH_ADJUSTED_METADATA
        dataset_name = XENA_BATCH_ADJUSTED_DATASET
        metadata_url = XENA_BATCH_ADJUSTED_METADATA_URL
    elif "hiseqv2" in filename:
        metadata = XENA_HISEQV2_METADATA
        dataset_name = "TCGA.PANCAN.sampleMap/HiSeqV2"
        metadata_url = XENA_HISEQV2_METADATA_URL
    else:
        print(
            "Expression dataset and normalization are not identified from "
            "the filename; check its UCSC Xena dataset metadata before use."
        )
        raise ValueError(
            "Refusing to build model inputs without verified expression metadata."
        )

    print("Expression dataset:", dataset_name)
    print("Official Xena metadata:", metadata_url)
    print("Cohort:", metadata["cohort"])
    print("Normalization:", metadata["normalization"])
    print("Expression unit:", metadata["unit"])
    print("Column normalization:", metadata["colNormalization"])
    if "label" in metadata:
        print("Dataset label:", metadata["label"])
    print("Dataset version:", metadata["version"])
    return dataset_name, metadata


def map_selected_genes(selected_genes, expression_gene_names):
    gene_counts = expression_gene_names.value_counts()
    mappings = []
    missing_genes = []
    ambiguous_matches = []

    for gene in selected_genes:
        entrez_match = re.fullmatch(r"\?\|(\d+)", gene)
        if entrez_match:
            entrez_id = entrez_match.group(1)
            candidates = (gene, entrez_id, f"?|{entrez_id}")
            candidate_counts = {
                candidate: int(gene_counts.get(candidate, 0))
                for candidate in set(candidates)
                if gene_counts.get(candidate, 0)
            }
            match_count = sum(candidate_counts.values())
            if match_count == 1:
                matched_name = next(iter(candidate_counts))
                mappings.append({
                    "gene": gene,
                    "expression_gene": matched_name,
                    "match_method": (
                        "exact" if matched_name == gene else "Entrez ID"
                    ),
                })
            elif match_count > 1:
                ambiguous_matches.append((gene, candidate_counts))
            else:
                missing_genes.append(gene)
        else:
            match_count = int(gene_counts.get(gene, 0))
            if match_count == 1:
                mappings.append({
                    "gene": gene,
                    "expression_gene": gene,
                    "match_method": "exact",
                })
            elif match_count > 1:
                ambiguous_matches.append((gene, {gene: match_count}))
            else:
                missing_genes.append(gene)

    gene_mapping = pd.DataFrame(
        mappings,
        columns=["gene", "expression_gene", "match_method"],
    )
    return gene_mapping, missing_genes, ambiguous_matches


def extract_selected_expression(
    expression_path,
    gene_column,
    sample_ids,
    gene_mapping,
    matrix_path,
):
    gene_to_feature = dict(
        zip(gene_mapping["expression_gene"], range(len(gene_mapping)))
    )
    if len(gene_to_feature) != len(gene_mapping):
        raise ValueError("Multiple selected genes map to the same expression row.")

    matrix = np.memmap(
        matrix_path,
        dtype=np.float64,
        mode="w+",
        shape=(len(gene_mapping), len(sample_ids)),
    )
    found = np.zeros(len(gene_mapping), dtype=bool)

    chunks = pd.read_csv(
        expression_path,
        sep="\t",
        compression="infer",
        usecols=[gene_column, *sample_ids],
        dtype={gene_column: str},
        chunksize=MATRIX_BATCH_SIZE,
    )
    ordered_columns = [gene_column, *sample_ids]

    for chunk in chunks:
        chunk = chunk.loc[:, ordered_columns]
        row_gene_names = chunk[gene_column].astype(str)
        selected_positions = np.flatnonzero(
            row_gene_names.isin(gene_to_feature).to_numpy()
        )
        for row_position in selected_positions:
            expression_gene = row_gene_names.iloc[row_position]
            feature_position = gene_to_feature[expression_gene]
            if found[feature_position]:
                raise ValueError(
                    f"Expression gene appears more than once: {expression_gene}"
                )
            matrix[feature_position, :] = chunk.iloc[
                row_position, 1:
            ].to_numpy(dtype=np.float64)
            found[feature_position] = True

    missing_rows = gene_mapping.loc[~found, "expression_gene"].tolist()
    if missing_rows:
        raise ValueError(
            "Selected expression rows were not read: " + ", ".join(missing_rows)
        )

    matrix.flush()
    print(f"Extracted selected expression rows: {found.sum()}/{len(found)}")
    return matrix


def impute_missing_gene_means(matrix):
    missing_value_count = 0
    genes_with_missing_values = 0

    for start in range(0, matrix.shape[0], 128):
        end = min(start + 128, matrix.shape[0])
        block = np.array(matrix[start:end, :], copy=True)
        if np.isinf(block).any():
            raise ValueError(
                f"Infinite source expression value found in gene rows {start}:{end}."
            )

        missing = np.isnan(block)
        missing_per_gene = missing.sum(axis=1)
        missing_value_count += int(missing_per_gene.sum())
        genes_with_missing_values += int((missing_per_gene > 0).sum())
        if not missing.any():
            continue

        observed_per_gene = (~missing).sum(axis=1)
        if (observed_per_gene == 0).any():
            rows = np.flatnonzero(observed_per_gene == 0) + start
            raise ValueError(
                "Cannot mean-impute genes with no observed values at "
                f"selected feature positions: {rows.tolist()}"
            )

        means = np.nansum(block, axis=1) / observed_per_gene
        row_indices, column_indices = np.where(missing)
        block[row_indices, column_indices] = means[row_indices]
        matrix[start:end, :] = block

    matrix.flush()
    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite values remain after gene-mean imputation.")
    return missing_value_count, genes_with_missing_values


def fit_pretraining_scaler(matrix):
    scaler = StandardScaler()
    sample_count = matrix.shape[1]
    for start in range(0, sample_count, MATRIX_BATCH_SIZE):
        end = min(start + MATRIX_BATCH_SIZE, sample_count)
        sample_batch = np.asarray(matrix[:, start:end].T)
        scaler.partial_fit(sample_batch)
    return scaler


def write_scaled_parquet(matrix, sample_ids, gene_names, scaler, path):
    batches = (
        (start, min(start + PARQUET_BATCH_SIZE, len(sample_ids)))
        for start in range(0, len(sample_ids), PARQUET_BATCH_SIZE)
    )
    first_start, first_end = next(batches)

    def make_table(start, end):
        sample_batch = np.asarray(matrix[:, start:end].T)
        scaled = scaler.transform(sample_batch).astype(np.float32)
        if not np.isfinite(scaled).all():
            raise ValueError(
                f"Non-finite scaled expression values in samples {start}:{end}."
            )
        frame = pd.DataFrame(
            scaled,
            index=pd.Index(sample_ids[start:end], name="sample_id"),
            columns=gene_names,
        )
        return pa.Table.from_pandas(frame, preserve_index=True)

    first_table = make_table(first_start, first_end)
    with pq.ParquetWriter(path, first_table.schema, compression="snappy") as writer:
        writer.write_table(first_table, row_group_size=PARQUET_BATCH_SIZE)
        for start, end in batches:
            writer.write_table(
                make_table(start, end),
                row_group_size=PARQUET_BATCH_SIZE,
            )


def verify_scaled_parquet(path, sample_ids, gene_names, matrix, scaler):
    parquet_file = pq.ParquetFile(path)
    if parquet_file.metadata.num_rows != len(sample_ids):
        raise ValueError(
            f"Saved matrix has {parquet_file.metadata.num_rows} rows, "
            f"expected {len(sample_ids)}."
        )

    expected_index = 0
    for row_group in range(parquet_file.metadata.num_row_groups):
        frame = parquet_file.read_row_group(row_group).to_pandas()
        if frame.columns.tolist() != gene_names:
            raise ValueError("Saved matrix gene names or feature order changed.")
        expected_samples = sample_ids[
            expected_index:expected_index + len(frame)
        ]
        if frame.index.tolist() != expected_samples:
            raise ValueError("Saved matrix sample order does not match metadata.")
        if not all(dtype == np.dtype("float32") for dtype in frame.dtypes):
            raise ValueError("Saved matrix values are not float32.")
        if not np.isfinite(frame.to_numpy()).all():
            raise ValueError("Saved matrix contains missing or infinite values.")
        expected_values = scaler.transform(
            np.asarray(
                matrix[:, expected_index:expected_index + len(frame)].T
            )
        ).astype(np.float32)
        if not np.allclose(
            frame.to_numpy(),
            expected_values,
            rtol=1e-6,
            atol=1e-7,
        ):
            raise ValueError(
                "Saved float32 values differ from the float64-scaled values "
                "beyond tolerance."
            )
        expected_index += len(frame)

    if expected_index != len(sample_ids):
        raise ValueError(
            f"Verified {expected_index} matrix rows, expected {len(sample_ids)}."
        )


def main():
    if not RAW_DIR.is_dir():
        raise FileNotFoundError(
            f"Pan-cancer raw-data folder not found: {RAW_DIR}"
        )

    expression_path = find_data_file(RAW_DIR, EXPRESSION_HINTS)
    phenotype_path = find_data_file(RAW_DIR, PHENOTYPE_HINTS)
    dataset_name, source_metadata = report_expression_metadata(expression_path)

    print("Expression file:", expression_path.name)
    print("Phenotype file:", phenotype_path.name)
    gene_column, expression_samples, expression_gene_names = (
        read_expression_axis(expression_path)
    )
    print(
        "Expression dimensions (genes x samples):",
        (len(expression_gene_names), len(expression_samples)),
    )
    print("Example expression sample IDs:", expression_samples[:5].tolist())
    print("Example gene names:", expression_gene_names[:20].tolist())

    phenotype = pd.read_csv(
        phenotype_path,
        sep="\t",
        compression="infer",
        low_memory=False,
    )
    sample_id_column = identify_column(
        phenotype.columns,
        ("sample", "sampleid", "samplebarcode", "sampleidentifier"),
    )
    if sample_id_column is None:
        sample_id_column = phenotype.columns[0]

    phenotype_sample_ids = phenotype[sample_id_column].astype(str)
    if phenotype_sample_ids.duplicated().any():
        raise ValueError("Duplicate sample IDs found in the phenotype file.")

    print("Phenotype dimensions:", phenotype.shape)
    print("Phenotype sample ID column:", sample_id_column)
    print("Example phenotype sample IDs:", phenotype_sample_ids.head(5).tolist())
    print("Available phenotype columns:", phenotype.columns.tolist())

    cancer_type_column = identify_column(
        phenotype.columns,
        (
            "primarydisease",
            "cohort",
            "cancertype",
            "cancertypeabbreviation",
            "acronym",
            "project",
        ),
    )
    sample_type_column = identify_column(
        phenotype.columns,
        ("sampletype", "sample_type", "sampleclass"),
    )
    if cancer_type_column is None or sample_type_column is None:
        raise ValueError(
            "Phenotype file must have recognizable primary-disease and "
            "sample-type columns."
        )

    primary_disease = phenotype[cancer_type_column].astype("string")
    is_breast_disease = (
        primary_disease.str.strip().str.casefold() == BREAST_PRIMARY_DISEASE
    )
    if not is_breast_disease.any():
        raise ValueError(
            f"Breast primary-disease category not found: {BREAST_PRIMARY_DISEASE}"
        )

    print(f"Cancer-type counts ({cancer_type_column}):")
    print(phenotype[cancer_type_column].value_counts(dropna=False).to_string())
    print(f"Sample-type counts ({sample_type_column}):")
    print(phenotype[sample_type_column].value_counts(dropna=False).to_string())

    expression_sample_ids = expression_samples.astype(str)
    expression_sample_set = set(expression_sample_ids)
    matched_phenotype = phenotype.loc[
        phenotype_sample_ids.isin(expression_sample_set)
    ].copy()
    matched_sample_ids = matched_phenotype[sample_id_column].astype(str)
    print("Matched expression/phenotype samples:", len(matched_sample_ids))
    print(
        "Expression samples without phenotype records:",
        len(expression_sample_set - set(phenotype_sample_ids)),
    )
    print(
        "Phenotype records without expression samples:",
        len(set(phenotype_sample_ids) - expression_sample_set),
    )

    breast_patient_ids = {
        get_patient_id(sample_id)
        for sample_id in phenotype.loc[
            is_breast_disease, sample_id_column
        ].astype(str)
    }
    print("Exact breast cancer category:", BREAST_PRIMARY_DISEASE)
    print("Breast cancer patients excluded:", len(breast_patient_ids))

    matched_sample_types = matched_phenotype[sample_type_column].astype("string")
    is_primary_tumor = matched_sample_types.str.contains(
        "primary tumor", case=False, na=False
    ) | matched_sample_types.str.fullmatch(r"0?1[A-Z]?", case=False, na=False)
    matched_patient_ids = matched_phenotype[sample_id_column].astype(str).map(
        get_patient_id
    )
    eligible_sample_set = set(
        matched_phenotype.loc[
            is_primary_tumor & ~matched_patient_ids.isin(breast_patient_ids),
            sample_id_column,
        ].astype(str)
    )
    eligible_sample_ids = [
        sample_id for sample_id in expression_sample_ids
        if sample_id in eligible_sample_set
    ]

    phenotype_by_sample = phenotype.copy()
    phenotype_by_sample[sample_id_column] = phenotype_sample_ids
    phenotype_by_sample = phenotype_by_sample.set_index(
        sample_id_column,
        drop=False,
    )
    eligible_phenotype = phenotype_by_sample.loc[eligible_sample_ids].copy()
    patient_ids = [get_patient_id(sample_id) for sample_id in eligible_sample_ids]
    patient_counts = pd.Series(patient_ids).value_counts()
    duplicate_patients = patient_counts[patient_counts > 1]

    print("Eligible non-BRCA primary tumor samples:", len(eligible_sample_ids))
    print("Unique eligible patients:", len(patient_counts))
    print("Patients with duplicate eligible samples:", len(duplicate_patients))
    if len(duplicate_patients):
        print("Duplicate patient IDs:", duplicate_patients.index.tolist())
        raise ValueError("Duplicate patient IDs in the pretraining cohort.")
    if len(eligible_sample_ids) != REFERENCE_ELIGIBLE_SAMPLE_COUNT:
        warnings.warn(
            "Eligible sample count differs from the current reference "
            f"({REFERENCE_ELIGIBLE_SAMPLE_COUNT}): "
            f"found {len(eligible_sample_ids)}.",
            RuntimeWarning,
            stacklevel=1,
        )

    if not BRCA_MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"TCGA-BRCA split manifest not found: {BRCA_MANIFEST_PATH}"
        )
    brca_manifest = pd.read_csv(BRCA_MANIFEST_PATH)
    if "patient_id" in brca_manifest.columns:
        brca_patient_ids = set(brca_manifest["patient_id"].dropna().astype(str))
    elif "sample_id" in brca_manifest.columns:
        brca_patient_ids = set(
            brca_manifest["sample_id"].dropna().astype(str).map(get_patient_id)
        )
    else:
        raise ValueError(
            f"No patient_id or sample_id column in {BRCA_MANIFEST_PATH}"
        )
    patient_overlap = set(patient_ids) & brca_patient_ids
    print("Overlap with TCGA-BRCA split-manifest patients:", len(patient_overlap))
    if patient_overlap:
        print("Overlapping patient IDs:", sorted(patient_overlap))
        raise ValueError("Pretraining cohort overlaps TCGA-BRCA patients.")

    selected_genes = pd.read_csv(SELECTED_GENES_PATH)["gene"].astype(str)
    if len(selected_genes) != 5000 or selected_genes.duplicated().any():
        raise ValueError("Expected 5,000 unique genes in the BRCA gene artifact.")
    gene_mapping, missing_genes, ambiguous_matches = map_selected_genes(
        selected_genes.tolist(),
        expression_gene_names,
    )
    print("Selected BRCA genes:", len(selected_genes))
    print("Matching genes:", len(gene_mapping))
    print("Missing genes:", len(missing_genes))
    print("Missing gene names:", missing_genes)
    print("Ambiguous/duplicate gene matches:", ambiguous_matches)
    print(
        "Entrez ID-resolved genes (original IDs retained):",
        gene_mapping.loc[
            gene_mapping["match_method"] == "Entrez ID",
            ["gene", "expression_gene"],
        ].values.tolist(),
    )
    if missing_genes or ambiguous_matches:
        raise ValueError(
            "Unable to uniquely map every selected BRCA gene to the "
            "pan-cancer expression matrix."
        )
    if gene_mapping["gene"].tolist() != selected_genes.tolist():
        raise ValueError("Gene mapping did not preserve the original feature order.")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    matrix_path = PROCESSED_DIR / "X_pretrain_scaled.parquet"
    sample_metadata_path = PROCESSED_DIR / "sample_metadata.csv"
    gene_mapping_path = ARTIFACTS_DIR / "gene_mappings.csv"
    scaling_parameters_path = ARTIFACTS_DIR / "scaling_parameters.csv"
    scaler_path = ARTIFACTS_DIR / "tcga_pancancer_standard_scaler.joblib"
    record_path = ARTIFACTS_DIR / "preprocessing_record.json"

    with tempfile.TemporaryDirectory(
        prefix=".pancancer_pretraining_",
        dir=PROCESSED_DIR,
    ) as temporary_directory:
        temporary_path = Path(temporary_directory)
        raw_matrix = extract_selected_expression(
            expression_path,
            gene_column,
            eligible_sample_ids,
            gene_mapping,
            temporary_path / "selected_expression.dat",
        )
        imputed_value_count, genes_with_missing_values = (
            impute_missing_gene_means(raw_matrix)
        )
        print(
            "Imputed missing expression values with eligible-cohort "
            f"per-gene means: {imputed_value_count} values across "
            f"{genes_with_missing_values} genes"
        )
        scaler = fit_pretraining_scaler(raw_matrix)
        temporary_matrix_path = temporary_path / "X_pretrain_scaled.parquet"
        write_scaled_parquet(
            raw_matrix,
            eligible_sample_ids,
            gene_mapping["gene"].tolist(),
            scaler,
            temporary_matrix_path,
        )
        verify_scaled_parquet(
            temporary_matrix_path,
            eligible_sample_ids,
            gene_mapping["gene"].tolist(),
            raw_matrix,
            scaler,
        )
        os.replace(temporary_matrix_path, matrix_path)
        del raw_matrix

    sample_metadata = eligible_phenotype.reset_index(drop=True).copy()
    sample_metadata = sample_metadata.rename(
        columns={sample_id_column: "sample_id"}
    )
    sample_metadata.insert(0, "patient_id", patient_ids)
    sample_metadata = sample_metadata[
        ["sample_id", "patient_id"]
        + [
            column for column in sample_metadata.columns
            if column not in {"sample_id", "patient_id"}
        ]
    ]
    sample_metadata.to_csv(sample_metadata_path, index=False)
    gene_mapping.to_csv(gene_mapping_path, index=False)

    scaling_parameters = pd.DataFrame({
        "gene": gene_mapping["gene"],
        "expression_gene": gene_mapping["expression_gene"],
        "training_mean": scaler.mean_,
        "training_scale": scaler.scale_,
    })
    scaling_parameters.to_csv(scaling_parameters_path, index=False)
    joblib.dump(scaler, scaler_path)

    preprocessing_record = {
        "source_cohort": source_metadata["cohort"],
        "expression_dataset": dataset_name,
        "expression_file": expression_path.name,
        "expression_metadata_url": (
            XENA_BATCH_ADJUSTED_METADATA_URL
            if dataset_name == XENA_BATCH_ADJUSTED_DATASET
            else XENA_HISEQV2_METADATA_URL
        ),
        "expression_normalization": source_metadata["normalization"],
        "expression_unit": source_metadata["unit"],
        "source_column_normalization": source_metadata["colNormalization"],
        "additional_log_transform_applied": False,
        "imputation": (
            "Missing values imputed with each gene's mean across all eligible "
            "non-BRCA primary tumor samples before scaling"
        ),
        "imputed_value_count": imputed_value_count,
        "genes_with_imputed_values": genes_with_missing_values,
        "included_sample_type": "Primary Tumor",
        "excluded_primary_disease": BREAST_PRIMARY_DISEASE,
        "sample_count": len(eligible_sample_ids),
        "unique_patient_count": len(patient_counts),
        "selected_gene_count": len(gene_mapping),
        "entrez_id_resolved_gene_count": int(
            (gene_mapping["match_method"] == "Entrez ID").sum()
        ),
        "scaling": (
            "StandardScaler fit incrementally on all eligible non-BRCA "
            "primary tumor samples using float64 calculations"
        ),
        "matrix_dtype": "float32",
        "imputation_and_scaling_parameter_dtype": "float64",
        "random_seed": None,
        "tcga_brca_patient_overlap": len(patient_overlap),
        "duplicate_patient_count": len(duplicate_patients),
        "matrix": str(matrix_path.relative_to(PROJECT_ROOT)),
    }
    with record_path.open("w") as record_file:
        json.dump(preprocessing_record, record_file, indent=4)

    saved_metadata = pd.read_csv(sample_metadata_path)
    if saved_metadata["sample_id"].tolist() != eligible_sample_ids:
        raise ValueError("Saved sample metadata order does not match the matrix.")
    if saved_metadata["patient_id"].duplicated().any():
        raise ValueError("Saved sample metadata contains duplicate patients.")

    final_metadata = pq.ParquetFile(matrix_path).metadata
    expected_shape = (len(eligible_sample_ids), FEATURE_COUNT)
    if (final_metadata.num_rows, len(gene_mapping)) != expected_shape:
        raise ValueError(
            f"Unexpected final matrix dimensions: "
            f"{(final_metadata.num_rows, len(gene_mapping))}; "
            f"expected {expected_shape}"
        )
    if len(gene_mapping) != FEATURE_COUNT:
        raise ValueError(
            f"Expected {FEATURE_COUNT} selected genes, found {len(gene_mapping)}."
        )
    if int(scaler.n_samples_seen_) != len(eligible_sample_ids):
        raise ValueError("Scaler was not fit on every eligible pretraining sample.")
    print("Verified final matrix dimensions:", expected_shape)
    print("Verified final matrix dtype: float32")
    print("Verified original gene names and order:", len(gene_mapping))
    print("Verified unique patients:", saved_metadata["patient_id"].nunique())
    print("Verified finite values and sample alignment in saved Parquet.")
    print("Verified TCGA-BRCA patient overlap:", len(patient_overlap))
    print("Saved pretraining matrix:", matrix_path)
    print("Saved sample metadata:", sample_metadata_path)
    print("Saved gene mappings:", gene_mapping_path)
    print("Saved scaling parameters:", scaling_parameters_path)
    print("Saved separate scaler:", scaler_path)
    print("Saved preprocessing record:", record_path)


if __name__ == "__main__":
    main()
