import pandas as pd

# Published PAM50 proliferation gene set
proliferation = {
    "BIRC5", "CCNB1", "CDC20", "CEP55", "MKI67", "NDC80",
    "PTTG1", "RRM2", "TYMS", "UBE2C", "MELK"
}

selected = set(pd.read_csv("artifacts/selected_genes_top5000.csv")["gene"])
measured = set(pd.read_csv(
    "data/raw/HiSeqV2.gz", sep="\t", usecols=[0]
).iloc[:, 0])

print("Already in the 5,000:", sorted(proliferation & selected))
print("Measured but not selected:", sorted((proliferation & measured) - selected))
print("No exact match in the source:", sorted(proliferation - measured))Create a new script called `preprocess_tcga_proliferation.py` based on my existing `preprocess_tcga.py`. Do not modify the original script or overwrite its outputs.

In the new script, keep the same cohort, labels, patient splits, and random seed. After selecting the original top 5,000 genes by training-set variance, make exactly one change to the feature set:

- Add `CCNB1`, `CEP55`, `PTTG1`, and `TYMS`. I already verified that TCGA measured all four, but none made the top 5,000.
- Remove the four lowest-ranked genes from the original list that are **not** among these seven already-selected proliferation genes: `BIRC5`, `CDC20`, `MELK`, `MKI67`, `NDC80`, `RRM2`, and `UBE2C`.
- Check that the final list has exactly 5,000 unique genes and includes all 11 proliferation genes. Print which four genes were added and which four were removed.

Apply the same final gene list in the same order to train, validation, and test. Fit a new scaler on training only and apply it unchanged to validation and test. Keep the existing checks for alignment, gene order, and finite values.

Reuse the raw files in `data/raw/`. Save all new processed datasets to `data/processed_proliferation/` and all new artifacts to `artifacts_proliferation/`. Keep the existing output filenames inside those new folders. If the saved gene list has a `variance_rank` column, make sure it reports the original training-variance rank rather than the gene’s new column position.

Keep the code simple and follow the style of my existing script. Don’t change the model code, train any models, or commit or push anything. Show me what changed and give me the command to run the new script.