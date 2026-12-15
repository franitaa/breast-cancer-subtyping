import pandas as pd

genes = pd.read_csv("artifacts/selected_genes_top5000.csv")

# Flag genes for review based on their symbols
patterns = {
    "Mitochondrial": r"^MT-",
    "Ribosomal protein": r"^RP[LS]\d",
    "Mitochondrial ribosomal protein": r"^MRP[LS]\d",
    "Histone": r"^(?:HIST[1234]|H[1234]C\d|H2[AB]C\d|H[1234]F)"
}

# Exclude kinase-related prefix matches
exclude = ["RPS6KA6", "RPS6KL1"]

results = []

for category, pattern in patterns.items():
    flagged = genes[
        genes["gene"].str.contains(pattern, regex=True, na=False)
        & ~genes["gene"].isin(exclude)
    ].copy()

    flagged["category"] = category
    results.append(flagged)

    print(f"\n{category}: {len(flagged)} matches")

flagged_genes = pd.concat(results, ignore_index=True)
flagged_genes = flagged_genes.sort_values("variance_rank")

print("\nFlagged genes:")
print(flagged_genes[
    ["gene", "category", "training_variance", "variance_rank"]
].to_string(index=False))