import pandas as pd

# Nielsen et al. (2010), supplementary Table M1.
proliferation_signature = {
    "BIRC5", "CCNB1", "CDC20", "CEP55", "MKI67", "NDC80",
    "NUF2", "PTTG1", "RRM2", "TYMS", "UBE2C"
}
gene_aliases = {"CDCA1": "NUF2"}


def canonical_gene(gene):
    return gene_aliases.get(gene, gene)


selected = set(pd.read_csv(
    "artifacts/selected_genes_top5000.csv"
)["gene"].astype(str))

measured = set(pd.read_csv(
    "data/raw/HiSeqV2.gz", sep="\t", usecols=[0], dtype=str
).iloc[:, 0].astype(str))

selected_symbols = {canonical_gene(gene) for gene in selected}
measured_symbols = {canonical_gene(gene) for gene in measured}
selected_signature = proliferation_signature & selected_symbols
measured_signature = proliferation_signature & measured_symbols

print("Already in the 5,000:", sorted(selected_signature))
print("Measured but not selected:", sorted(measured_signature - selected_signature))
print(
    "Not found in the expression source:",
    sorted(proliferation_signature - measured_signature),
)
print(
    "NUF2 source symbols:",
    sorted(gene for gene in measured if canonical_gene(gene) == "NUF2"),
)