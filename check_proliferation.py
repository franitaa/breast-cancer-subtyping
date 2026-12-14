import pandas as pd

# Published PAM50 proliferation gene set
proliferation = {
    "BIRC5", "CCNB1", "CDC20", "CEP55", "MKI67", "NDC80",
    "PTTG1", "RRM2", "TYMS", "UBE2C", "MELK"
}

selected = set(pd.read_csv(
    "artifacts/selected_genes_top5000.csv"
)["gene"])

measured = set(pd.read_csv(
    "data/raw/HiSeqV2.gz", sep="\t", usecols=[0]
).iloc[:, 0])

print("Already in the 5,000:", sorted(proliferation & selected))
print("Measured but not selected:", sorted((proliferation & measured) - selected))
print("No exact match in the source:", sorted(proliferation - measured))