import pandas as pd
from genomic_benchmarks.loc2seq import download_dataset


from pathlib import Path

dataset_path = (
    Path.home() / ".genomic_benchmarks" / "human_nontata_promoters"
)

if not dataset_path.exists():
    dataset_path = download_dataset(
        "human_nontata_promoters",
        version=0
    )
else:
    print("Using existing dataset.")

print(dataset_path)

records = []

for split in ["train", "test"]:
    for label_name, label in [("negative", 0), ("positive", 1)]:
        folder = dataset_path / split / label_name

        for file in sorted(folder.glob("*.txt")):
            sequence = file.read_text().strip()

            records.append({
                "sequence": sequence,
                "label": label,
                "split": split
            })


df = pd.DataFrame(records)

print(df.head())
print(df.shape)

counts = df.groupby(["split", "label"]).size().unstack()
print(counts)

# Sequence lengths
df["length"] = df["sequence"].str.len()
print(df["length"].value_counts())

# Alphabet
alphabet = set("".join(df["sequence"]))
print(alphabet)

df["n_count"] = df["sequence"].str.count("N")
print(df["n_count"].value_counts().sort_index())

df["has_n"] = df["n_count"] > 0
print(df.groupby(["split", "label"])["has_n"].sum())
