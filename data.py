from pathlib import Path

import pandas as pd
from genomic_benchmarks.loc2seq import download_dataset
from sklearn.model_selection import train_test_split


def load_data():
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

    df["length"] = df["sequence"].str.len()
    df["n_count"] = df["sequence"].str.count("N")
    df["has_n"] = df["n_count"] > 0

    return df


def reverse_complement(sequence):
    mapping = str.maketrans("ACGTN", "TGCAN")
    return sequence.translate(mapping)[::-1]


def check_data(df):
    print("Dataset shape:", df.shape)

    print(df.groupby(["split", "label"]).size().unstack())
    print(df["length"].value_counts())
    print(set("".join(df["sequence"])))
    print(df["n_count"].value_counts().sort_index())
    print(df.groupby(["split", "label"])["has_n"].sum())

    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]

    train_duplicates = train["sequence"].duplicated().sum()
    test_duplicates = test["sequence"].duplicated().sum()

    train_sequences = set(train["sequence"])
    test_sequences = set(test["sequence"])

    overlap = train_sequences.intersection(test_sequences)

    label_counts = df.groupby("sequence")["label"].nunique()
    conflicting = label_counts[label_counts > 1]

    reverse_complements = {
        reverse_complement(seq)
        for seq in test_sequences
    }

    rc_overlap = train_sequences.intersection(reverse_complements)

    print("Training duplicates:", train_duplicates)
    print("Test duplicates:", test_duplicates)
    print("Train-test overlap:", len(overlap))
    print("Conflicting labels:", len(conflicting))
    print("Reverse complement overlap:", len(rc_overlap))


def split_data(df):
    train = df[df["split"] == "train"].copy()
    test = df[df["split"] == "test"].copy()

    train, val = train_test_split(
        train,
        test_size=0.2,
        random_state=42,
        stratify=train["label"]
    )

    assert set(train["sequence"]).isdisjoint(val["sequence"])
    assert set(train["sequence"]).isdisjoint(test["sequence"])
    assert set(val["sequence"]).isdisjoint(test["sequence"])

    train_sequences = set(train["sequence"])
    val_sequences = set(val["sequence"])

    val_rc = {
        reverse_complement(seq)
        for seq in val_sequences
    }

    rc_overlap = train_sequences.intersection(val_rc)

    print("Train-validation reverse complement overlap:", len(rc_overlap))

    assert len(rc_overlap) == 0

    return train, val, test

def add_gc_content(df):
    df = df.copy()

    df["gc_content"] = (
        df["sequence"].str.count("G")
        + df["sequence"].str.count("C")
    ) / (df["length"] - df["n_count"])

    return df
