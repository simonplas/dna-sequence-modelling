import matplotlib.pyplot as plt

from data import load_data, check_data, split_data, add_gc_content


df = load_data()
check_data(df)
train, val, test = split_data(df)

train = add_gc_content(train)

print(train[["sequence", "label", "gc_content"]].head())

print(train.groupby("label")["gc_content"].mean())
print(train.groupby("label")["gc_content"].describe())


plt.hist(
    train[train["label"] == 0]["gc_content"],
    bins=40,
    alpha=0.5,
    density=True,
    label="Non-promoters"
)

plt.hist(
    train[train["label"] == 1]["gc_content"],
    bins=40,
    alpha=0.5,
    density=True,
    label="Promoters"
)

plt.xlabel("GC content")
plt.ylabel("Density")
plt.title("GC content by class")
plt.legend()
plt.show()
