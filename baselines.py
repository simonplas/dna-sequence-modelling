import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from features import kmer_features
from features import kmer_features, generate_vocabulary
from data import load_data, split_data, add_gc_content


df = load_data()
train, val, test = split_data(df)
train = add_gc_content(train)
val = add_gc_content(val)


def evaluate_model(model, X, y):
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]

    accuracy = accuracy_score(y, y_pred)
    auroc = roc_auc_score(y, y_prob)

    print("Accuracy:", accuracy)
    print("AUROC:", auroc)


print("\n--- Dummy classifier ---")
X_train = train[["length"]]
y_train = train["label"]
X_val = val[["length"]]
y_val = val["label"]

dummy_model = DummyClassifier(strategy="most_frequent")
dummy_model.fit(X_train, y_train)
evaluate_model(dummy_model, X_val, y_val)


print("\n--- GC logistic regression ---")
X_train = train[["gc_content"]]
X_val = val[["gc_content"]]

gc_model = LogisticRegression()
gc_model.fit(X_train, y_train)
evaluate_model(gc_model, X_val, y_val)

weight = gc_model.coef_[0, 0]
bias = gc_model.intercept_[0]
threshold = -bias / weight

print("Weight:", weight)
print("Bias:", bias)
print("Decision boundary:", threshold)


gc_values = np.linspace(0, 1, 200)
probabilities = 1 / (
    1 + np.exp(-(weight * gc_values + bias))
)

plt.figure()
plt.plot(gc_values, probabilities)
plt.axhline(0.5, linestyle="--")
plt.axvline(threshold, linestyle="--")
plt.xlabel("GC content")
plt.ylabel("Probability of promoter")
plt.title("GC-content logistic regression")
# plt.show()

for k in [1, 2, 3, 4, 5]:
    print(f"\n--- {k}-mer logistic regression ---")

    X_train = kmer_features(train["sequence"], k)
    X_val = kmer_features(val["sequence"], k)

    print("Training shape:", X_train.shape)

    kmer_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000)
    )

    kmer_model.fit(X_train, y_train)

    evaluate_model(kmer_model, X_val, y_val)

vocabulary = generate_vocabulary(k)

logistic = kmer_model.named_steps["logisticregression"]

weights = logistic.coef_[0]

print(weights.shape)
print(weights[:10])

importance = pd.DataFrame({
    "kmer": vocabulary,
    "weight": weights
})

print(importance.head())

print("Top promoter-associated k-mers:")

print(
    importance.sort_values("weight", ascending=False).head(10)
)

print("Top non-promoter-associated k-mers:")

print(
    importance.sort_values("weight", ascending=True).head(10)
)