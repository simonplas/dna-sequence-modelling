from itertools import product
import numpy as np
from collections import Counter

def get_kmers(sequence, k):
    kmers = []

    for i in range(len(sequence) - k + 1):
        kmer = sequence[i:i+k]
        kmers.append(kmer)

    return kmers

def count_kmers(sequence, k):
    kmers = get_kmers(sequence, k)
    return Counter(kmers)

def generate_vocabulary(k):
    return ["".join(p) for p in product("ACGT", repeat=k)]

def kmer_vector(sequence, k, vocabulary):
    counts = count_kmers(sequence, k)

    vector = np.array([
        counts[kmer] for kmer in vocabulary
    ], dtype=float)

    if vector.sum() > 0:
        vector = vector / vector.sum()

    return vector

def kmer_features(sequences, k):
    vocabulary = generate_vocabulary(k)

    return np.array([
        kmer_vector(sequence, k, vocabulary)
        for sequence in sequences
    ])


if __name__ == "__main__":
    X = kmer_features(["ATGATG", "GGCCAA"], 2)

    print(X)
    print(X.shape)