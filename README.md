# DNA Sequence Modelling

This project explores different machine learning and deep learning
methods for DNA sequence classification. The goal is to compare
traditional machine learning models with neural networks and see
how well they can learn useful patterns from DNA sequences.

The project is still in development.

## Dataset

The dataset used in this project is `human_nontata_promoters`
from Genomic Benchmarks.

It contains 36,131 DNA sequences of 251 nucleotides each.
The task is to distinguish non-TATA promoter sequences from
negative sequences.

The original training set is split into training and validation
sets using a stratified split.

| Split | Number of sequences |
|---|---:|
| Training | 21,677 |
| Validation | 5,420 |
| Test | 9,034 |

Checks for duplicate sequences and reverse complement overlap
are included in the data preparation.

The test set has not been used to evaluate the models yet.

## Feature extraction

Several ways of representing DNA sequences are explored:

- GC content
- K-mer frequencies (k = 1 to 5)
- One-hot encoding

GC content and k-mer frequencies are used as input features
for logistic regression. One-hot encoded sequences are used
as input for the neural network.

## Models

### Logistic regression

Logistic regression is used as a baseline to investigate
how much information can be captured using simple sequence
features.

### Multilayer perceptron (MLP)

The MLP is implemented using PyTorch and takes flattened
one-hot encoded DNA sequences as input.

The default architecture consists of:

- Input layer: 1,004 features
- First hidden layer: 128 neurons
- Second hidden layer: 64 neurons
- Output layer: 1 neuron

The model uses ReLU activations, binary cross-entropy loss
and the Adam optimiser.

Early stopping, L2 regularisation and dropout are used
to investigate and reduce overfitting.

## Baseline results

| Model | Validation accuracy | Validation AUROC |
|---|---:|---:|
| Majority baseline | 54.41% | 0.5000 |
| GC content | 73.63% | 0.8093 |
| 1-mer logistic regression | 73.69% | 0.8120 |
| 2-mer logistic regression | 80.66% | 0.8683 |
| 3-mer logistic regression | 82.29% | 0.8836 |
| 4-mer logistic regression | 83.78% | 0.9032 |
| 5-mer logistic regression | 84.19% | 0.9161 |

Increasing the k-mer length improved the performance
of logistic regression.

## MLP experiments

Different L2 regularisation strengths and dropout probabilities
were tested while keeping the other hyperparameters fixed.

The table below shows the results using random seed 42.

| Weight decay | Dropout | Validation accuracy | Validation AUROC |
|---:|---:|---:|---:|
| 0 | 0 | 82.99% | 0.9165 |
| 0.0001 | 0 | 83.03% | 0.9170 |
| 0.001 | 0 | 84.67% | 0.9178 |
| 0.003 | 0 | 84.67% | 0.9165 |
| 0.01 | 0 | 84.06% | 0.9154 |
| 0 | 0.2 | 83.80% | 0.9142 |
| 0 | 0.3 | 83.78% | 0.9135 |
| 0 | 0.5 | 83.60% | 0.9128 |
| 0.001 | 0.2 | 83.76% | 0.9136 |
| 0.001 | 0.3 | 84.59% | 0.9157 |
| 0.001 | 0.5 | 83.76% | 0.9118 |

Models are selected based on validation AUROC.
The reported accuracy comes from the same epoch.

### Results across multiple random seeds

Four configurations were evaluated using seeds 42, 43 and 44.

| Weight decay | Dropout | Mean accuracy | Mean AUROC |
|---:|---:|---:|---:|
| 0 | 0 | 83.69% | 0.9159 |
| 0.001 | 0 | 84.43% | 0.9169 |
| 0 | 0.2 | 83.67% | 0.9139 |
| 0.001 | 0.3 | 83.78% | 0.9145 |

L2 regularisation with a weight decay of 0.001 gave the
highest mean validation AUROC among these configurations.

Stronger regularisation reduced the difference between training
and validation loss, but did not always improve validation
performance. Dropout did not improve AUROC in the configurations
tested.

The MLP performs similarly to 5-mer logistic regression.
The differences are small, and more experiments would be needed
to draw stronger conclusions.

## Learning curves

The following plots are from the MLP with a weight decay
of 0.001 and random seed 42.

### Training and validation loss

![Loss](results/mlp_l2_0.001_dropout_0.0_seed_42/loss.png)

### Validation accuracy

![Accuracy](results/mlp_l2_0.001_dropout_0.0_seed_42/accuracy.png)

### Validation AUROC

![AUROC](results/mlp_l2_0.001_dropout_0.0_seed_42/auroc.png)

## Experiment tracking

Experiments are run using `experiment.py`. The configuration
dictionary contains the model and training hyperparameters.

Each experiment saves its configuration, training history,
best model checkpoint and learning curves in a separate directory.

The validation results are collected in
[results/results.csv](results/results.csv).

Model checkpoints are saved locally and excluded from Git.

## Installation

Clone the repository:

```bash
git clone https://github.com/simonplas/dna-sequence-modelling.git
cd dna-sequence-modelling
```

Create a virtual environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the logistic regression baselines:

```bash
python baselines.py
```

Run the neural network experiments:

```bash
python experiment.py
```

## Project structure

- `data.py` - dataset loading, splitting and data checks
- `features.py` - feature extraction and one-hot encoding
- `baselines.py` - logistic regression experiments
- `neural_networks.py` - model definitions, training and evaluation
- `experiment.py` - running different experimental configurations
- `results/` - experiment configurations, metrics and learning curves
- `requirements.txt` - project dependencies

## Future work

- [x] Implement and evaluate logistic regression baselines
- [x] Implement a multilayer perceptron
- [x] Experiment with L2 regularisation and dropout
- [x] Compare selected configurations across multiple random seeds
- [ ] Implement a convolutional neural network (CNN)
- [ ] Explore transformer-based models
- [ ] Investigate which sequence features contribute to predictions
- [ ] Evaluate and compare the final models on the test set

