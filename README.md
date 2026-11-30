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

Checks for duplicate sequences and overlap between datasets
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
how much information can be captured using relatively simple
sequence features.

### Multilayer perceptron (MLP)

The MLP is implemented using PyTorch and takes flattened
one-hot encoded DNA sequences as input.

The architecture consists of:

- Input layer: 1,004 features
- First hidden layer: 128 neurons
- Second hidden layer: 64 neurons
- Output layer: 1 neuron

ReLU is used in the hidden layers and the model is trained
using binary cross-entropy loss and the Adam optimiser.

Early stopping, model checkpointing and L2 regularisation
are implemented to help reduce overfitting.

## Results

Current results on the validation set:

| Model | Accuracy | AUROC |
|---|---:|---:|
| Majority baseline | 54.41% | 0.5000 |
| GC content | 73.63% | 0.8093 |
| 1-mer logistic regression | 73.69% | 0.8120 |
| 2-mer logistic regression | 80.66% | 0.8683 |
| 3-mer logistic regression | 82.29% | 0.8836 |
| 4-mer logistic regression | 83.78% | 0.9032 |
| 5-mer logistic regression | 84.19% | 0.9161 |
| MLP | 82.99% | 0.9165 |
| MLP + L2 (0.0001) | 83.03% | 0.9170 |

For the MLP models, accuracy is reported at the epoch
with the highest validation AUROC.

So far, increasing the k-mer length has improved the
performance of logistic regression.

The MLP achieves similar performance to 5-mer logistic
regression but starts to overfit after a few epochs.
The initial L2 regularisation experiment shows a small
improvement in validation AUROC, although further
experiments are needed.

## Learning curves

### Training and validation loss

![Training and validation loss](mlp_loss.png)

### Validation accuracy

![Validation accuracy](mlp_accuracy.png)

### Validation AUROC

![Validation AUROC](mlp_auroc.png)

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

Train the MLP:

```bash
python neural_networks.py
```

## Project structure

- `data.py` - dataset loading, splitting and data checks
- `features.py` - feature extraction and one-hot encoding
- `baselines.py` - logistic regression experiments
- `neural_networks.py` - neural network training and validation
- `requirements.txt` - project dependencies

## Future work

- [ ] Experiment with different L2 regularisation strengths
- [ ] Implement dropout
- [ ] Implement a convolutional neural network (CNN)
- [ ] Explore transformer-based models
- [ ] Investigate which sequence features contribute to predictions
- [ ] Evaluate and compare the final models on the test set

