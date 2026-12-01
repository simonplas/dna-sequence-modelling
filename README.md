# DNA Sequence Modelling

I'm working on this project alongside my MSc in Bioinformatics and Systems Biology at the Vrije Universiteit Amsterdam to learn more about machine learning and deep learning for genomic sequences.

The idea is to start with relatively simple models and gradually move towards more complex neural networks, comparing their performance on the same DNA classification task.

## Dataset

I'm using the `human_nontata_promoters` dataset from Genomic Benchmarks, which contains 36,131 DNA sequences of 251 nucleotides each. The task is to distinguish non-TATA promoter sequences from negative sequences.

The original training set was split into training and validation sets using a stratified split.

| Split | Sequences |
|---|---:|
| Training | 21,677 |
| Validation | 5,420 |
| Test | 9,034 |

I also checked for duplicate sequences and reverse complement overlap between the splits to avoid data leakage.

The test set is being kept separate until the final models have been selected.

## Baseline models

I started with logistic regression using GC content and k-mer frequencies as input features. These models provide a baseline to compare the neural networks against.

| Model | Validation accuracy | Validation AUROC |
|---|---:|---:|
| Majority baseline | 54.41% | 0.5000 |
| GC content | 73.63% | 0.8093 |
| 1-mer | 73.69% | 0.8120 |
| 2-mer | 80.66% | 0.8683 |
| 3-mer | 82.29% | 0.8836 |
| 4-mer | 83.78% | 0.9032 |
| 5-mer | 84.19% | 0.9161 |

The results improve quite consistently as the k-mer length increases. Even GC content alone provides a reasonable baseline, which suggests that nucleotide composition is important for this classification task.

## Multilayer perceptron

The first neural network is a fully connected MLP implemented in PyTorch. The DNA sequences are one-hot encoded and flattened before being passed into the network.

The architecture used in the experiments is:

- 1,004 input features
- Hidden layer with 128 neurons
- Hidden layer with 64 neurons
- Single output neuron

The model uses ReLU activations, BCEWithLogitsLoss and the Adam optimiser.

The initial MLP started overfitting after a few epochs, so I implemented early stopping and experimented with different amounts of L2 regularisation and dropout.

In total, 11 regularisation configurations were tested with seed 42. Four of these were then evaluated with two additional random seeds to get a better idea of how consistent the results were.

### Results

Mean and standard deviation of validation AUROC across seeds 42, 43 and 44:

| Model | Mean accuracy | Mean AUROC | AUROC std |
|---|---:|---:|---:|
| MLP without regularisation | 83.69% | 0.9159 | 0.0006 |
| MLP + L2 (0.001) | 84.43% | 0.9169 | 0.0015 |
| MLP + dropout (0.2) | 83.67% | 0.9139 | 0.0011 |
| MLP + L2 (0.001) + dropout (0.3) | 83.78% | 0.9145 | 0.0010 |

The model checkpoint is selected based on validation AUROC, and accuracy is reported at the same epoch.

L2 regularisation with a weight decay of 0.001 gave the best average results. Increasing the weight decay further reduced overfitting but did not improve validation AUROC. Dropout also did not improve performance in the configurations I tested.

What I found particularly interesting was how close the 5-mer logistic regression model came to the MLP. Despite having considerably more parameters, the MLP only achieved a small improvement.

The next step is to investigate whether CNNs can make better use of local patterns in DNA sequences.

The full experimental results can be found in [results/results.csv](results/results.csv).

### Learning curves

These plots are from the MLP with a weight decay of 0.001 and seed 42.

![Training and validation loss](results/mlp_l2_0.001_dropout_0.0_seed_42/loss.png)

![Validation AUROC](results/mlp_l2_0.001_dropout_0.0_seed_42/auroc.png)

## Running the project

Clone the repository and install the dependencies:

```bash
git clone https://github.com/simonplas/dna-sequence-modelling.git
cd dna-sequence-modelling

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

The hyperparameters and random seeds can be changed in `experiment.py`. Each experiment saves its configuration, training history and learning curves in the results directory.

Completed experiment directories are skipped when running the script again. Model checkpoints are saved locally and are not included in the repository.

## Project structure

- `data.py` - dataset loading, splitting and data checks
- `features.py` - GC content, k-mers and one-hot encoding
- `baselines.py` - logistic regression baselines
- `neural_networks.py` - neural network models, training and evaluation
- `experiment.py` - running experiments with different hyperparameters
- `results/` - experiment configurations, results and learning curves

## Next steps

- Implement a 1D convolutional neural network
- Explore transformer-based models
- Investigate which sequence patterns the models learn
- Compare the final models on the held-out test set

