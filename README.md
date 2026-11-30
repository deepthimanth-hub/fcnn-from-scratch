# Fully Connected Neural Network from Scratch: Classification and Regression

**CS601T: Deep Learning | Programming Assignment II | Group 29 | Autumn 2026**

A fully connected neural network (FCNN) implemented entirely from scratch (NumPy only) and trained with pattern-mode stochastic gradient descent (SGD) backpropagation. It is applied to:

- **Classification** on a linearly separable (LS) dataset (1 hidden layer) and a non-linearly separable (NLS) dataset (2 hidden layers), using sigmoid units and one-hot targets.
- **Regression** on a univariate dataset (1 hidden layer) and a bivariate dataset (1 and 2 hidden layers), using sigmoid hidden units and a linear output.

Architectures are selected by validation performance, and every best model is compared against the single-neuron perceptron from Assignment 1. No neural network, autograd, or gradient descent libraries are used. NumPy handles array arithmetic, Pandas loads the data, and Matplotlib draws the plots.

## Team

| Name | Roll Number |
|------|-------------|
| Deepthimanth | MC23BT008 |
| Sujith | CS23BT023 |
| Dayakar | CS23BT047 |

## Repository Structure

```
.
├── Group29_Assignment2_code/
│   ├── main.py                        # Runs all four pipelines in sequence
│   ├── fcnn.py                        # FCNN: forward pass, backprop (delta rule), pattern-mode SGD
│   ├── cross_validation.py            # Architecture search on the validation set
│   ├── metrics.py                     # Confusion matrix, precision, recall, F-measure, RMSE, %RMSE
│   ├── plotting.py                    # Error curves, decision regions, 3-D node-output plots, scatter plots
│   ├── utils.py                       # 60/20/20 splits (per class for classification), min-max scaling
│   ├── load_data.py                   # Dataset loaders
│   ├── perceptron.py                  # Assignment-1 single neuron (used for comparison)
│   ├── ovo.py                         # Assignment-1 one-against-one wrapper (used for comparison)
│   ├── run_classification_ls.py       # LS classification (1 hidden layer)
│   ├── run_classification_nls.py      # NLS classification (2 hidden layers)
│   ├── run_regression_univariate.py   # Univariate regression (1 hidden layer)
│   └── run_regression_bivariate.py    # Bivariate regression (1 and 2 hidden layers)
├── Group29/
│   └── Group29/
│       ├── Classification/
│       │   ├── LS_Group29/            # Class1.txt, Class2.txt, Class3.txt (500 points each)
│       │   └── NLS_Group29.txt        # 500 + 500 + 700 points
│       └── Regression/
│           ├── UnivariateData/29.csv
│           └── BivariateData/29.csv
├── outputs/                           # Generated plots (created when scripts run)
├── Group29_Assignment2_report.pdf
└── README.md
```

## Requirements

- Python 3.8+
- NumPy
- Pandas
- Matplotlib

```bash
pip install numpy pandas matplotlib
```

## How to Run

The scripts read the data from `Group29/Group29/...` and write plots to `outputs/`, both relative to the directory you run from. Put the code files and the `Group29/` data folder together (or edit the `DATA_PATH` constants at the top of each `run_*.py` script), then run:

```bash
# Run all four pipelines
python main.py

# Or run them individually
python run_classification_ls.py
python run_classification_nls.py
python run_regression_univariate.py
python run_regression_bivariate.py
```

Each script prints the architecture-search tables and the best-architecture test metrics to the console, and saves all plots to `outputs/`.

## Experimental Setup

| Setting | Classification | Regression |
|---------|---------------|------------|
| Hidden activation | Logistic (sigmoid) | Logistic (sigmoid) |
| Output activation | Logistic (one-hot targets) | Linear (identity) |
| Loss | Squared error | Squared error |
| Training method | Pattern-mode SGD (reshuffled every epoch) | Pattern-mode SGD (reshuffled every epoch) |
| Learning rate (η) | 0.5 | 0.1 |
| Epochs (max) | 250 (LS), 300 (NLS) | 400 |
| Stopping | Fixed budget or early stopping on change in average error | Fixed budget or early stopping on change in average error |
| Weight initialisation | N(0,1) / √fan_in, explicit bias per layer | N(0,1) / √fan_in, explicit bias per layer |
| Feature scaling | Min-max to [0, 1], fitted on training split only | Min-max to [0, 1], fitted on training split only |
| Train/val/test split | 60% / 20% / 20% per class | 60% / 20% / 20% |
| Split seed | 29 | 29 |

Architectures searched on the validation set:

| Task | Hidden layers | Candidates |
|------|---------------|------------|
| LS classification | 1 | [2], [4], [6], [8], [10], [15] |
| NLS classification | 2 | [6,4], [10,5], [15,8], [20,10], [20,15] |
| Univariate regression | 1 | [2], [4], [6], [8], [10], [15] |
| Bivariate regression | 1 and 2 | [4], [8], [12], [16], [10,5], [16,8], [20,10] |

Update rule (pattern mode): `δ_k = (y_k − ŷ_k) · g′(a_k)` at the output, `δ_j = [Σ_k δ_k · w_jk] · f′(a_j)` at hidden units, and `Δw_ij = η · δ_j · x_i` after every training example.

## Results

### Classification (best architecture, test data)

| Dataset | Best Architecture | Val. Accuracy | Test Accuracy | Test Mean F-measure | Single-Neuron Test Accuracy |
|---------|-------------------|---------------|---------------|---------------------|-----------------------------|
| LS (900 train / 300 val / 300 test) | [4] | 1.0000 | 1.0000 | 1.0000 | 0.9933 |
| NLS (1020 train / 340 val / 340 test) | [6, 4] | 1.0000 | 1.0000 | 1.0000 | 0.3706 |

### Regression (best architecture)

| Dataset | Best Architecture | Val. %RMSE | Test RMSE | Test %RMSE | Single-Neuron Test %RMSE |
|---------|-------------------|------------|-----------|------------|--------------------------|
| Univariate (601 / 200 / 200) | [8] | 4.92% | 0.0615 | 5.67% | 49.32% |
| Bivariate (6121 / 2040 / 2040) | [20, 10] | 0.77% | 0.0631 | 0.79% | 23.48% |

### 1 vs. 2 hidden layers (additional analysis)

| Task | Best 1-hidden-layer | Best 2-hidden-layer | Depth benefit |
|------|--------------------|--------------------|---------------|
| LS classification | [4]: 100% test acc. | [6,3]: 100% test acc. | None |
| NLS classification | [10]: 100% test acc. | [6,4]: 100% test acc. | None in accuracy, narrower per layer |
| Univariate regression | [8]: 5.67% test %RMSE | [4,2]: 5.39% test %RMSE | Small (~0.3 pp) |
| Bivariate regression | [12]: 0.94% val %RMSE | [20,10]: 0.77% val %RMSE | Modest (~18% relative) |

The report includes the full validation tables for every architecture, confusion matrices, per-class precision/recall/F-measure, and all plots (error vs. epochs, decision regions, hidden-node and output-node surfaces, model vs. target, target vs. model scatter). See the [report](Group29_Assignment2_report.pdf).

## Key Observations

- **LS data:** validation accuracy reaches 100% from 4 hidden nodes upward, so the smallest such network ([4]) was selected. The FCNN closes the small gap left by the single neuron (99.33% to 100%).
- **NLS data:** the single neuron collapses to 37.06% accuracy on the concentric rings, while the FCNN reaches 100%. Its error curve shows a long plateau near 0.33 for about 40 epochs before dropping sharply, as the network first has to find a useful feature decomposition.
- **Depth vs. width:** a sufficiently wide single hidden layer also solves every task, consistent with universal approximation. A second layer never hurt, and its main benefit was reaching the same accuracy with narrower layers.
- **Univariate regression:** validation RMSE follows a U-shaped curve over hidden-node count, with 8 nodes as the sweet spot. Test %RMSE drops from 49.32% (single neuron) to 5.67%.
- **Bivariate regression:** 4 hidden nodes under-fit badly (18.84% val %RMSE), while 8 or more bring error below 1%. Train, validation and test RMSE are nearly identical (0.063 / 0.062 / 0.063), so there is no overfitting.
- **Overall:** the FCNN matches or clearly beats the single neuron on all four tasks, and the gain grows with how non-linear the data is.

## Acknowledgements

Course: CS601T Deep Learning, Autumn 2026 (Programming Assignment II).
