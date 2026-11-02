# Deep Learning — Practical Assignment 1

Logistic Regression vs. a fully connected neural network, each unregularized and with L1/L2
regularization, compared over five UCI classification datasets.

**Author:** Fawaz Ahmed

## What it does

Six algorithms (`LR`, `LR-L2`, `LR-L1`, `FNN`, `FNN-L2`, `FNN-L1`) are evaluated on five datasets
with a 100x stratified 70/30 hold-out protocol. Accuracy, F1 and AUC are recorded for every run.
The results are compared with Friedman and Nemenyi tests and summarised in a Win-Tie-Lose matrix.

- Logistic regression: scikit-learn (CPU)
- Neural network: 3 weight layers (100-100 hidden), trained with MLX on Apple silicon

## Datasets (all from the UCI Machine Learning Repository)

| ID | Dataset | File |
|----|---------|------|
| D1 | QSAR Biodegradation | `biodeg.csv` |
| D2 | Glioma grading (clinical + mutation features) | `glioma+grading+.../TCGA_InfoWithGrade.csv` |
| D3 | Hepatitis C Virus (Egyptian patients) | `hepatitis+c+virus+.../HCV-Egy-Data.csv` |
| D4 | Student performance (Portuguese) | `student+performance/student/student-por.csv` |
| D5 | Student dropout / academic success | `data.csv` |

## Files

| File | Purpose |
|------|---------|
| `Hdclnp-practical_assignment_1.pdf` | Assignment brief |
| `DL_Assignment1_LR_vs_FNN.ipynb` | **Final notebook** — full analysis |
| `DL_A1.ipynb` | Earlier version (Friedman/Nemenyi testing) |
| `DL_assignment_36193.ipynb` | First version (paired t-test) |
| `experiment_cache/` | Saved per-run results and ROC data, so the notebook need not retrain all models |

## Running

Requires Python 3 with `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `jupyter` and
`mlx` (Apple silicon). Open `DL_Assignment1_LR_vs_FNN.ipynb` from this folder and run all cells;
the notebook loads from `experiment_cache/` when it is present.
