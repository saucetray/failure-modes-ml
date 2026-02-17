# When Models Fail: Companion Code

Companion code for the book on ML failure modes. Each script demonstrates a specific category of machine learning failure through minimal, reproducible examples using only NumPy and SciPy.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
pip install -r requirements.txt
```

## Scripts

| Script | Chapter | Topic |
|--------|---------|-------|
| `01_generalization_illusions.py` | Ch. 2 | PAC bounds, three-distribution gap, benchmark saturation, double descent |
| `02_shortcut_learning.py` | Ch. 3 | Spurious correlations, causal vs shortcut features, IRM |
| `03_calibration_failures.py` | Ch. 4 | ECE, reliability diagrams, temperature scaling, proper scoring rules |
| `04_distribution_shift.py` | Ch. 5 | Covariate shift, label shift, concept drift, importance weighting |
| `05_feedback_loops.py` | Ch. 6 | Performative prediction, echo chambers, self-fulfilling prophecies |
| `06_adversarial_robustness.py` | Ch. 10 | FGSM attack, linear explanation, robustness-accuracy tradeoff |
| `07_dataset_pathologies.py` | Ch. 7 | Label noise, class imbalance, selection bias, data leakage |
| `08_optimization_vs_learning.py` | Ch. 8 | Memorization, implicit regularization, sharp vs flat minima |
| `09_fairness_impossibility.py` | Ch. 16 | Demographic parity, equalized odds, impossibility theorem |
| `10_evaluation_meta_failures.py` | Ch. 12 | Multiple comparisons, Benjamini-Hochberg, seed sensitivity |
| `11_numerical_instability.py` | Ch. 19 | Catastrophic cancellation, stable softmax, vanishing gradients |
| `12_production_deployment.py` | Ch. 20 | Train-serve skew, model staleness, A/B testing pitfalls |

## Notebooks

| Notebook | Description |
|----------|-------------|
| `interactive_failure_modes.ipynb` | Guided exploration of calibration, distribution shift, fairness, and adversarial robustness. Includes "Try It" cells where you can tweak parameters and see failures emerge. |
| `diagnosing_failures_exercises.ipynb` | Hands-on exercises: detect data leakage, diagnose distribution shift, build monitoring checks, and apply multiple comparisons corrections. Includes solutions. |

## Running

Run any script directly:

```bash
python 03_calibration_failures.py
```

Run all scripts:

```bash
for f in [0-1]*.py; do echo "=== $f ===" && python "$f" && echo; done
```

Open notebooks:

```bash
pip install jupyter
jupyter notebook
```

## Dependencies

All code uses only:

- **numpy** -- all scripts
- **scipy** -- scripts 04, 06, 10, 12 and both notebooks
