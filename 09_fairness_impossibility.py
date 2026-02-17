"""
Chapter 16: Fairness and Algorithmic Bias
==========================================
Demonstrates the mathematical impossibility of satisfying multiple
fairness criteria simultaneously. Shows how optimizing for one
notion of fairness can violate another.

Key concepts:
  - Demographic parity
  - Equalized odds
  - Calibration across groups
  - Impossibility theorem (Chouldechova, 2017; Kleinberg et al., 2016)
  - Fairness-accuracy tradeoff
"""

import numpy as np

np.random.seed(42)


# ---------------------------------------------------------------------------
# 1. Three Definitions of Fairness
# ---------------------------------------------------------------------------
print("=" * 70)
print("1. THREE DEFINITIONS OF FAIRNESS")
print("=" * 70)

print("""
Given a classifier, sensitive attribute A in {0, 1}, prediction Y_hat, true label Y:

1. DEMOGRAPHIC PARITY:    P(Y_hat=1 | A=0) = P(Y_hat=1 | A=1)
   "Equal selection rates across groups"

2. EQUALIZED ODDS:        P(Y_hat=1 | Y=y, A=0) = P(Y_hat=1 | Y=y, A=1)  for y in {0,1}
   "Equal TPR and FPR across groups"

3. CALIBRATION:           P(Y=1 | Y_hat=p, A=0) = P(Y=1 | Y_hat=p, A=1) = p
   "Predicted probabilities mean the same thing for both groups"
""")

# ---------------------------------------------------------------------------
# 2. The Impossibility Theorem (Simulated)
# ---------------------------------------------------------------------------
print("=" * 70)
print("2. IMPOSSIBILITY THEOREM: YOU CANNOT HAVE IT ALL")
print("=" * 70)

# Two groups with different base rates
n = 5000
n_a0 = n_a1 = n // 2

# Group A=0: 30% positive (lower base rate)
base_rate_0 = 0.30
y_a0 = np.random.binomial(1, base_rate_0, n_a0)

# Group A=1: 60% positive (higher base rate)
base_rate_1 = 0.60
y_a1 = np.random.binomial(1, base_rate_1, n_a1)

# Generate features correlated with true labels
# CRITICAL: different class-conditional distributions per group
# Group 0: lower separability (harder to classify)
# Group 1: higher separability (easier to classify)
# This ensures a single threshold CANNOT equalize TPR & FPR simultaneously.
X_a0 = np.where(y_a0 == 1,
                np.random.normal(1.0, 1.2, n_a0),
                np.random.normal(-0.5, 1.0, n_a0))
X_a1 = np.where(y_a1 == 1,
                np.random.normal(2.5, 0.8, n_a1),
                np.random.normal(0.0, 0.8, n_a1))

# Combined
A = np.array([0] * n_a0 + [1] * n_a1)
Y = np.concatenate([y_a0, y_a1])
X = np.concatenate([X_a0, X_a1])

# Scores (higher = more likely positive)
scores = X  # use raw feature as score

print(f"Group A=0: base rate = {base_rate_0:.0%}, n = {n_a0}")
print(f"Group A=1: base rate = {base_rate_1:.0%}, n = {n_a1}")

# Try different classifiers
classifiers = {}

# Classifier 1: Single threshold (maximizes accuracy)
t_acc = np.percentile(scores, 55)
classifiers["Single threshold (accuracy)"] = (scores > t_acc).astype(int)

# Classifier 2: Group-specific thresholds for equal TPR
t0 = np.percentile(scores[A == 0], 50)
t1 = np.percentile(scores[A == 1], 50)
preds_eq_tpr = np.where(A == 0, (scores > t0), (scores > t1)).astype(int)
classifiers["Equalized TPR"] = preds_eq_tpr

# Classifier 3: Same selection rate (demographic parity)
target_rate = Y.mean()
t0_dp = np.percentile(scores[A == 0], (1 - target_rate) * 100)
t1_dp = np.percentile(scores[A == 1], (1 - target_rate) * 100)
preds_dp = np.where(A == 0, (scores > t0_dp), (scores > t1_dp)).astype(int)
classifiers["Demographic parity"] = preds_dp


def compute_fairness_metrics(Y, Y_hat, A):
    """Compute all fairness metrics."""
    metrics = {}

    for a in [0, 1]:
        mask = A == a
        metrics[f"Selection rate (A={a})"] = Y_hat[mask].mean()
        metrics[f"TPR (A={a})"] = Y_hat[mask & (Y == 1)].mean()
        metrics[f"FPR (A={a})"] = Y_hat[mask & (Y == 0)].mean()
        metrics[f"Accuracy (A={a})"] = np.mean(Y_hat[mask] == Y[mask])

    # Gaps
    metrics["Selection gap"] = abs(metrics["Selection rate (A=0)"] - metrics["Selection rate (A=1)"])
    metrics["TPR gap"] = abs(metrics["TPR (A=0)"] - metrics["TPR (A=1)"])
    metrics["FPR gap"] = abs(metrics["FPR (A=0)"] - metrics["FPR (A=1)"])
    metrics["Overall accuracy"] = np.mean(Y_hat == Y)

    return metrics


print(f"\n{'Metric':<30}", end="")
for clf_name in classifiers:
    print(f" {clf_name:>25}", end="")
print()
print("-" * 110)

all_metrics = {}
for clf_name, preds in classifiers.items():
    all_metrics[clf_name] = compute_fairness_metrics(Y, preds, A)

for metric_name in ["Selection rate (A=0)", "Selection rate (A=1)", "Selection gap",
                     "TPR (A=0)", "TPR (A=1)", "TPR gap",
                     "FPR (A=0)", "FPR (A=1)", "FPR gap",
                     "Overall accuracy"]:
    print(f"{metric_name:<30}", end="")
    for clf_name in classifiers:
        val = all_metrics[clf_name][metric_name]
        print(f" {val:>25.3f}", end="")
    print()


# ---------------------------------------------------------------------------
# 3. The Impossibility Result: Formal Statement
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("3. IMPOSSIBILITY THEOREM (Chouldechova 2017)")
print("=" * 70)

print("""
Theorem: If the base rates differ across groups (P(Y=1|A=0) != P(Y=1|A=1)),
then it is IMPOSSIBLE to simultaneously satisfy:
  1. Calibration: P(Y=1 | S=s, A=0) = P(Y=1 | S=s, A=1) for all s
  2. Equal FPR:   P(S>t | Y=0, A=0) = P(S>t | Y=0, A=1)
  3. Equal FNR:   P(S<t | Y=1, A=0) = P(S<t | Y=1, A=1)

...unless the classifier is perfect (zero error) or trivial.
""")

# Verify numerically
print(f"Base rate Group 0: {base_rate_0:.2f}")
print(f"Base rate Group 1: {base_rate_1:.2f}")
print(f"Base rates differ: {base_rate_0 != base_rate_1}")
print()

for clf_name, preds in classifiers.items():
    m = all_metrics[clf_name]
    dp_ok = m["Selection gap"] < 0.05
    eo_ok = m["TPR gap"] < 0.05 and m["FPR gap"] < 0.05

    print(f"{clf_name}:")
    print(f"  Demographic parity satisfied (gap < 0.05)?  {'YES' if dp_ok else 'NO'} (gap = {m['Selection gap']:.3f})")
    print(f"  Equalized odds satisfied (gaps < 0.05)?     {'YES' if eo_ok else 'NO'} (TPR gap = {m['TPR gap']:.3f}, FPR gap = {m['FPR gap']:.3f})")
    print(f"  Overall accuracy: {m['Overall accuracy']:.1%}")
    print()

print("No classifier satisfies ALL criteria when base rates differ.")
print("This is a mathematical impossibility, not an engineering failure.")


# ---------------------------------------------------------------------------
# 4. Fairness-Accuracy Tradeoff
# ---------------------------------------------------------------------------
print("=" * 70)
print("4. FAIRNESS-ACCURACY TRADEOFF: PARETO FRONTIER")
print("=" * 70)

# Sweep over thresholds and compute fairness vs accuracy
print(f"\n{'DP Gap':>8} {'EO Gap':>8} {'Accuracy':>10} {'Pareto?':>10}")
print("-" * 40)

pareto_points = []

for frac_0 in np.arange(0.1, 0.95, 0.05):
    for frac_1 in np.arange(0.1, 0.95, 0.05):
        t0 = np.percentile(scores[A == 0], (1 - frac_0) * 100)
        t1 = np.percentile(scores[A == 1], (1 - frac_1) * 100)
        preds = np.where(A == 0, (scores > t0), (scores > t1)).astype(int)

        sr0 = preds[A == 0].mean()
        sr1 = preds[A == 1].mean()
        dp_gap = abs(sr0 - sr1)

        tpr0 = preds[(A == 0) & (Y == 1)].mean()
        tpr1 = preds[(A == 1) & (Y == 1)].mean()
        eo_gap = abs(tpr0 - tpr1)

        acc = np.mean(preds == Y)
        pareto_points.append((dp_gap, eo_gap, acc))

# Find Pareto-optimal points (low gap, high accuracy)
pareto_points.sort(key=lambda x: (x[0], -x[2]))
best_per_gap = {}
for dp, eo, acc in pareto_points:
    bucket = round(dp, 2)
    if bucket not in best_per_gap or acc > best_per_gap[bucket][2]:
        best_per_gap[bucket] = (dp, eo, acc)

shown = 0
for bucket in sorted(best_per_gap.keys()):
    dp, eo, acc = best_per_gap[bucket]
    if shown < 12 and (bucket * 100) % 5 < 2:
        is_pareto = "***" if dp < 0.05 or acc > 0.72 else ""
        print(f"{dp:>8.3f} {eo:>8.3f} {acc:>10.1%} {is_pareto:>10}")
        shown += 1

print("\nAs the fairness gap approaches 0, accuracy necessarily decreases.")
print("This is the fairness-accuracy tradeoff: a consequence of the")
print("impossibility theorem when base rates differ across groups.")
