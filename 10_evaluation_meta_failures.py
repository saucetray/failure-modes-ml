"""
Chapter 12: Evaluation and Meta-Failures
=========================================
Demonstrates how our evaluation methodology itself can fail.
Multiple hypothesis testing, seed sensitivity, and p-hacking
can lead us to believe models are better than they are.

Key concepts:
  - Multiple comparisons (FWER explosion)
  - Benjamini-Hochberg correction
  - Seed sensitivity / random seed bias
  - Positive predictive value of ML experiments
  - Leaderboard overfitting
"""

import numpy as np
from scipy import stats

np.random.seed(42)


# ---------------------------------------------------------------------------
# 1. Multiple Comparisons: The FWER Explosion (from Example 12.1)
# ---------------------------------------------------------------------------
print("=" * 70)
print("1. FAMILYWISE ERROR RATE: FALSE DISCOVERIES MULTIPLY")
print("=" * 70)

print("""
If you run m independent tests at significance level alpha = 0.05:
  FWER = 1 - (1 - alpha)^m

With 20 tests, there's a 64% chance of at least one false positive!
""")

alpha = 0.05
print(f"{'# Tests (m)':>12} {'FWER':>8} {'Expected false positives':>25}")
print("-" * 48)

for m in [1, 5, 10, 20, 50, 100]:
    fwer = 1 - (1 - alpha)**m
    expected_fp = m * alpha
    print(f"{m:>12} {fwer:>8.2%} {expected_fp:>25.1f}")

# Simulate: cherry-pick the "best" of 20 identical models on a test set
print(f"\nSimulation: cherry-pick the best of 20 IDENTICAL models on a test set")
print(f"Then check if it looks 'significantly' better than the true accuracy.\n")

n_test = 200
true_acc = 0.75
n_experiments = 1000
n_models = 20

# Without cherry-picking: one model tested once
single_significant = 0
# With cherry-picking: best of 20 models
cherry_significant = 0

for exp in range(n_experiments):
    # All 20 models have SAME true accuracy = 0.75
    test_accs = np.random.binomial(n_test, true_acc, n_models) / n_test

    # Single model (no cherry-picking)
    se = np.sqrt(true_acc * (1 - true_acc) / n_test)
    z_single = (test_accs[0] - true_acc) / se
    if 1 - stats.norm.cdf(z_single) < 0.05:
        single_significant += 1

    # Best of 20 (cherry-picked)
    z_best = (test_accs.max() - true_acc) / se
    if 1 - stats.norm.cdf(z_best) < 0.05:
        cherry_significant += 1

print(f"Single model: {single_significant}/{n_experiments} ({single_significant/n_experiments:.0%}) "
      f"appear significantly better  (expected: ~5%)")
print(f"Best of 20:   {cherry_significant}/{n_experiments} ({cherry_significant/n_experiments:.0%}) "
      f"appear significantly better  (INFLATED by cherry-picking)")
print(f"\nCherry-picking the best of 20 turns a 5% false positive rate into")
print(f"a ~{cherry_significant/n_experiments:.0%} false positive rate. This is the multiple comparisons problem.")


# ---------------------------------------------------------------------------
# 2. Benjamini-Hochberg Correction
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("2. BENJAMINI-HOCHBERG CORRECTION FOR MULTIPLE TESTING")
print("=" * 70)

# Generate p-values: 3 true discoveries among 20 tests
n_tests = 20
n_true = 3
p_values = np.concatenate([
    np.random.uniform(0.0001, 0.003, n_true),  # true effects (very small p)
    np.random.uniform(0.0, 1.0, n_tests - n_true)  # nulls (uniform under H0)
])
np.random.shuffle(p_values)

# Sort for BH procedure
sorted_idx = np.argsort(p_values)
sorted_p = p_values[sorted_idx]

fdr = 0.05  # target false discovery rate

print(f"{'Rank':>5} {'p-value':>10} {'BH threshold':>13} {'Reject?':>8} {'Bonferroni':>11}")
print("-" * 51)

bh_rejected = 0
for i, (idx, p) in enumerate(zip(sorted_idx, sorted_p)):
    rank = i + 1
    bh_thresh = fdr * rank / n_tests
    bonf_thresh = alpha / n_tests
    reject_bh = p <= bh_thresh
    reject_bonf = p <= bonf_thresh

    if reject_bh:
        bh_rejected = rank

    marker = ""
    if rank <= 6 or reject_bh or reject_bonf:
        print(f"{rank:>5} {p:>10.4f} {bh_thresh:>13.4f} "
              f"{'YES' if reject_bh else 'no':>8} "
              f"{'YES' if reject_bonf else 'no':>11}")

print(f"\nBH rejects hypotheses 1 through {bh_rejected} (the largest k where p_k <= k*FDR/m)")
print(f"Bonferroni threshold: {alpha / n_tests:.4f} (very conservative)")
print(f"BH controls the False Discovery Rate at {fdr:.0%}, allowing more true discoveries.")


# ---------------------------------------------------------------------------
# 3. Random Seed Sensitivity
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("3. RANDOM SEED SENSITIVITY: HOW MUCH DOES THE SEED MATTER?")
print("=" * 70)

# Train the "same" model with different seeds
n_train_seed = 200
n_test_seed = 500
d = 10
n_seeds = 50

# Fixed data
X_tr = np.random.randn(n_train_seed, d)
w_true_seed = np.random.randn(d)
y_tr = (X_tr @ w_true_seed > 0).astype(float)

X_te = np.random.randn(n_test_seed, d)
y_te = (X_te @ w_true_seed > 0).astype(float)

seed_accuracies = []

for seed in range(n_seeds):
    rng = np.random.RandomState(seed)

    # Add random noise to features (simulating initialization/augmentation randomness)
    X_noisy = X_tr + rng.randn(n_train_seed, d) * 0.1

    # Fit
    X_aug = np.column_stack([np.ones(n_train_seed), X_noisy])
    w = np.linalg.lstsq(X_aug, y_tr, rcond=None)[0]

    # Evaluate
    X_te_aug = np.column_stack([np.ones(n_test_seed), X_te])
    preds = (X_te_aug @ w > 0.5).astype(int)
    acc = np.mean(preds == y_te)
    seed_accuracies.append(acc)

seed_accuracies = np.array(seed_accuracies)
print(f"\nAccuracy over {n_seeds} random seeds:")
print(f"  Mean:   {seed_accuracies.mean():.3f}")
print(f"  Std:    {seed_accuracies.std():.3f}")
print(f"  Min:    {seed_accuracies.min():.3f}")
print(f"  Max:    {seed_accuracies.max():.3f}")
print(f"  Range:  {seed_accuracies.max() - seed_accuracies.min():.3f}")
print(f"\n  If you report only the best seed: {seed_accuracies.max():.3f}")
print(f"  Actual expected performance:       {seed_accuracies.mean():.3f}")
print(f"  Seed bias (best - mean):           {seed_accuracies.max() - seed_accuracies.mean():.3f} "
      f"({(seed_accuracies.max() - seed_accuracies.mean()) / seed_accuracies.mean() * 100:.1f}%)")

print(f"\nReporting only the best seed inflates performance by "
      f"~{(seed_accuracies.max() - seed_accuracies.mean()) * 100:.1f} percentage points.")


# ---------------------------------------------------------------------------
# 4. Positive Predictive Value of ML Papers
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("4. POSITIVE PREDICTIVE VALUE: ARE PUBLISHED RESULTS REAL?")
print("=" * 70)

print("""
PPV = P(true improvement | reported as improvement)

Using Bayesian reasoning:
  PPV = (1 - beta) * pi / ((1 - beta) * pi + alpha * (1 - pi))

Where:
  pi    = prior probability that a method truly improves over baseline
  alpha = false positive rate (significance level)
  beta  = false negative rate (1 - power)
""")

alpha_ppv = 0.05
print(f"Significance level: alpha = {alpha_ppv}")
print(f"\n{'Prior (pi)':>11} {'Power':>7} {'PPV':>7} {'Interpretation':>30}")
print("-" * 60)

for pi, power, context in [
    (0.50, 0.80, "Plausible hypothesis"),
    (0.10, 0.80, "Speculative hypothesis"),
    (0.10, 0.50, "Speculative + underpowered"),
    (0.01, 0.80, "Long shot"),
    (0.01, 0.50, "Long shot + underpowered"),
    (0.50, 0.80, "Standard ML paper"),
]:
    beta = 1 - power
    ppv = (1 - beta) * pi / ((1 - beta) * pi + alpha_ppv * (1 - pi))
    print(f"{pi:>11.2f} {power:>7.2f} {ppv:>7.1%} {context:>30}")

print(f"\nFor speculative methods (pi=0.10) with typical power (0.80),")
print(f"only ~64% of 'significant' results represent true improvements.")
print(f"The majority of surprising ML results may not replicate.")


# ---------------------------------------------------------------------------
# 5. Leaderboard Overfitting
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("5. LEADERBOARD OVERFITTING: ADAPTIVE DATA ANALYSIS")
print("=" * 70)

# The more times you query a fixed test set, the more you overfit to it
# Key: use a SMALL test set so overfitting is visible
n_test_lb = 100
d_lb = 8
X_test_lb = np.random.randn(n_test_lb, d_lb)
w_true_lb = np.random.randn(d_lb) * 0.5
y_test_lb = (X_test_lb @ w_true_lb > 0).astype(int)

print(f"\nSimulating 1000 submissions to a fixed leaderboard (n_test={n_test_lb}):\n")
print(f"{'Submission':>11} {'Test Acc':>10} {'True Gen Acc':>13} {'Gap':>8}")
print("-" * 46)

best_test_acc = 0
n_submissions = 1000

# Track best score found so far (what leaderboard shows)
milestones = [1, 5, 10, 50, 100, 200, 500, 1000]

for sub in range(1, n_submissions + 1):
    # Each submission: model with some signal + noise
    w_sub = w_true_lb * 0.3 + np.random.randn(d_lb) * 0.7
    preds = (X_test_lb @ w_sub > 0).astype(int)
    test_acc = np.mean(preds == y_test_lb)

    # True generalization on fresh data
    X_fresh = np.random.randn(5000, d_lb)
    y_fresh = (X_fresh @ w_true_lb > 0).astype(int)
    gen_acc = np.mean((X_fresh @ w_sub > 0).astype(int) == y_fresh)

    if test_acc > best_test_acc:
        best_test_acc = test_acc
        best_gen_acc = gen_acc
        best_sub = sub

    if sub in milestones:
        gap = best_test_acc - best_gen_acc
        print(f"{sub:>11} {best_test_acc:>10.3f} {best_gen_acc:>13.3f} {gap:>8.3f}")

print(f"\nAfter {n_submissions} submissions, the leaderboard shows {best_test_acc:.1%}")
print(f"but true generalization is only {best_gen_acc:.1%} (gap = {best_test_acc - best_gen_acc:.1%}).")
print(f"Each submission that 'peeks' at the test set degrades its validity.")
