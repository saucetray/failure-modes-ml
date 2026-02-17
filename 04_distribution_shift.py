"""
Chapter 5: Distribution Shift -- When the World Moves
=====================================================
Demonstrates the taxonomy of distribution shifts and their effects
on model performance. Shows importance weighting for covariate shift
correction and detection methods.

Key concepts:
  - Covariate shift (P(X) changes, P(Y|X) stable)
  - Label shift (P(Y) changes, P(X|Y) stable)
  - Concept drift (P(Y|X) changes -- the most dangerous)
  - Importance weighting correction
  - Two-sample tests for shift detection
"""

import numpy as np
from scipy import stats

np.random.seed(42)


# ---------------------------------------------------------------------------
# 1. Taxonomy of Distribution Shifts
# ---------------------------------------------------------------------------
print("=" * 70)
print("1. TAXONOMY OF DISTRIBUTION SHIFTS")
print("=" * 70)
print("""
  P(X,Y) = P(Y|X) * P(X)   [discriminative factorization]
         = P(X|Y) * P(Y)   [generative factorization]

  Covariate Shift:  P(X) changes,   P(Y|X) stable   --> Correctable via IW
  Label Shift:      P(Y) changes,   P(X|Y) stable   --> Correctable via BBSE
  Concept Drift:    P(Y|X) changes                   --> Requires new labels
""")


# ---------------------------------------------------------------------------
# 2. Covariate Shift: The Correctable Case
# ---------------------------------------------------------------------------
print("=" * 70)
print("2. COVARIATE SHIFT: IMPORTANCE WEIGHTING CORRECTION")
print("=" * 70)

# True relationship: y = sin(x) + noise (same everywhere)
def true_function(x):
    return np.sin(2 * x) + 0.3 * x

# Source distribution: X ~ N(0, 1)
n_source = 500
X_source = np.random.randn(n_source)
y_source = true_function(X_source) + np.random.randn(n_source) * 0.3

# Target distribution: X ~ N(2, 0.5) -- shifted!
n_target = 500
X_target = np.random.normal(2, 0.5, n_target)
y_target = true_function(X_target) + np.random.randn(n_target) * 0.3

print(f"Source: X ~ N(0, 1),   n = {n_source}")
print(f"Target: X ~ N(2, 0.5), n = {n_target}")
print(f"True relationship: y = sin(2x) + 0.3x + noise  [SAME in both]")

# Fit polynomial regression on source
degree = 5
X_source_poly = np.column_stack([X_source**i for i in range(degree + 1)])
w_ols = np.linalg.lstsq(X_source_poly, y_source, rcond=None)[0]

# Importance weights: p_target(x) / p_source(x)
# For known Gaussians:
def importance_weight(x, mu_s=0, sig_s=1, mu_t=2, sig_t=0.5):
    log_ps = -0.5 * ((x - mu_s) / sig_s)**2 - np.log(sig_s)
    log_pt = -0.5 * ((x - mu_t) / sig_t)**2 - np.log(sig_t)
    w = np.exp(log_pt - log_ps)
    return np.clip(w, 0, 20)  # clip for stability

weights = importance_weight(X_source)

# Weighted least squares
W = np.diag(weights)
w_iw = np.linalg.lstsq(
    X_source_poly.T @ W @ X_source_poly,
    X_source_poly.T @ W @ y_source,
    rcond=None
)[0]

# Evaluate both models on target
X_target_poly = np.column_stack([X_target**i for i in range(degree + 1)])
pred_ols = X_target_poly @ w_ols
pred_iw = X_target_poly @ w_iw

mse_ols = np.mean((pred_ols - y_target)**2)
mse_iw = np.mean((pred_iw - y_target)**2)

print(f"\nTarget MSE (standard OLS):          {mse_ols:.4f}")
print(f"Target MSE (importance-weighted):    {mse_iw:.4f}")
print(f"Improvement from IW:                 {(1 - mse_iw / mse_ols) * 100:.1f}%")

# Also evaluate on source for comparison
pred_ols_source = X_source_poly @ w_ols
pred_iw_source = X_source_poly @ w_iw
print(f"\nSource MSE (standard OLS):           {np.mean((pred_ols_source - y_source)**2):.4f}")
print(f"Source MSE (importance-weighted):     {np.mean((pred_iw_source - y_source)**2):.4f}")
print("(IW sacrifices source performance for better target performance)")


# ---------------------------------------------------------------------------
# 3. Label Shift: Changing Class Priors
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("3. LABEL SHIFT: CHANGING CLASS PRIORS")
print("=" * 70)

# Binary classification: P(X|Y=k) is fixed, P(Y) changes
# Source: 95% class 0, 5% class 1 (rare disease)
# Target: 50% class 0, 50% class 1 (outbreak!)
# Use CLOSE class distributions so the Bayes-optimal threshold shifts a lot.

def generate_label_shift_data(n, prior_1=0.05):
    y = np.random.binomial(1, prior_1, n)
    # Classes are close: P(X|Y=0) ~ N(0, 1),  P(X|Y=1) ~ N(1, 1)
    # With close means, the prior heavily influences the optimal threshold.
    X = np.where(y == 1,
                 np.random.normal(1.0, 1, n),
                 np.random.normal(0.0, 1, n))
    return X.reshape(-1, 1), y

def confusion_stats(y_true, y_pred):
    tp = ((y_true == 1) & (y_pred == 1)).sum()
    tn = ((y_true == 0) & (y_pred == 0)).sum()
    fp = ((y_true == 0) & (y_pred == 1)).sum()
    fn = ((y_true == 1) & (y_pred == 0)).sum()
    precision = tp / (tp + fp + 1e-10)
    recall = tp / (tp + fn + 1e-10)
    return tp, tn, fp, fn, precision, recall

X_src, y_src = generate_label_shift_data(4000, prior_1=0.05)
X_tgt, y_tgt = generate_label_shift_data(4000, prior_1=0.50)

# Bayes-optimal threshold for Gaussians: (mu0+mu1)/2 + sigma^2*ln(p0/p1)/(mu1-mu0)
# For source (p1=0.05): threshold = 0.5 + 1*ln(0.95/0.05)/1 = 0.5 + 2.944 = 3.44
# For target (p1=0.50): threshold = 0.5 + 1*ln(1)/1 = 0.5
source_threshold = 0.5 + np.log(0.95 / 0.05)  # ~3.44
target_threshold_opt = 0.5 + np.log(0.50 / 0.50)  # 0.5

# Deploy the source-optimal threshold on both
pred_src = (X_src[:, 0] > source_threshold).astype(int)
pred_tgt = (X_tgt[:, 0] > source_threshold).astype(int)

acc_src = np.mean(pred_src == y_src)
acc_tgt = np.mean(pred_tgt == y_tgt)

print(f"Source prior: P(Y=1) = 0.05   (rare disease)")
print(f"Target prior: P(Y=1) = 0.50   (outbreak)")
print(f"Bayes-optimal threshold for source: {source_threshold:.2f}")
print(f"Bayes-optimal threshold for target: {target_threshold_opt:.2f}")
print(f"Deployed threshold (trained on source): {source_threshold:.2f}")

print(f"\n{'Metric':<20} {'Source':>10} {'Target':>10}")
print("-" * 42)
print(f"{'Accuracy':<20} {acc_src:>10.1%} {acc_tgt:>10.1%}")

tp_s, tn_s, fp_s, fn_s, prec_s, rec_s = confusion_stats(y_src, pred_src)
tp_t, tn_t, fp_t, fn_t, prec_t, rec_t = confusion_stats(y_tgt, pred_tgt)

print(f"{'Precision':<20} {prec_s:>10.1%} {prec_t:>10.1%}")
print(f"{'Recall':<20} {rec_s:>10.1%} {rec_t:>10.1%}")
print(f"{'False Neg Rate':<20} {fn_s/(tp_s+fn_s+1e-10):>10.1%} {fn_t/(tp_t+fn_t+1e-10):>10.1%}")

print(f"\nThe threshold optimized for 5% prevalence is FAR too conservative")
print(f"for 50% prevalence. The model misses most positive cases.")

# BBSE correction
print(f"\nBBSE correction: adjust threshold for the new prior")
for new_thresh in [0.0, 0.5, 1.0, 1.5, source_threshold]:
    pred_corrected = (X_tgt[:, 0] > new_thresh).astype(int)
    acc_corr = np.mean(pred_corrected == y_tgt)
    tp_c, _, _, fn_c, _, rec_corr = confusion_stats(y_tgt, pred_corrected)
    label = " <-- source threshold" if abs(new_thresh - source_threshold) < 0.01 else ""
    label = " <-- target optimal" if abs(new_thresh - 0.5) < 0.01 else label
    print(f"  Threshold {new_thresh:.2f}: accuracy = {acc_corr:.1%}, "
          f"recall = {rec_corr:.1%}{label}")


# ---------------------------------------------------------------------------
# 4. Concept Drift: The Uncorrectable Case
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("4. CONCEPT DRIFT: WHEN THE RULES CHANGE")
print("=" * 70)

# Credit scoring: the relationship between features and default CHANGES
n = 1000

# Time period 1: income predicts repayment
X_t1 = np.random.randn(n, 2)  # [income, employment_length]
w_true_t1 = np.array([2.0, 0.5])
y_t1 = (X_t1 @ w_true_t1 + np.random.randn(n) * 0.5 > 0).astype(int)

# Time period 2: CONCEPT DRIFT -- employment length now matters more
w_true_t2 = np.array([0.5, 2.0])  # weights swap!
y_t2 = (X_t1 @ w_true_t2 + np.random.randn(n) * 0.5 > 0).astype(int)

# Fit model on period 1
X_aug = np.column_stack([np.ones(n), X_t1])
w_model = np.linalg.lstsq(X_aug, y_t1, rcond=None)[0]

pred_t1 = (X_aug @ w_model > 0.5).astype(int)
pred_t2 = (X_aug @ w_model > 0.5).astype(int)

acc_t1 = np.mean(pred_t1 == y_t1)
acc_t2 = np.mean(pred_t2 == y_t2)

print(f"Period 1 weights (true): income={w_true_t1[0]}, employment={w_true_t1[1]}")
print(f"Period 2 weights (true): income={w_true_t2[0]}, employment={w_true_t2[1]}")
print(f"Model learned:           income={w_model[1]:.2f}, employment={w_model[2]:.2f}")
print(f"\nAccuracy on Period 1: {acc_t1:.1%}")
print(f"Accuracy on Period 2: {acc_t2:.1%}  <-- CONCEPT DRIFT!")
print(f"\nThe model learned the Period 1 relationship, but in Period 2")
print(f"the MEANING of the features changed. No amount of importance")
print(f"weighting can fix this -- you need new labeled data.")


# ---------------------------------------------------------------------------
# 5. Detecting Distribution Shift: Two-Sample Tests
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("5. DETECTING SHIFT: TWO-SAMPLE TESTS")
print("=" * 70)

def maximum_mean_discrepancy(X, Y, gamma=1.0):
    """Compute MMD^2 between samples X and Y using RBF kernel."""
    n, m = len(X), len(Y)
    X = X.reshape(n, -1)
    Y = Y.reshape(m, -1)

    def rbf(A, B):
        sq_dist = np.sum(A**2, axis=1, keepdims=True) - 2 * A @ B.T + np.sum(B**2, axis=1)
        return np.exp(-gamma * sq_dist)

    K_xx = rbf(X, X)
    K_yy = rbf(Y, Y)
    K_xy = rbf(X, Y)

    mmd2 = (K_xx.sum() / (n * n) - 2 * K_xy.sum() / (n * m) + K_yy.sum() / (m * m))
    return mmd2

print(f"\nMaximum Mean Discrepancy (MMD) test for shift detection:\n")

scenarios = [
    ("No shift", np.random.randn(500), np.random.randn(500)),
    ("Mean shift (+1.0)", np.random.randn(500), np.random.randn(500) + 1.0),
    ("Variance shift (x2)", np.random.randn(500), np.random.randn(500) * 2.0),
    ("Bimodal mixture", np.random.randn(500),
     np.concatenate([np.random.randn(250) - 1.5, np.random.randn(250) + 1.5])),
]

print(f"{'Scenario':<22} {'MMD^2':>10} {'KS stat':>8} {'KS p-val':>10} {'Shift?':>8}")
print("-" * 62)

for name, X, Y in scenarios:
    mmd2 = maximum_mean_discrepancy(X, Y)
    ks_stat, ks_pval = stats.ks_2samp(X.ravel(), Y.ravel())
    detected = "YES" if ks_pval < 0.05 else "NO"
    print(f"{name:<22} {mmd2:>10.4f} {ks_stat:>8.4f} {ks_pval:>10.4f} {detected:>8}")

print("\nBoth MMD and KS tests detect distributional differences.")
print("In practice, you monitor these statistics over time windows")
print("to catch drift before model performance degrades.")
