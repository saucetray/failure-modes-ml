"""
Chapter 2: Illusions of Generalization
======================================
Demonstrates that low test error does NOT guarantee low deployment error.
A model can ace the test set (drawn from the same distribution as training)
yet fail catastrophically when the deployment distribution shifts.

Key concepts:
  - PAC learning bounds vs real-world deployment
  - Gap 1 (train -> test) is bounded by theory
  - Gap 2 (test -> deployment) is unbounded
  - VC dimension and sample complexity
"""

import numpy as np
from collections import defaultdict

np.random.seed(42)

# ---------------------------------------------------------------------------
# 1. PAC Learning: Sample Complexity for Threshold Functions (Example 2.1)
# ---------------------------------------------------------------------------
print("=" * 70)
print("1. PAC LEARNING: THRESHOLD FUNCTION SAMPLE COMPLEXITY")
print("=" * 70)

# Learning f*(x) = 1[x > theta*] on [0,1]
theta_star = 0.37
epsilon = 0.01
delta = 0.05

# VC dimension of threshold functions = 1
vc_dim = 1

# Agnostic PAC bound: n >= (d + log(1/delta)) / epsilon^2
n_agnostic = int(np.ceil((vc_dim + np.log(1 / delta)) / epsilon**2))

# Realizable PAC bound: n = O(d/eps * log(1/eps) + 1/eps * log(1/delta))
n_realizable = int(np.ceil(
    (vc_dim / epsilon) * np.log(1 / epsilon) + (1 / epsilon) * np.log(1 / delta)
))

print(f"True threshold:         theta* = {theta_star}")
print(f"Desired accuracy:       epsilon = {epsilon}")
print(f"Desired confidence:     1 - delta = {1 - delta}")
print(f"VC dimension:           d = {vc_dim}")
print(f"Realizable PAC bound:   n >= {n_realizable} samples")
print(f"Agnostic PAC bound:     n >= {n_agnostic} samples")

# Simulate learning with increasing sample sizes
print("\nSimulation: ERM on threshold functions")
print(f"{'n':>8}  {'Empirical Risk':>15}  {'True Risk':>12}  {'Bound':>12}")
print("-" * 55)

for n in [10, 50, 100, 500, 1000]:
    risks = []
    for trial in range(200):
        X = np.random.uniform(0, 1, n)
        Y = (X > theta_star).astype(int)

        # ERM: find best threshold from data
        X_sorted = np.sort(X)
        best_theta = 0.0
        best_err = n
        for i in range(n - 1):
            candidate = (X_sorted[i] + X_sorted[i + 1]) / 2
            preds = (X > candidate).astype(int)
            err = np.sum(preds != Y)
            if err < best_err:
                best_err = err
                best_theta = candidate

        # True risk = |theta_hat - theta*| (for uniform distribution)
        true_risk = abs(best_theta - theta_star)
        risks.append(true_risk)

    avg_risk = np.mean(risks)
    # VC generalization bound (loose)
    bound = np.sqrt((vc_dim * np.log(2 * n) + np.log(2 / delta)) / n)
    print(f"{n:>8}  {0.0:>15.4f}  {avg_risk:>12.4f}  {bound:>12.4f}")


# ---------------------------------------------------------------------------
# 2. The Three-Distribution Gap: Train vs Test vs Deployment
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("2. THE THREE-DISTRIBUTION GAP")
print("=" * 70)

# Use a NONLINEAR model so that deployment shift actually causes degradation.
# A polynomial model fit on training-range data extrapolates badly.

n_gap = 500
d_gap = 3

# Training data: X ~ N(0, 1)
X_train_gap = np.random.randn(n_gap, d_gap)
# True function is nonlinear: y = sin(x1) + x2^2 - x3 + noise
y_train_gap = (np.sin(3 * X_train_gap[:, 0]) + X_train_gap[:, 1]**2
               - X_train_gap[:, 2] + np.random.randn(n_gap) * 0.3)

# Fit a polynomial model (degree 3 interactions) -- overfits to training region
from itertools import combinations_with_replacement

def poly_features(X, degree=3):
    n, d = X.shape
    feats = [np.ones(n)]
    for deg in range(1, degree + 1):
        for combo in combinations_with_replacement(range(d), deg):
            feat = np.ones(n)
            for idx in combo:
                feat = feat * X[:, idx]
            feats.append(feat)
    return np.column_stack(feats)

Phi_train = poly_features(X_train_gap, degree=4)
w_poly = np.linalg.lstsq(Phi_train, y_train_gap, rcond=None)[0]

def true_fn(X):
    return np.sin(3 * X[:, 0]) + X[:, 1]**2 - X[:, 2]

print(f"\nTrue function: y = sin(3*x1) + x2^2 - x3 + noise")
print(f"Model: degree-4 polynomial ({Phi_train.shape[1]} parameters)")
print(f"\n{'Distribution':<30} {'MSE':>10} {'Status':>12}")
print("-" * 55)

gap_scenarios = [
    ("Train (i.i.d.)",       lambda: np.random.randn(1000, d_gap)),
    ("Test  (i.i.d.)",       lambda: np.random.randn(1000, d_gap)),
    ("Deploy (mean shift)",  lambda: np.random.randn(1000, d_gap) + 1.5),
    ("Deploy (wider range)", lambda: np.random.randn(1000, d_gap) * 2.5),
    ("Deploy (extrapolate)", lambda: np.random.randn(1000, d_gap) * 0.5 + 3.0),
]

for name, gen_fn in gap_scenarios:
    X_ev = gen_fn()
    y_ev = true_fn(X_ev) + np.random.randn(1000) * 0.3
    Phi_ev = poly_features(X_ev, degree=4)
    preds_ev = Phi_ev @ w_poly
    mse = np.mean((preds_ev - y_ev) ** 2)
    status = "OK" if mse < 1.0 else "DEGRADED" if mse < 10 else "CATASTROPHIC"
    print(f"{name:<30} {mse:>10.2f} {status:>12}")

print("\nKey insight: The polynomial model works fine on i.i.d. test data but")
print("DEGRADES or COLLAPSES on shifted deployment data. Gap 1 (train->test)")
print("is small; Gap 2 (test->deploy) is large and unbounded by theory.")


# ---------------------------------------------------------------------------
# 3. Benchmark Saturation: When Test Accuracy Stops Meaning Anything
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("3. BENCHMARK SATURATION")
print("=" * 70)

# Key: models are tuned to exploit benchmark-specific patterns that
# don't generalize. Use a nonlinear decision boundary.

n_bench = 500
d_bench = 8
X_bench = np.random.randn(n_bench, d_bench)
# True decision boundary is nonlinear
y_bench = ((X_bench[:, 0]**2 + X_bench[:, 1]**2 - X_bench[:, 2] * X_bench[:, 3]) > 1).astype(int)

# Fresh deployment data with slightly different feature distribution
X_deploy_bench = np.random.randn(2000, d_bench) * 1.2 + 0.3
y_deploy_bench = ((X_deploy_bench[:, 0]**2 + X_deploy_bench[:, 1]**2
                   - X_deploy_bench[:, 2] * X_deploy_bench[:, 3]) > 1).astype(int)

print("Models increasingly tuned to the benchmark:\n")
results = []
for model_id in range(1, 9):
    # Each model gets more polynomial features (more capacity to fit benchmark)
    degree = model_id
    Phi_bench = poly_features(X_bench, degree=min(degree, 3))
    # Add benchmark-specific random features (overfitting to test set structure)
    n_extra = model_id * 5
    rng_bench = np.random.RandomState(model_id)
    extra = rng_bench.randn(n_bench, n_extra) * 0.1
    Phi_bench_full = np.column_stack([Phi_bench, extra])

    w_bench = np.linalg.lstsq(Phi_bench_full, y_bench, rcond=None)[0]
    preds_test_b = (Phi_bench_full @ w_bench > 0.5).astype(int)
    test_acc = np.mean(preds_test_b == y_bench)

    # Deploy: same polynomial features, fresh random features (can't exploit them)
    Phi_dep = poly_features(X_deploy_bench, degree=min(degree, 3))
    extra_dep = rng_bench.randn(2000, n_extra) * 0.1  # different random features
    Phi_dep_full = np.column_stack([Phi_dep, extra_dep])
    preds_dep = (Phi_dep_full @ w_bench > 0.5).astype(int)
    deploy_acc = np.mean(preds_dep == y_deploy_bench)

    results.append((model_id, Phi_bench_full.shape[1], test_acc, deploy_acc))

print(f"{'Model':>6} {'#Params':>8} {'Bench Acc':>10} {'Deploy Acc':>11} {'Gap':>8}")
print("-" * 48)
for mid, np_, tacc, dacc in results:
    gap = tacc - dacc
    print(f"{mid:>6} {np_:>8} {tacc:>10.3f} {dacc:>11.3f} {gap:>8.3f}")

print("\nKey insight: Benchmark accuracy climbs steadily as models get more")
print("parameters, but deployment accuracy stalls or even drops. The models")
print("overfit to benchmark-specific patterns that don't exist in the wild.")


# ---------------------------------------------------------------------------
# 4. Double Descent: More Parameters Can Help AND Hurt
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("4. DOUBLE DESCENT PHENOMENON")
print("=" * 70)

n_train = 30
d_true = 5
X_dd = np.random.randn(n_train, d_true)
w_dd_true = np.array([3.0, -1.5, 2.0, 0.5, -2.5])
y_dd = X_dd @ w_dd_true + np.random.randn(n_train) * 0.3

X_test_dd = np.random.randn(200, d_true)
y_test_dd = X_test_dd @ w_dd_true + np.random.randn(200) * 0.3

print(f"Training samples: {n_train}, True dimensionality: {d_true}")
print(f"\n{'# Features':>11} {'Train MSE':>10} {'Test MSE':>10} {'Regime':>20}")
print("-" * 55)

for p in [3, 5, 10, 20, 29, 30, 31, 40, 60, 100]:
    # Add random features beyond the true ones
    if p <= d_true:
        Xp = X_dd[:, :p]
        Xp_test = X_test_dd[:, :p]
    else:
        extra_train = np.random.randn(n_train, p - d_true) * 0.1
        extra_test = np.random.randn(200, p - d_true) * 0.1
        Xp = np.hstack([X_dd, extra_train])
        Xp_test = np.hstack([X_test_dd, extra_test])

    # Minimum-norm OLS
    if p <= n_train:
        w_fit = np.linalg.lstsq(Xp, y_dd, rcond=None)[0]
    else:
        # Overparameterized: minimum-norm solution
        w_fit = Xp.T @ np.linalg.solve(Xp @ Xp.T + 1e-10 * np.eye(n_train), y_dd)

    train_mse = np.mean((Xp @ w_fit - y_dd) ** 2)
    test_mse = np.mean((Xp_test @ w_fit - y_test_dd) ** 2)

    if p < n_train:
        regime = "underparameterized"
    elif p == n_train:
        regime = "INTERPOLATION PEAK"
    else:
        regime = "overparameterized"

    print(f"{p:>11} {train_mse:>10.4f} {test_mse:>10.4f} {regime:>20}")

print("\nKey insight: Test error peaks near the interpolation threshold (p ~ n),")
print("then DECREASES in the overparameterized regime. Classical bias-variance")
print("tradeoff fails to predict this 'double descent' behavior.")
