"""
Chapter 8: When Optimization Diverges from Learning
====================================================
Demonstrates that minimizing a loss function is NOT the same as learning.
Models can perfectly fit the training data while learning nothing useful.

Key concepts:
  - Memorization vs generalization
  - Implicit regularization of gradient descent
  - Double descent and interpolation threshold
  - Loss landscape geometry (sharp vs flat minima)
  - Gradient starvation
"""

import numpy as np

np.random.seed(42)


# ---------------------------------------------------------------------------
# 1. Memorization: Perfect Training Loss, Zero Understanding
# ---------------------------------------------------------------------------
print("=" * 70)
print("1. MEMORIZATION vs GENERALIZATION")
print("=" * 70)

n_train = 50
d = 2

# True pattern: simple linear boundary
X_train = np.random.randn(n_train, d)
y_train = (X_train[:, 0] + X_train[:, 1] > 0).astype(float)

# Now add random label noise (30% of labels flipped)
noise_mask = np.random.rand(n_train) < 0.30
y_noisy = y_train.copy()
y_noisy[noise_mask] = 1 - y_noisy[noise_mask]

print(f"Training data: {n_train} samples, {noise_mask.sum()} labels corrupted (30%)")
print(f"\nFitting models of increasing complexity:\n")

print(f"{'Degree':>7} {'# Params':>9} {'Train MSE':>10} {'Test MSE':>10} "
      f"{'Status':>18}")
print("-" * 58)

X_test = np.random.randn(1000, d)
y_test = (X_test[:, 0] + X_test[:, 1] > 0).astype(float)

for degree in [1, 2, 3, 5, 10, 20]:
    # Polynomial features
    features_train = []
    features_test = []
    for i in range(degree + 1):
        for j in range(degree + 1 - i):
            features_train.append(X_train[:, 0]**i * X_train[:, 1]**j)
            features_test.append(X_test[:, 0]**i * X_test[:, 1]**j)

    Phi_train = np.column_stack(features_train)
    Phi_test = np.column_stack(features_test)
    n_params = Phi_train.shape[1]

    # Fit on NOISY labels
    if n_params <= n_train:
        w = np.linalg.lstsq(Phi_train, y_noisy, rcond=None)[0]
    else:
        # Minimum norm solution
        w = Phi_train.T @ np.linalg.solve(
            Phi_train @ Phi_train.T + 1e-10 * np.eye(n_train), y_noisy)

    train_mse = np.mean((Phi_train @ w - y_noisy)**2)
    pred_test = np.clip(Phi_test @ w, 0, 1)
    test_mse = np.mean((pred_test - y_test)**2)

    if train_mse < 0.01 and test_mse > 0.3:
        status = "MEMORIZED"
    elif test_mse < 0.15:
        status = "generalizes"
    else:
        status = "underfitting"

    print(f"{degree:>7} {n_params:>9} {train_mse:>10.4f} {test_mse:>10.4f} "
          f"{status:>18}")

print("\nHigh-degree polynomials achieve near-zero training loss by MEMORIZING")
print("the noise. They fit every corrupted label perfectly while performing")
print("terribly on clean test data.")


# ---------------------------------------------------------------------------
# 2. Implicit Regularization: Why GD Doesn't Always Memorize
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("2. IMPLICIT REGULARIZATION OF GRADIENT DESCENT")
print("=" * 70)

# Overparameterized linear regression: d >> n
n, d_big = 30, 200

X_ov = np.random.randn(n, d_big)
w_true = np.zeros(d_big)
w_true[:5] = np.array([3, -2, 1.5, -1, 0.5])  # sparse ground truth
y_ov = X_ov @ w_true + np.random.randn(n) * 0.1

# Many solutions interpolate the data. Which does GD find?

# Gradient descent (initialized at 0)
w_gd = np.zeros(d_big)
lr = 0.001
losses_gd = []
for step in range(3000):
    grad = X_ov.T @ (X_ov @ w_gd - y_ov) / n
    w_gd -= lr * grad
    if step % 500 == 0:
        losses_gd.append(np.mean((X_ov @ w_gd - y_ov)**2))

# Minimum-norm solution (what GD converges to for linear models)
w_minnorm = X_ov.T @ np.linalg.solve(X_ov @ X_ov.T, y_ov)

# Random interpolating solution
# Find any solution, then add null-space component
w_random = np.linalg.lstsq(X_ov, y_ov, rcond=None)[0]
null_component = np.random.randn(d_big)
null_component -= X_ov.T @ np.linalg.solve(X_ov @ X_ov.T, X_ov @ null_component)
w_random += null_component * 5  # large null-space component

print(f"Setup: n={n} samples, d={d_big} parameters (overparameterized)")
print(f"True weight sparsity: {np.sum(np.abs(w_true) > 0.01)} nonzero out of {d_big}")
print(f"\n{'Solution':<25} {'||w||_2':>10} {'Train MSE':>10} {'# Large weights':>16}")
print("-" * 65)

for name, w in [("GD from zero", w_gd),
                ("Min-norm (GD limit)", w_minnorm),
                ("Random interpolation", w_random)]:
    train_mse = np.mean((X_ov @ w - y_ov)**2)
    w_norm = np.linalg.norm(w)
    n_large = np.sum(np.abs(w) > 0.1)
    print(f"{name:<25} {w_norm:>10.3f} {train_mse:>10.6f} {n_large:>16}")

print(f"\nGD finds the MINIMUM-NORM interpolating solution. This implicit")
print(f"regularization is why overparameterized models can generalize --")
print(f"but it's a fragile property that depends on the optimization path.")


# ---------------------------------------------------------------------------
# 3. Sharp vs Flat Minima
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("3. SHARP vs FLAT MINIMA: GENERALIZATION GEOMETRY")
print("=" * 70)

print("""
Sharp minimum: small perturbation to weights -> large loss increase
Flat minimum:  small perturbation to weights -> small loss change

Flat minima tend to generalize better because they are robust to the
noise inherent in using finite training data.
""")

# In overparameterized models (d >> n), infinitely many solutions
# interpolate the training data. They differ in their SHARPNESS.
# Key: minimum-norm solution (flat) vs inflated-norm solution (sharp).

n_sm, d_sm = 30, 100  # overparameterized: d >> n
X_sm = np.random.randn(n_sm, d_sm)
w_true_sm = np.zeros(d_sm)
w_true_sm[:5] = [2, -1, 0.5, -0.3, 0.1]
y_sm = X_sm @ w_true_sm + np.random.randn(n_sm) * 0.5

X_test_sm = np.random.randn(500, d_sm)
y_test_sm = X_test_sm @ w_true_sm + np.random.randn(500) * 0.5

# FLAT minimum: minimum-norm interpolating solution (what GD finds)
w_flat = X_sm.T @ np.linalg.solve(X_sm @ X_sm.T + 1e-10 * np.eye(n_sm), y_sm)

# SHARP minimum: same training predictions + large null-space component
# The null-space component doesn't affect training loss but inflates ||w||
null_comp = np.random.randn(d_sm)
null_comp -= X_sm.T @ np.linalg.solve(X_sm @ X_sm.T, X_sm @ null_comp)
null_comp /= np.linalg.norm(null_comp)
w_sharp_m = w_flat + null_comp * 8  # inflate norm with null-space direction

train_loss_flat = np.mean((X_sm @ w_flat - y_sm)**2)
train_loss_sharp = np.mean((X_sm @ w_sharp_m - y_sm)**2)
test_loss_flat = np.mean((X_test_sm @ w_flat - y_test_sm)**2)
test_loss_sharp = np.mean((X_test_sm @ w_sharp_m - y_test_sm)**2)

print(f"Both solutions interpolate training data (same training loss):")
print(f"  Flat  ||w|| = {np.linalg.norm(w_flat):.2f},  train loss = {train_loss_flat:.4f},  test loss = {test_loss_flat:.4f}")
print(f"  Sharp ||w|| = {np.linalg.norm(w_sharp_m):.2f},  train loss = {train_loss_sharp:.4f},  test loss = {test_loss_sharp:.4f}")
print(f"\nSensitivity to weight perturbation (simulating deployment noise):\n")

print(f"{'Perturbation':>13} {'Loss (flat)':>12} {'Loss (sharp)':>13} {'Sharp/Flat':>11}")
print("-" * 53)

for eps in [0.0, 0.01, 0.05, 0.1, 0.2, 0.5]:
    losses_flat = []
    losses_sharp = []
    for _ in range(200):
        perturbation = np.random.randn(d_sm) * eps
        losses_flat.append(np.mean((X_test_sm @ (w_flat + perturbation) - y_test_sm)**2))
        losses_sharp.append(np.mean((X_test_sm @ (w_sharp_m + perturbation) - y_test_sm)**2))

    ratio = np.mean(losses_sharp) / max(np.mean(losses_flat), 1e-10)
    print(f"{eps:>13.2f} {np.mean(losses_flat):>12.4f} {np.mean(losses_sharp):>13.4f} {ratio:>11.1f}x")

print(f"\nBoth solutions fit the training data equally well, but the sharp")
print(f"minimum is much more sensitive to perturbation AND generalizes worse.")
print(f"GD's implicit bias toward flat minima is why overparameterized models")
print(f"can generalize despite having capacity to memorize.")


# ---------------------------------------------------------------------------
# 4. Gradient Starvation: Some Features Never Get Learned
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("4. GRADIENT STARVATION: DOMINANT FEATURES STARVE OTHERS")
print("=" * 70)

# When one feature provides a strong signal, gradient descent may
# never learn the weaker (but still useful) feature

n = 500
d = 3

# Feature 1: strong signal (y depends heavily on it)
# Feature 2: weak but useful signal
# Feature 3: noise
X_gs = np.random.randn(n, d)
y_gs = 3.0 * X_gs[:, 0] + 0.3 * X_gs[:, 1] + np.random.randn(n) * 0.5

# Track weight evolution during gradient descent
w = np.zeros(d)
lr = 0.005
history = []

for step in range(2001):
    pred = X_gs @ w
    grad = X_gs.T @ (pred - y_gs) / n
    w -= lr * grad
    if step % 200 == 0:
        loss = np.mean((pred - y_gs)**2)
        history.append((step, w.copy(), loss))

print(f"True weights: [3.0, 0.3, 0.0]")
print(f"\n{'Step':>5} {'w[0] (strong)':>14} {'w[1] (weak)':>12} "
      f"{'w[2] (noise)':>13} {'Loss':>8}")
print("-" * 56)

for step, w_snap, loss in history:
    print(f"{step:>5} {w_snap[0]:>14.4f} {w_snap[1]:>12.4f} "
          f"{w_snap[2]:>13.4f} {loss:>8.4f}")

print(f"\nThe strong feature (w[0]) is learned quickly. The weak feature")
print(f"(w[1]) is learned MUCH more slowly because once w[0] reduces the")
print(f"loss, gradients w.r.t. w[1] become tiny. In deep networks, this")
print(f"'gradient starvation' can prevent entire feature branches from")
print(f"being learned.")


# ---------------------------------------------------------------------------
# 5. Loss ≠ Metric: Optimizing the Wrong Thing
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("5. LOSS != METRIC: OPTIMIZING THE WRONG OBJECTIVE")
print("=" * 70)

# Common: minimize MSE but evaluate with accuracy
# The optimal MSE solution is NOT the optimal accuracy solution

n = 1000
X_lm = np.random.randn(n, 3)
# Probabilities depend on features
logits = X_lm @ np.array([1.0, -0.5, 0.3])
probs = 1 / (1 + np.exp(-logits))
y_lm = np.random.binomial(1, probs)

# Fit MSE regression
X_aug_lm = np.column_stack([np.ones(n), X_lm])
w_mse = np.linalg.lstsq(X_aug_lm, y_lm, rcond=None)[0]

# Different thresholds optimize different metrics
print(f"\n{'Threshold':>10} {'Accuracy':>10} {'F1':>8} {'Precision':>11} {'Recall':>8}")
print("-" * 51)

best_acc, best_f1 = 0, 0
best_acc_t, best_f1_t = 0.5, 0.5

for threshold in np.arange(0.1, 0.9, 0.05):
    preds = (X_aug_lm @ w_mse > threshold).astype(int)
    tp = ((preds == 1) & (y_lm == 1)).sum()
    fp = ((preds == 1) & (y_lm == 0)).sum()
    fn = ((preds == 0) & (y_lm == 1)).sum()

    acc = np.mean(preds == y_lm)
    precision = tp / (tp + fp + 1e-10)
    recall = tp / (tp + fn + 1e-10)
    f1 = 2 * precision * recall / (precision + recall + 1e-10)

    if acc > best_acc:
        best_acc, best_acc_t = acc, threshold
    if f1 > best_f1:
        best_f1, best_f1_t = f1, threshold

    if abs(threshold - 0.3) < 0.03 or abs(threshold - 0.5) < 0.03 or abs(threshold - 0.7) < 0.03:
        print(f"{threshold:>10.2f} {acc:>10.1%} {f1:>8.3f} {precision:>11.3f} {recall:>8.3f}")

print(f"\nBest accuracy at threshold = {best_acc_t:.2f} (acc = {best_acc:.1%})")
print(f"Best F1 at threshold = {best_f1_t:.2f} (F1 = {best_f1:.3f})")
print(f"\nThe threshold that maximizes accuracy is NOT the same as the one")
print(f"that maximizes F1. The loss function (MSE) optimizes neither directly.")
print(f"Your evaluation metric and your loss function may disagree.")
