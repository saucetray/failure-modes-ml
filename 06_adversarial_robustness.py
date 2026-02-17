"""
Chapter 10: Adversarial Robustness
===================================
Demonstrates that neural networks are vulnerable to tiny perturbations.
Small, imperceptible changes can flip classifications with high confidence.

Key concepts:
  - FGSM (Fast Gradient Sign Method) attack
  - The linear explanation of adversarial examples
  - Adversarial vulnerability scales with dimension
  - Robustness-accuracy tradeoff
  - Certified defense via randomized smoothing
"""

import numpy as np

np.random.seed(42)


# ---------------------------------------------------------------------------
# 1. The Linear Explanation (Theorem 10.1 from the book)
# ---------------------------------------------------------------------------
print("=" * 70)
print("1. THE LINEAR EXPLANATION: WHY ADVERSARIAL EXAMPLES EXIST")
print("=" * 70)

print("""
For a linear classifier f(x) = sign(w^T x + b):
  - Adversarial perturbation: delta = -epsilon * y * sign(w)
  - Effect on output: w^T delta = -epsilon * y * ||w||_1
  - Fooled when: epsilon * ||w||_1 > margin m

The effect scales with ||w||_1, which grows with dimension!
""")

# Demonstrate scaling with dimension
print(f"{'Dimension d':>12} {'||w||_1':>10} {'Margin m':>10} "
      f"{'Min epsilon':>12} {'Vulnerable?':>12}")
print("-" * 60)

for d in [10, 100, 1000, 10000, 100000]:
    # Random weight vector with typical entry magnitude ~0.1
    w = np.random.randn(d) * 0.1
    w_l1 = np.sum(np.abs(w))

    # Generate a point and compute margin
    x = np.random.randn(d)
    margin = abs(w @ x)

    # Minimum epsilon to fool
    min_eps = margin / w_l1

    vulnerable = "YES" if min_eps < 0.01 else "marginal" if min_eps < 0.1 else "no"
    print(f"{d:>12} {w_l1:>10.1f} {margin:>10.3f} "
          f"{min_eps:>12.6f} {vulnerable:>12}")

print("\nAs dimension increases, ||w||_1 grows as O(d) while the margin")
print("stays roughly constant. The minimum perturbation to fool the")
print("classifier shrinks to ZERO in high dimensions.")


# ---------------------------------------------------------------------------
# 2. FGSM Attack on a Simple Neural Network
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("2. FGSM ATTACK: FAST GRADIENT SIGN METHOD")
print("=" * 70)

# Simple 2-layer network for binary classification
class SimpleNet:
    def __init__(self, d, hidden=32):
        # Xavier initialization
        self.W1 = np.random.randn(d, hidden) * np.sqrt(2.0 / d)
        self.b1 = np.zeros(hidden)
        self.W2 = np.random.randn(hidden, 1) * np.sqrt(2.0 / hidden)
        self.b2 = np.zeros(1)

    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.h1 = np.maximum(self.z1, 0)  # ReLU
        self.logit = (self.h1 @ self.W2 + self.b2).squeeze()
        return 1 / (1 + np.exp(-np.clip(self.logit, -20, 20)))

    def input_gradient(self, X, y):
        """Compute gradient of loss w.r.t. input X."""
        prob = self.forward(X)
        dl_dlogit = (prob - y).reshape(-1, 1)
        dl_dh1 = dl_dlogit * self.W2.T
        dl_dz1 = dl_dh1 * (self.z1 > 0).astype(float)
        dl_dX = dl_dz1 @ self.W1.T
        return dl_dX

    def train(self, X, y, lr=0.01, epochs=200):
        """Train the network with gradient descent."""
        n = len(y)
        for epoch in range(epochs):
            # Forward
            prob = self.forward(X)
            # Backward
            dl_dlogit = (prob - y).reshape(-1, 1)
            dl_dW2 = self.h1.T @ dl_dlogit / n
            dl_db2 = dl_dlogit.mean(axis=0)
            dl_dh1 = dl_dlogit * self.W2.T
            dl_dz1 = dl_dh1 * (self.z1 > 0).astype(float)
            dl_dW1 = X.T @ dl_dz1 / n
            dl_db1 = dl_dz1.mean(axis=0)
            # Update
            self.W2 -= lr * dl_dW2
            self.b2 -= lr * dl_db2
            self.W1 -= lr * dl_dW1
            self.b1 -= lr * dl_db1


d = 20
n = 800

# Generate linearly separable data
X = np.random.randn(n, d)
w_true_fgsm = np.zeros(d)
w_true_fgsm[:5] = [2.0, -1.5, 1.0, -0.8, 0.6]
y_true = (X @ w_true_fgsm > 0).astype(float)

# Train the network to high accuracy FIRST
net = SimpleNet(d, hidden=64)
net.train(X, y_true, lr=0.05, epochs=500)

# Verify clean accuracy
probs_clean = net.forward(X)
preds_clean = (probs_clean > 0.5).astype(int)
clean_acc = np.mean(preds_clean == y_true)
print(f"Trained network clean accuracy: {clean_acc:.1%}")

# FGSM attack
print(f"\n{'Epsilon':>8} {'Clean Acc':>10} {'Adv Acc':>10} {'Flip Rate':>10} "
      f"{'Avg L-inf':>10}")
print("-" * 53)

for epsilon in [0.0, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0]:
    grad = net.input_gradient(X, y_true)
    delta = epsilon * np.sign(grad)
    X_adv = X + delta

    probs_adv = net.forward(X_adv)
    preds_adv = (probs_adv > 0.5).astype(int)
    adv_acc = np.mean(preds_adv == y_true)
    flip_rate = np.mean(preds_adv != preds_clean)

    print(f"{epsilon:>8.2f} {clean_acc:>10.1%} {adv_acc:>10.1%} "
          f"{flip_rate:>10.1%} {epsilon:>10.2f}")

print("\nThe network achieves high clean accuracy, but FGSM perturbations")
print("of epsilon=0.1 (imperceptible) already flip many predictions.")


# ---------------------------------------------------------------------------
# 3. Adversarial Training: The Robustness-Accuracy Tradeoff
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("3. ROBUSTNESS-ACCURACY TRADEOFF")
print("=" * 70)

print("""
Theorem (Tsipras et al., 2019): For certain data distributions,
any classifier must sacrifice standard accuracy to achieve adversarial
robustness. You CANNOT have both simultaneously.

The key idea: the Bayes-optimal standard classifier uses ALL features,
including non-robust ones. A robust classifier must IGNORE features
that are useful but easily perturbed, losing standard accuracy.
""")

# Demonstration: features with different robustness properties
n_ro = 2000
d_ro = 20

# Generate data where y depends on ALL features
X_ro = np.random.randn(n_ro, d_ro)
w_true_ro = np.random.randn(d_ro) * 0.5
y_ro = (X_ro @ w_true_ro > 0).astype(int)

# Standard classifier: uses all features (best standard accuracy)
# Robust classifier: uses only features with large weight (ignores small ones)
epsilon_ro = 0.3

print(f"{'# Features Used':>16} {'Std Acc':>9} {'Robust Acc':>11} {'(eps=0.3)':>10}")
print("-" * 50)

# Sort features by |weight| magnitude
sorted_features = np.argsort(-np.abs(w_true_ro))

for k in [d_ro, 15, 10, 7, 5, 3, 1]:
    # Use only top-k features by importance
    selected = sorted_features[:k]
    w_k = np.zeros(d_ro)
    w_k[selected] = w_true_ro[selected]

    # Standard accuracy
    preds_std = (X_ro @ w_k > 0).astype(int)
    std_acc = np.mean(preds_std == y_ro)

    # Robust accuracy: adversary perturbs each feature by epsilon in worst direction
    # Worst-case perturbation: delta_i = -epsilon * sign(w_i * x_i) for each active feature
    # This reduces the margin by epsilon * ||w_k||_1
    margins = y_ro * 2 - 1  # convert {0,1} to {-1,+1}
    decision_values = X_ro @ w_k
    # After adversarial perturbation, margin shrinks by epsilon * ||w_k||_1
    w_k_l1 = np.sum(np.abs(w_k))
    adversarial_margins = margins * decision_values - epsilon_ro * w_k_l1
    robust_correct = adversarial_margins > 0
    robust_acc = np.mean(robust_correct)

    print(f"{k:>16} {std_acc:>9.1%} {robust_acc:>11.1%}")

print(f"\nUsing ALL {d_ro} features gives best standard accuracy but worst robust accuracy")
print(f"(more features = larger ||w||_1 = easier to attack).")
print(f"Using fewer features improves robustness but sacrifices standard accuracy.")
print(f"This is the fundamental robustness-accuracy tradeoff.")


# ---------------------------------------------------------------------------
# 4. Certified Defense: Randomized Smoothing
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("4. CERTIFIED DEFENSE: RANDOMIZED SMOOTHING")
print("=" * 70)

print("""
Randomized smoothing provides PROVABLE robustness guarantees.
Instead of classifying x directly, classify the majority vote
over Gaussian perturbations of x.

Certified radius: R = (sigma / 2) * (Phi^{-1}(pA) - Phi^{-1}(pB))
where pA, pB are top-two class probabilities under noise.
""")

from scipy.stats import norm

def smoothed_classify(x, classifier_fn, sigma=0.5, n_samples=5000):
    """Classify x using randomized smoothing."""
    noisy_X = x + np.random.randn(n_samples, len(x)) * sigma
    preds = classifier_fn(noisy_X)
    classes, counts = np.unique(preds, return_counts=True)
    sorted_idx = np.argsort(-counts)
    top_class = classes[sorted_idx[0]]
    pA = counts[sorted_idx[0]] / n_samples
    pB = counts[sorted_idx[1]] / n_samples if len(classes) > 1 else 0

    if pA > 0.5:
        radius = sigma * norm.ppf(pA)
    else:
        radius = 0.0
    return top_class, pA, radius

# Classifier: boundary at x[0] = 0
def base_clf(X):
    return (X[:, 0] > 0).astype(int)

# Test multiple points at different distances from boundary
print(f"Testing randomized smoothing on points at varying distances from boundary:\n")

print(f"{'Distance':>9} {'sigma':>6} {'Pred':>5} {'Confidence':>11} {'Cert Radius':>12}")
print("-" * 48)

for dist in [0.2, 1.0, 2.0]:
    x_pt = np.array([dist, 0.0, 0.0])  # distance from boundary
    for sigma in [0.1, 0.5, 1.0, 2.0]:
        pred, pA, radius = smoothed_classify(x_pt, base_clf, sigma, n_samples=10000)
        print(f"{dist:>9.1f} {sigma:>6.2f} {pred:>5} {pA:>11.3f} {radius:>12.3f}")
    print()

print("Key observations:")
print("  - Points FAR from boundary: high confidence, large certified radius")
print("  - Points NEAR boundary: low confidence, small certified radius")
print("  - Higher sigma: more smoothing increases radius for far points")
print("    but can DECREASE radius for near points (confidence drops)")
print("  - Tradeoff: larger sigma gives provably robust predictions only")
print("    for points that are already well-separated from the boundary.")
