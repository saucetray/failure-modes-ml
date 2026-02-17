"""
Chapter 3: Shortcut Learning and Spurious Correlations
======================================================
Demonstrates how models exploit spurious features instead of learning
causal relationships. The shortcut classifier achieves HIGHER training
accuracy but catastrophically lower deployment accuracy.

Key concepts:
  - Causal vs spurious features
  - Invariance across environments
  - Gradient efficiency of shortcuts
  - Invariant Risk Minimization (IRM)
"""

import numpy as np

np.random.seed(42)


# ---------------------------------------------------------------------------
# 1. The Shortcut Trap: Cow vs Camel (Example 3.1 from the book)
# ---------------------------------------------------------------------------
print("=" * 70)
print("1. THE SHORTCUT TRAP: SPURIOUS vs CAUSAL FEATURES")
print("=" * 70)

n = 2000

# Generate data with causal feature X_c and spurious feature X_s
# Y depends causally on X_c, but X_s is correlated with Y in training
def generate_data(n, spurious_corr=0.95):
    """
    X_c: causal feature (animal shape)
    X_s: spurious feature (background: grass vs sand)
    Y: label (cow=1, camel=0)
    """
    Y = np.random.binomial(1, 0.5, n)

    # Causal feature: signal + noise
    X_c = Y * 1.5 + np.random.randn(n) * 0.8

    # Spurious feature: correlated with Y in training environment
    X_s = np.where(
        np.random.rand(n) < spurious_corr,
        Y,  # spurious correlation
        1 - Y  # anti-correlated
    ).astype(float) + np.random.randn(n) * 0.1

    return np.column_stack([X_c, X_s]), Y


# Training environment: strong spurious correlation
X_train, y_train = generate_data(n, spurious_corr=0.95)

# Deployment environments with varying spurious correlation
envs = {
    "Training (corr=0.95)": 0.95,
    "Mild shift (corr=0.70)": 0.70,
    "No corr   (corr=0.50)": 0.50,
    "Anti-corr  (corr=0.10)": 0.10,
}


class ShortcutClassifier:
    """Uses only the spurious feature."""
    def fit(self, X, y):
        self.threshold = 0.5
    def predict(self, X):
        return (X[:, 1] > self.threshold).astype(int)
    def name(self):
        return "Shortcut (uses X_s)"


class CausalClassifier:
    """Uses only the causal feature."""
    def fit(self, X, y):
        self.threshold = np.mean(X[:, 0])
    def predict(self, X):
        return (X[:, 0] > self.threshold).astype(int)
    def name(self):
        return "Causal   (uses X_c)"


class NaiveClassifier:
    """Uses both features with equal weight (what gradient descent tends to learn)."""
    def fit(self, X, y):
        # Closed-form logistic-ish: just use OLS weights
        X_aug = np.column_stack([np.ones(len(X)), X])
        self.w = np.linalg.lstsq(X_aug, y, rcond=None)[0]
    def predict(self, X):
        X_aug = np.column_stack([np.ones(len(X)), X])
        return (X_aug @ self.w > 0.5).astype(int)
    def name(self):
        return "Naive    (uses both)"


models = [ShortcutClassifier(), CausalClassifier(), NaiveClassifier()]
for m in models:
    m.fit(X_train, y_train)

print(f"\n{'Model':<25}", end="")
for env_name in envs:
    print(f" {env_name:>22}", end="")
print()
print("-" * 115)

for m in models:
    print(f"{m.name():<25}", end="")
    for env_name, corr in envs.items():
        X_eval, y_eval = generate_data(2000, spurious_corr=corr)
        acc = np.mean(m.predict(X_eval) == y_eval)
        print(f" {acc:>22.1%}", end="")
    print()

print("\nKey: The shortcut classifier WINS on training data but COLLAPSES when")
print("the spurious correlation breaks. The causal classifier is stable.\n")


# ---------------------------------------------------------------------------
# 2. Gradient Efficiency: Why Shortcuts Are Learned First
# ---------------------------------------------------------------------------
print("=" * 70)
print("2. GRADIENT EFFICIENCY: WHY SHORTCUTS WIN THE RACE")
print("=" * 70)

# Theorem 3.2: Weight growth is proportional to Cov(X_feature, Y)
X, y = generate_data(5000, spurious_corr=0.95)
X_c, X_s = X[:, 0], X[:, 1]

cov_causal = np.cov(X_c, y)[0, 1]
cov_spurious = np.cov(X_s, y)[0, 1]
var_causal = np.var(X_c)
var_spurious = np.var(X_s)

print(f"\nCovariance(X_causal, Y):   {cov_causal:.4f}")
print(f"Covariance(X_spurious, Y): {cov_spurious:.4f}")
print(f"Variance(X_causal):        {var_causal:.4f}")
print(f"Variance(X_spurious):      {var_spurious:.4f}")
print(f"\nGradient signal for spurious feature: "
      f"Cov/Var = {cov_spurious / var_spurious:.4f}")
print(f"Gradient signal for causal feature:   "
      f"Cov/Var = {cov_causal / var_causal:.4f}")
print(f"\nRatio (shortcut advantage): {(cov_spurious / var_spurious) / (cov_causal / var_causal):.2f}x")

# Simulate gradient descent weight evolution
print("\nSimulating gradient descent weight evolution:")
print(f"{'Step':>6} {'w_causal':>10} {'w_spurious':>12} {'Train Acc':>10}")
print("-" * 42)

w = np.zeros(2)
lr = 0.001
X_train_norm = (X_train - X_train.mean(axis=0)) / (X_train.std(axis=0) + 1e-8)

for step in range(501):
    logits = X_train_norm @ w
    probs = 1 / (1 + np.exp(-logits))
    grad = X_train_norm.T @ (probs - y_train) / len(y_train)
    w -= lr * grad

    if step % 100 == 0:
        preds = (logits > 0).astype(int)
        acc = np.mean(preds == y_train)
        print(f"{step:>6} {w[0]:>10.4f} {w[1]:>12.4f} {acc:>10.1%}")

print("\nNote: w_spurious grows FASTER than w_causal because the spurious")
print("feature provides a stronger gradient signal early in training.")


# ---------------------------------------------------------------------------
# 3. Invariant Risk Minimization (IRM) Idea
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("3. INVARIANT RISK MINIMIZATION: DETECTING ENVIRONMENT-DEPENDENT FEATURES")
print("=" * 70)

# Generate data from multiple environments
environments = {
    "Hospital A": 0.95,
    "Hospital B": 0.70,
    "Hospital C": 0.30,
}

print("\nPer-environment feature importance (OLS coefficients):\n")
print(f"{'Environment':<15} {'w_causal':>10} {'w_spurious':>12} {'Acc':>6}")
print("-" * 48)

env_weights = []
for env_name, corr in environments.items():
    X_env, y_env = generate_data(1000, spurious_corr=corr)
    X_aug = np.column_stack([np.ones(len(X_env)), X_env])
    w_env = np.linalg.lstsq(X_aug, y_env, rcond=None)[0]
    preds = (X_aug @ w_env > 0.5).astype(int)
    acc = np.mean(preds == y_env)
    env_weights.append(w_env[1:])
    print(f"{env_name:<15} {w_env[1]:>10.4f} {w_env[2]:>12.4f} {acc:>6.1%}")

# IRM principle: features are causal if their predictive power is
# INVARIANT across environments
env_weights = np.array(env_weights)
causal_variance = np.var(env_weights[:, 0])
spurious_variance = np.var(env_weights[:, 1])

print(f"\nVariance of w_causal across environments:   {causal_variance:.6f}")
print(f"Variance of w_spurious across environments: {spurious_variance:.6f}")
print(f"\nIRM principle: Features with LOW variance across environments are")
print(f"likely causal. Features with HIGH variance are likely spurious.")
print(f"Spurious/Causal variance ratio: {spurious_variance / (causal_variance + 1e-10):.1f}x")
print(f"--> X_spurious is {spurious_variance / (causal_variance + 1e-10):.0f}x more "
      f"environment-dependent than X_causal")


# ---------------------------------------------------------------------------
# 4. Worst-Group Accuracy: The Hidden Cost of Shortcuts
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("4. WORST-GROUP ACCURACY: WHO PAYS FOR SHORTCUTS?")
print("=" * 70)

# Four groups: (Y, X_s) combinations
X_eval, y_eval = generate_data(4000, spurious_corr=0.90)

# Naive model trained on correlated data
X_aug = np.column_stack([np.ones(len(X_train)), X_train])
w_naive = np.linalg.lstsq(X_aug, y_train, rcond=None)[0]

X_eval_aug = np.column_stack([np.ones(len(X_eval)), X_eval])
preds = (X_eval_aug @ w_naive > 0.5).astype(int)

# Group by (label, spurious_feature_agrees)
spurious_agrees = ((X_eval[:, 1] > 0.5) == y_eval)

groups = {
    "Majority (Y=1, X_s agrees)": (y_eval == 1) & spurious_agrees,
    "Majority (Y=0, X_s agrees)": (y_eval == 0) & spurious_agrees,
    "Minority (Y=1, X_s disagrees)": (y_eval == 1) & ~spurious_agrees,
    "Minority (Y=0, X_s disagrees)": (y_eval == 0) & ~spurious_agrees,
}

print(f"\n{'Group':<40} {'N':>6} {'Accuracy':>10}")
print("-" * 60)
for group_name, mask in groups.items():
    n_group = mask.sum()
    if n_group > 0:
        acc = np.mean(preds[mask] == y_eval[mask])
        print(f"{group_name:<40} {n_group:>6} {acc:>10.1%}")

overall_acc = np.mean(preds == y_eval)
print(f"\n{'Overall accuracy':<40} {len(y_eval):>6} {overall_acc:>10.1%}")
print("\nKey: Overall accuracy hides the failure. Minority groups where the")
print("spurious feature DISAGREES with the label are harmed the most.")
