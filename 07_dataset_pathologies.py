"""
Chapter 7: Dataset Pathologies
==============================
Demonstrates how flawed training data undermines model quality.
Even a perfect learning algorithm cannot overcome bad data.

Key concepts:
  - Label noise and its effect on decision boundaries
  - Class imbalance and the accuracy paradox
  - Selection bias (sampling doesn't represent deployment)
  - Data leakage (test set contamination)
  - Annotation artifacts
"""

import numpy as np

np.random.seed(42)


# ---------------------------------------------------------------------------
# 1. Label Noise: How Noisy Labels Corrupt Decision Boundaries
# ---------------------------------------------------------------------------
print("=" * 70)
print("1. LABEL NOISE: CORRUPTED LABELS CORRUPT BOUNDARIES")
print("=" * 70)

# Use a HARDER problem (closer clusters, more dimensions) so noise has real impact
n = 500
d = 10

# Generate data with a moderate signal (not trivially separable)
X = np.random.randn(n, d)
w_true_ln = np.array([0.8, -0.6, 0.4, -0.3, 0.2, 0, 0, 0, 0, 0])
# Use a probabilistic boundary (not perfectly separable)
prob_positive = 1 / (1 + np.exp(-(X @ w_true_ln)))
y_clean = (np.random.rand(n) < prob_positive).astype(int)

# Clean test data
X_test_ln = np.random.randn(2000, d)
prob_test = 1 / (1 + np.exp(-(X_test_ln @ w_true_ln)))
y_test_clean = (np.random.rand(2000) < prob_test).astype(int)

X_aug = np.column_stack([np.ones(n), X])
X_test_aug = np.column_stack([np.ones(2000), X_test_ln])
w_ref = np.linalg.lstsq(X_aug, y_clean, rcond=None)[0]

print(f"\n{'Noise Rate':>11} {'Train Acc':>10} {'Clean Test Acc':>15} "
      f"{'Weight Error':>13}")
print("-" * 55)

for noise_rate in [0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50]:
    y_noisy = y_clean.copy()
    flip_mask = np.random.rand(n) < noise_rate
    y_noisy[flip_mask] = 1 - y_noisy[flip_mask]

    w = np.linalg.lstsq(X_aug, y_noisy, rcond=None)[0]

    preds_train = (X_aug @ w > 0.5).astype(int)
    train_acc = np.mean(preds_train == y_noisy)

    preds_test = (X_test_aug @ w > 0.5).astype(int)
    clean_acc = np.mean(preds_test == y_test_clean)

    weight_err = np.linalg.norm(w[1:] - w_ref[1:])

    print(f"{noise_rate:>11.0%} {train_acc:>10.1%} {clean_acc:>15.1%} "
          f"{weight_err:>13.4f}")

print("\nLabel noise systematically degrades test accuracy. At 30% noise,")
print("the model has lost significant discriminative power. At 50%,")
print("labels are random and the model learns nothing useful.")


# ---------------------------------------------------------------------------
# 2. Class Imbalance: The Accuracy Paradox
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("2. CLASS IMBALANCE: THE ACCURACY PARADOX")
print("=" * 70)

print("""
A classifier that always predicts the majority class can achieve
very high accuracy while being completely useless.
""")

imbalance_ratios = [0.50, 0.80, 0.90, 0.95, 0.99]

print(f"{'Majority %':>11} {'Always-Maj Acc':>15} {'Random Acc':>11} "
      f"{'Smart Model Acc':>16} {'Smart Recall':>13}")
print("-" * 70)

for majority_frac in imbalance_ratios:
    n = 2000
    n_pos = int(n * (1 - majority_frac))
    n_neg = n - n_pos

    # Generate data
    X_neg = np.random.randn(n_neg, 2)
    X_pos = np.random.randn(n_pos, 2) + np.array([2, 0])
    X = np.vstack([X_neg, X_pos])
    y = np.array([0] * n_neg + [1] * n_pos)

    # Always-majority classifier
    always_maj_acc = majority_frac

    # Random classifier
    random_acc = majority_frac**2 + (1 - majority_frac)**2

    # A "smart" model (weighted threshold)
    X_aug_imb = np.column_stack([np.ones(n), X])
    w_imb = np.linalg.lstsq(X_aug_imb, y, rcond=None)[0]
    preds = (X_aug_imb @ w_imb > 0.5).astype(int)
    smart_acc = np.mean(preds == y)
    recall = np.mean(preds[y == 1] == 1) if n_pos > 0 else 0.0

    print(f"{majority_frac:>11.0%} {always_maj_acc:>15.1%} {random_acc:>11.1%} "
          f"{smart_acc:>16.1%} {recall:>13.1%}")

print("\nAt 99% imbalance, a trivial 'always predict majority' classifier")
print("gets 99% accuracy. Accuracy is MEANINGLESS for imbalanced data.")
print("Use precision, recall, F1, or AUPRC instead.")


# ---------------------------------------------------------------------------
# 3. Selection Bias: Training != Deployment Population
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("3. SELECTION BIAS: TRAINING != DEPLOYMENT")
print("=" * 70)

# Loan approval model trained on APPROVED applicants only.
# Key insight: the PATTERN of defaults is different in the two populations.
# Model trained on one pattern fails on the other.

n_pop = 5000

# Full population: features = [income, credit_score, debt_ratio]
income = np.random.randn(n_pop)
credit = np.random.randn(n_pop)
debt = np.random.randn(n_pop)
X_pop_sel = np.column_stack([income, credit, debt])

# True repayment depends on DIFFERENT features for different populations:
# High-income borrowers: debt ratio is the main default driver
# Low-income borrowers: credit score is the main default driver
# A model trained only on high-income data learns the wrong feature weights.
logits = np.where(income > 0,
                  0.5 * income + 0.3 * credit - 2.0 * debt,   # debt-driven defaults
                  0.5 * income - 2.0 * credit + 0.3 * debt)   # credit-driven defaults
prob_repay = 1 / (1 + np.exp(-logits))
y_pop_sel = (np.random.rand(n_pop) < prob_repay).astype(int)

# Selection: loan was APPROVED only for above-median income applicants
approved_mask = income > 0
X_train_sel = X_pop_sel[approved_mask]
y_train_sel = y_pop_sel[approved_mask]

# Train linear model on approved-only data
X_tr_aug = np.column_stack([np.ones(len(X_train_sel)), X_train_sel])
w_sel = np.linalg.lstsq(X_tr_aug, y_train_sel, rcond=None)[0]

# Evaluate on both subpopulations
X_pop_aug = np.column_stack([np.ones(n_pop), X_pop_sel])
pred_all = (X_pop_aug @ w_sel > 0.5).astype(int)

pred_approved = pred_all[approved_mask]
acc_approved = np.mean(pred_approved == y_train_sel)

denied_mask = ~approved_mask
pred_denied = pred_all[denied_mask]
y_denied = y_pop_sel[denied_mask]
acc_denied = np.mean(pred_denied == y_denied)

print(f"Training data: {approved_mask.sum()} approved (income > 0)")
print(f"Excluded:      {denied_mask.sum()} denied (income <= 0)")
print(f"Model learned weights: income={w_sel[1]:.2f}, credit={w_sel[2]:.2f}, debt={w_sel[3]:.2f}")
print(f"  (trained on high-income data where DEBT drives defaults)")
print(f"  (but for low-income borrowers, CREDIT SCORE drives defaults)")
print(f"\nAccuracy on approved (in-distribution):  {acc_approved:.1%}")
print(f"Accuracy on DENIED (out-of-distribution): {acc_denied:.1%}")
print(f"\nThe model learned 'high debt = default' from approved applicants.")
print(f"But for denied applicants, 'low credit = default' is the real pattern.")
print(f"Selection bias hides the subpopulation where the model's logic is wrong.")


# ---------------------------------------------------------------------------
# 4. Data Leakage: The Silent Performance Booster
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("4. DATA LEAKAGE: INFLATED PERFORMANCE METRICS")
print("=" * 70)

# Scenario: predict loan default from application features.
# Data leakage: accidentally including post-outcome variables as features.
# This is the most common form of leakage in practice.

n_leak = 2000

# Legitimate features (available at application time)
X_legit = np.random.randn(n_leak, 3)  # income, credit_score, debt_ratio
w_true_leak = np.array([-1.0, -0.8, 0.6])
logits_leak = X_legit @ w_true_leak
prob_default = 1 / (1 + np.exp(-logits_leak))
y_leak = (np.random.rand(n_leak) < prob_default).astype(int)  # 1 = default

# Post-outcome features (LEAKAGE -- not available at prediction time)
# "Missed payments" -- only known after loan is issued
missed_payments = np.where(y_leak == 1,
                           np.random.poisson(3, n_leak),
                           np.random.poisson(0.2, n_leak)).astype(float)

# "Account flagged" -- only flagged after suspicious activity
was_flagged = np.where(y_leak == 1,
                       np.random.binomial(1, 0.7, n_leak),
                       np.random.binomial(1, 0.05, n_leak)).astype(float)

# Train/test split
mid_leak = n_leak // 2
X_tr_l, X_te_l = X_legit[:mid_leak], X_legit[mid_leak:]
y_tr_l, y_te_l = y_leak[:mid_leak], y_leak[mid_leak:]
mp_tr, mp_te = missed_payments[:mid_leak], missed_payments[mid_leak:]
fl_tr, fl_te = was_flagged[:mid_leak], was_flagged[mid_leak:]

setups = [
    ("Correct (application features only)", X_tr_l, X_te_l),
    ("Mild leakage (+account flagged)",
     np.column_stack([X_tr_l, fl_tr]),
     np.column_stack([X_te_l, fl_te])),
    ("Severe leakage (+missed payments)",
     np.column_stack([X_tr_l, mp_tr]),
     np.column_stack([X_te_l, mp_te])),
    ("Extreme leakage (+both post-outcome)",
     np.column_stack([X_tr_l, mp_tr, fl_tr]),
     np.column_stack([X_te_l, mp_te, fl_te])),
]

print(f"{'Setup':<42} {'Test Acc':>9} {'Realistic?':>15}")
print("-" * 70)

for name, Xtr, Xte in setups:
    Xtr_aug = np.column_stack([np.ones(len(Xtr)), Xtr])
    Xte_aug = np.column_stack([np.ones(len(Xte)), Xte])
    w_l = np.linalg.lstsq(Xtr_aug, y_tr_l, rcond=None)[0]
    preds_l = (Xte_aug @ w_l > 0.5).astype(int)
    acc_l = np.mean(preds_l == y_te_l)

    realistic = "YES" if "Correct" in name else "NO -- LEAKAGE"
    print(f"{name:<42} {acc_l:>9.1%} {realistic:>15}")

print("\nThe leaky models look great on paper, but in production you don't")
print("know 'missed payments' or 'account flagged' at APPLICATION time.")
print("These features encode the OUTCOME, not the input. High accuracy")
print("from leakage collapses when the model is deployed for real.")


# ---------------------------------------------------------------------------
# 5. Annotation Artifacts: Learning the Annotator, Not the Task
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("5. ANNOTATION ARTIFACTS: LEARNING THE ANNOTATOR")
print("=" * 70)

# NLI-style example: hypothesis-only baseline
n = 2000

# True task: determine if premise entails hypothesis
# Artifact: negation words ("not", "never") strongly predict "contradiction"

# Simulate features: [semantic_similarity, has_negation, length_diff]
y = np.random.choice([0, 1, 2], n, p=[0.33, 0.34, 0.33])  # entail/neutral/contra

# Semantic similarity (the real signal)
sem_sim = np.where(y == 0, np.random.normal(0.8, 0.2, n),
          np.where(y == 1, np.random.normal(0.5, 0.2, n),
                   np.random.normal(0.3, 0.2, n)))

# Annotation artifact: negation words correlate with contradiction
has_negation = np.where(y == 2,
                       np.random.binomial(1, 0.80, n),  # 80% of contradictions have negation
                       np.random.binomial(1, 0.15, n))  # only 15% of others

length_diff = np.random.randn(n) * 5  # noise feature

X_full = np.column_stack([sem_sim, has_negation, length_diff])
X_artifact = has_negation.reshape(-1, 1)  # hypothesis-only "baseline"

# Train/test split
mid = n // 2
X_full_tr, X_full_te = X_full[:mid], X_full[mid:]
X_art_tr, X_art_te = X_artifact[:mid], X_artifact[mid:]
y_tr, y_te = y[:mid], y[mid:]

# OLS multi-class (one-vs-rest)
def ols_multiclass(X_tr, y_tr, X_te, n_classes=3):
    X_aug_tr = np.column_stack([np.ones(len(X_tr)), X_tr])
    X_aug_te = np.column_stack([np.ones(len(X_te)), X_te])
    preds = np.zeros((len(X_te), n_classes))
    for c in range(n_classes):
        y_bin = (y_tr == c).astype(float)
        w = np.linalg.lstsq(X_aug_tr, y_bin, rcond=None)[0]
        preds[:, c] = X_aug_te @ w
    return np.argmax(preds, axis=1)

preds_full = ols_multiclass(X_full_tr, y_tr, X_full_te)
preds_artifact = ols_multiclass(X_art_tr, y_tr, X_art_te)

acc_full = np.mean(preds_full == y_te)
acc_artifact = np.mean(preds_artifact == y_te)
acc_random = 1 / 3

print(f"Full model accuracy:      {acc_full:.1%}")
print(f"Artifact-only accuracy:   {acc_artifact:.1%}")
print(f"Random baseline:          {acc_random:.1%}")
print(f"\nThe artifact-only model (using JUST negation words) achieves")
print(f"{acc_artifact:.0%} accuracy -- far above random chance. This means the")
print(f"'full' model might be solving the task by learning annotation")
print(f"artifacts rather than genuine language understanding.")
