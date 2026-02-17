"""
Chapter 4: Overconfidence, Miscalibration, and Uncertainty Collapse
===================================================================
Demonstrates that neural networks are systematically overconfident.
A model can be accurate but have probability estimates that are lies.

Key concepts:
  - Expected Calibration Error (ECE)
  - Reliability diagrams
  - Temperature scaling
  - Proper scoring rules (Brier, log loss)
  - Calibration before and after post-hoc correction
"""

import numpy as np
from collections import defaultdict

np.random.seed(42)


# ---------------------------------------------------------------------------
# 1. Computing ECE: Worked Example from the Book (Example 4.1)
# ---------------------------------------------------------------------------
print("=" * 70)
print("1. EXPECTED CALIBRATION ERROR: WORKED EXAMPLE (Example 4.1)")
print("=" * 70)

# Exact data from the textbook
bins = [
    {"range": "[0.0, 0.2)", "n": 5,  "mean_conf": 0.12, "accuracy": 0.00},
    {"range": "[0.2, 0.4)", "n": 10, "mean_conf": 0.32, "accuracy": 0.40},
    {"range": "[0.4, 0.6)", "n": 15, "mean_conf": 0.51, "accuracy": 0.53},
    {"range": "[0.6, 0.8)", "n": 30, "mean_conf": 0.72, "accuracy": 0.60},
    {"range": "[0.8, 1.0]", "n": 40, "mean_conf": 0.91, "accuracy": 0.75},
]

total_n = sum(b["n"] for b in bins)

print(f"\n{'Bin':<12} {'N':>4} {'Confidence':>11} {'Accuracy':>10} {'|Gap|':>7} {'Weighted':>9}")
print("-" * 58)

ece = 0.0
mce = 0.0
for b in bins:
    gap = abs(b["accuracy"] - b["mean_conf"])
    weighted = (b["n"] / total_n) * gap
    ece += weighted
    mce = max(mce, gap)
    print(f"{b['range']:<12} {b['n']:>4} {b['mean_conf']:>11.2f} "
          f"{b['accuracy']:>10.2f} {gap:>7.2f} {weighted:>9.3f}")

print(f"\nECE = {ece:.3f}  (11.7% expected calibration error)")
print(f"MCE = {mce:.3f}  (maximum calibration error in worst bin)")
print("\nInterpretation: The model's confidence scores overestimate its")
print("accuracy by ~12 percentage points on average. The highest-confidence")
print("bin (91% confident) is only 75% accurate -- a 16% gap.")


# ---------------------------------------------------------------------------
# 2. Simulating Overconfident Neural Networks
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("2. SIMULATING NEURAL NETWORK OVERCONFIDENCE")
print("=" * 70)


def simulate_classifier(n, true_acc, overconfidence_factor=1.0):
    """
    Simulate a classifier where confidence is correlated with correctness.
    1. Generate a calibrated "true probability" of being correct for each sample.
    2. Sample correctness from that probability (so conf tracks accuracy).
    3. Apply overconfidence distortion (push logits toward extremes).
    """
    # Step 1: Generate calibrated true probabilities (spread around true_acc)
    # Use beta distribution centered near true_acc with realistic spread
    a = true_acc * 8
    b = (1 - true_acc) * 8
    true_prob = np.random.beta(a, b, n)
    true_prob = np.clip(true_prob, 0.01, 0.99)

    # Step 2: Sample correctness from the true probabilities
    is_correct = (np.random.rand(n) < true_prob).astype(float)

    # Step 3: Reported confidence = true_prob distorted by overconfidence
    logit = np.log(true_prob / (1 - true_prob))
    reported_conf = 1 / (1 + np.exp(-logit * overconfidence_factor))
    reported_conf = np.clip(reported_conf, 0.501, 0.999)

    return reported_conf, is_correct


def compute_ece(confidences, correctness, n_bins=10):
    """Compute ECE with equal-width bins."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    bin_data = []

    for i in range(n_bins):
        mask = (confidences >= bin_boundaries[i]) & (confidences < bin_boundaries[i + 1])
        if i == n_bins - 1:
            mask = mask | (confidences == bin_boundaries[i + 1])

        if mask.sum() > 0:
            bin_acc = correctness[mask].mean()
            bin_conf = confidences[mask].mean()
            bin_size = mask.sum()
            gap = abs(bin_acc - bin_conf)
            ece += (bin_size / len(confidences)) * gap
            bin_data.append((bin_boundaries[i], bin_boundaries[i + 1],
                           bin_size, bin_conf, bin_acc, gap))

    return ece, bin_data


# Compare well-calibrated vs overconfident models
print(f"\n{'Model Type':<25} {'Accuracy':>9} {'Mean Conf':>10} {'ECE':>7}")
print("-" * 55)

for name, overconf in [("Well-calibrated", 1.0),
                       ("Mildly overconfident", 1.5),
                       ("Strongly overconfident", 3.0),
                       ("Extremely overconfident", 5.0)]:
    confs, correct = simulate_classifier(5000, true_acc=0.80, overconfidence_factor=overconf)
    ece_val, _ = compute_ece(confs, correct)
    print(f"{name:<25} {correct.mean():>9.1%} {confs.mean():>10.3f} {ece_val:>7.3f}")


# ---------------------------------------------------------------------------
# 3. Reliability Diagram (Text-based)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("3. RELIABILITY DIAGRAM: OVERCONFIDENT MODEL")
print("=" * 70)

confs, correct = simulate_classifier(10000, true_acc=0.80, overconfidence_factor=3.0)
ece_val, bin_data = compute_ece(confs, correct, n_bins=10)

print(f"\n{'Bin':<15} {'N':>6} {'Conf':>7} {'Acc':>7} {'Gap':>7}  Diagram")
print("-" * 65)

for lo, hi, n, conf, acc, gap in bin_data:
    bar_conf = int(conf * 40)
    bar_acc = int(acc * 40)
    bar = '#' * min(bar_conf, bar_acc) + '|' * abs(bar_conf - bar_acc)
    direction = "OVER" if conf > acc else "UNDER" if conf < acc else "OK"
    print(f"[{lo:.1f}, {hi:.1f}) {n:>6} {conf:>7.3f} {acc:>7.3f} {gap:>7.3f}  "
          f"{'#' * bar_acc}{'.' * max(0, bar_conf - bar_acc)} {direction}")

print(f"\nECE = {ece_val:.3f}")
print("Legend: # = accuracy, . = overconfidence gap, | = underconfidence")


# ---------------------------------------------------------------------------
# 4. Temperature Scaling: Post-hoc Calibration Fix
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("4. TEMPERATURE SCALING: FIXING OVERCONFIDENCE")
print("=" * 70)

# Generate overconfident predictions
confs, correct = simulate_classifier(5000, true_acc=0.82, overconfidence_factor=3.0)

# Convert to logits
logits = np.log(confs / (1 - confs + 1e-10))

# Find optimal temperature by minimizing NLL on a validation set
# Split into cal/test
cal_logits, test_logits = logits[:2500], logits[2500:]
cal_correct, test_correct = correct[:2500], correct[2500:]

print(f"\nSearching for optimal temperature T...")
print(f"{'T':>6} {'ECE (cal)':>10} {'NLL (cal)':>10}")
print("-" * 30)

best_T = 1.0
best_nll = float('inf')

for T in [0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]:
    scaled_confs = 1 / (1 + np.exp(-cal_logits / T))
    nll = -np.mean(cal_correct * np.log(scaled_confs + 1e-10) +
                   (1 - cal_correct) * np.log(1 - scaled_confs + 1e-10))
    ece_val, _ = compute_ece(scaled_confs, cal_correct)
    print(f"{T:>6.1f} {ece_val:>10.4f} {nll:>10.4f}")
    if nll < best_nll:
        best_nll = nll
        best_T = T

print(f"\nOptimal temperature: T* = {best_T:.1f}")

# Apply to test set
original_confs = 1 / (1 + np.exp(-test_logits))
scaled_confs = 1 / (1 + np.exp(-test_logits / best_T))

ece_before, _ = compute_ece(original_confs, test_correct)
ece_after, _ = compute_ece(scaled_confs, test_correct)

print(f"\nTest set results:")
print(f"  Before temperature scaling: ECE = {ece_before:.4f}, Mean conf = {original_confs.mean():.3f}")
print(f"  After temperature scaling:  ECE = {ece_after:.4f}, Mean conf = {scaled_confs.mean():.3f}")
print(f"  ECE reduction: {(1 - ece_after / ece_before) * 100:.1f}%")


# ---------------------------------------------------------------------------
# 5. Proper Scoring Rules: Brier Score and Log Loss
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("5. PROPER SCORING RULES: INCENTIVIZING HONESTY")
print("=" * 70)

print("\nA scoring rule is PROPER if it is minimized when the reported")
print("probability equals the true probability. Dishonesty is punished.\n")

true_p = 0.7  # True probability of event

print(f"True probability: p = {true_p}")
print(f"\n{'Reported q':>11} {'Brier Score':>13} {'Log Loss':>10} {'Status':>10}")
print("-" * 48)

for q in [0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.99]:
    # Expected Brier score = E[(q - Y)^2] = q^2 - 2qp + p
    brier = q**2 - 2 * q * true_p + true_p
    # Expected log loss = -p*log(q) - (1-p)*log(1-q)
    log_loss = -true_p * np.log(q + 1e-10) - (1 - true_p) * np.log(1 - q + 1e-10)
    is_min = "OPTIMAL" if abs(q - true_p) < 0.01 else ""
    print(f"{q:>11.2f} {brier:>13.4f} {log_loss:>10.4f} {is_min:>10}")

print("\nBoth scoring rules are minimized at q = p (the true probability).")
print("This is the mathematical reason why calibrated probabilities are optimal.")
print("Cross-entropy loss (used to train neural networks) IS a proper scoring")
print("rule -- yet models still end up overconfident due to finite-sample effects.")
