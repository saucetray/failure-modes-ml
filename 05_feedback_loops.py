"""
Chapter 6: Feedback Loops and Self-Fulfilling Predictions
=========================================================
Demonstrates how deployed models influence their own future training data,
creating performative prediction problems. Shows convergence to
suboptimal fixed points and runaway feedback.

Key concepts:
  - Performative prediction: D(theta) depends on the model
  - Performative stability vs performative optimality
  - Positive feedback loops (runaway amplification)
  - Negative feedback loops (stabilizing)
  - Predictive policing as a case study
"""

import numpy as np

np.random.seed(42)


# ---------------------------------------------------------------------------
# 1. Performative Prediction: The Model Changes Its Own Data
# ---------------------------------------------------------------------------
print("=" * 70)
print("1. PERFORMATIVE PREDICTION: THE MODEL CHANGES ITS OWN DATA")
print("=" * 70)

print("""
Classical ML:   Data D is fixed. Train theta on D. Done.
Performative:   Data D(theta) depends on model theta.
                Deploy theta -> world responds -> new D(theta) -> retrain.

The training distribution is a MOVING TARGET that responds to our model.
""")

# Simple example: credit scoring
# Model predicts who gets a loan. Getting a loan improves your credit score.
# NOT getting a loan prevents credit building.

n_people = 1000

# Initial credit scores ~ N(600, 100)
true_scores = np.random.normal(600, 100, n_people)

print("Simulating credit scoring feedback loop over 10 retraining cycles:\n")
print(f"{'Cycle':>6} {'Threshold':>10} {'Approval%':>10} {'Mean Score':>12} "
      f"{'Score Std':>10} {'Gini':>8}")
print("-" * 62)


def gini_coefficient(x):
    """Compute Gini coefficient (0=equal, 1=unequal)."""
    x = np.sort(x)
    n = len(x)
    index = np.arange(1, n + 1)
    return (2 * np.sum(index * x) / (n * np.sum(x))) - (n + 1) / n


scores = true_scores.copy()
threshold = 600  # initial approval threshold

for cycle in range(10):
    # Model decision: approve if score > threshold
    approved = scores > threshold
    approval_rate = approved.mean()

    # Feedback effect:
    # Approved people build credit (+20 per cycle)
    # Denied people can't build credit (-5 per cycle, stagnation)
    scores[approved] += np.random.normal(20, 10, approved.sum())
    scores[~approved] += np.random.normal(-5, 5, (~approved).sum())

    gini = gini_coefficient(np.clip(scores, 300, 900))

    print(f"{cycle:>6} {threshold:>10.0f} {approval_rate:>10.1%} "
          f"{scores.mean():>12.1f} {scores.std():>10.1f} {gini:>8.3f}")

    # Retrain: adjust threshold to approve ~top 50%
    threshold = np.percentile(scores, 50)

print("\nKey: The feedback loop creates a WIDENING gap between approved and")
print("denied populations. The model's decisions reshape the distribution")
print("it will be retrained on, amplifying initial inequalities.")


# ---------------------------------------------------------------------------
# 2. Predictive Policing: Runaway Positive Feedback
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("2. PREDICTIVE POLICING: RUNAWAY POSITIVE FEEDBACK")
print("=" * 70)

n_neighborhoods = 5
names = ["Downtown", "Eastside", "Westside", "Northend", "Southpark"]

# True crime rates (per 1000 residents) -- roughly similar
true_crime = np.array([15, 18, 12, 16, 14], dtype=float)

# Initial observed crime (close to true)
observed_crime = true_crime.copy()

print(f"\n{'':>10}", end="")
for name in names:
    print(f" {name:>12}", end="")
print()
print(f"{'True rate':>10}", end="")
for rate in true_crime:
    print(f" {rate:>12.1f}", end="")
print()
print("-" * 75)

# Simulate 8 cycles of predictive policing
for cycle in range(8):
    # Allocate police proportional to predicted crime
    total_police = 100
    police_alloc = total_police * observed_crime / observed_crime.sum()

    # More police -> more observed crime (detection effect)
    # Observed = True * (police_allocation / baseline_police)^0.6
    baseline_police = total_police / n_neighborhoods
    detection_multiplier = (police_alloc / baseline_police) ** 0.6

    # Add noise
    noise = np.random.normal(0, 1, n_neighborhoods)
    observed_crime = true_crime * detection_multiplier + noise
    observed_crime = np.clip(observed_crime, 1, 100)

    print(f"Cycle {cycle:>3}  ", end="")
    for obs in observed_crime:
        print(f" {obs:>12.1f}", end="")
    print()

print(f"\nTrue rates: {true_crime}")
print(f"Final obs:  {np.round(observed_crime, 1)}")
print(f"\nThe neighborhood with slightly higher initial crime gets MORE police,")
print(f"which detects MORE crime, which allocates MORE police...")
print(f"Final observed rate vs true rate deviation: "
      f"{np.mean(np.abs(observed_crime - true_crime)):.1f} per 1000")


# ---------------------------------------------------------------------------
# 3. Recommendation System Echo Chambers
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("3. RECOMMENDATION SYSTEM: PREFERENCE NARROWING")
print("=" * 70)

n_users = 200
n_topics = 6
topic_names = ["News", "Sports", "Science", "Music", "Comedy", "Politics"]

# Initial broad preferences
preferences = np.random.dirichlet(np.ones(n_topics) * 3, n_users)

print(f"Simulating recommendation feedback over 20 cycles:\n")

def entropy(p):
    """Shannon entropy of a distribution."""
    p = p[p > 0]
    return -np.sum(p * np.log2(p))

print(f"{'Cycle':>6} {'Mean Entropy':>13} {'Max Share':>10} {'Avg Topics>10%':>15}")
print("-" * 50)

for cycle in range(21):
    # Metrics
    mean_ent = np.mean([entropy(p) for p in preferences])
    max_share = np.mean(np.max(preferences, axis=1))
    avg_diverse = np.mean(np.sum(preferences > 0.10, axis=1))

    if cycle % 4 == 0:
        print(f"{cycle:>6} {mean_ent:>13.3f} {max_share:>10.3f} {avg_diverse:>15.2f}")

    # Recommendation: show content proportional to current preferences
    # (with amplification -- the algorithm favors what you already like)
    amplification = 1.3
    amplified = preferences ** amplification
    amplified /= amplified.sum(axis=1, keepdims=True)

    # User clicks proportional to recommendations
    clicks = amplified + np.random.dirichlet(np.ones(n_topics) * 0.5, n_users) * 0.1

    # Update preferences (moving average toward click behavior)
    preferences = 0.8 * preferences + 0.2 * (clicks / clicks.sum(axis=1, keepdims=True))

print(f"\nStarting entropy: ~2.5 bits (broad interests)")
print(f"Ending entropy:   ~{mean_ent:.1f} bits (narrowed interests)")
print(f"Average topics with >10% share: dropped from ~{6:.0f} to ~{avg_diverse:.1f}")
print(f"\nThe recommendation algorithm creates an echo chamber by amplifying")
print(f"existing preferences, reducing diversity of information exposure.")


# ---------------------------------------------------------------------------
# 4. Performative Stability vs Optimality
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("4. PERFORMATIVE STABILITY vs OPTIMALITY (Theorem 6.3)")
print("=" * 70)

print("""
Theorem: Performatively stable points are NOT necessarily optimal.

Stable:  theta* = argmin_theta E_{D(theta*)}[loss]   (best for induced dist)
Optimal: theta_opt = argmin_theta E_{D(theta)}[loss]  (best overall)

Stability ignores HOW theta affects D. Optimality accounts for it.
""")

# Simple model: threshold classifier where the class balance responds to threshold
def performative_risk(theta, alpha=0.1):
    """Risk when deploying threshold theta; class balance shifts."""
    pi = 0.5 + alpha * theta  # positive fraction increases with threshold
    pi = np.clip(pi, 0.01, 0.99)
    # Risk = pi * P(miss | Y=1) + (1-pi) * P(false alarm | Y=0)
    # For Gaussian classes: P(miss) = Phi(-theta), P(FA) = Phi(theta - 2)
    from scipy.stats import norm
    miss_rate = norm.cdf(-theta)
    fa_rate = norm.cdf(theta - 2)
    return pi * miss_rate + (1 - pi) * fa_rate


def find_stable_point(alpha=0.1, max_iter=50):
    """Find performatively stable point by repeated retraining."""
    theta = 1.0
    for _ in range(max_iter):
        # Current class balance given theta
        pi = np.clip(0.5 + alpha * theta, 0.01, 0.99)
        # Optimal threshold for this fixed pi
        from scipy.stats import norm
        # Bayes optimal threshold = 1 + log((1-pi)/pi) / 2 for unit-variance Gaussians
        theta_new = 1.0 + np.log((1 - pi) / pi) / 2
        if abs(theta_new - theta) < 1e-6:
            break
        theta = theta_new
    return theta

theta_stable = find_stable_point()
risk_stable = performative_risk(theta_stable)

# Search for performatively optimal
thetas = np.linspace(0, 3, 300)
risks = [performative_risk(t) for t in thetas]
theta_optimal = thetas[np.argmin(risks)]
risk_optimal = min(risks)

print(f"Stable point:  theta* = {theta_stable:.4f}, risk = {risk_stable:.4f}")
print(f"Optimal point: theta_opt = {theta_optimal:.4f}, risk = {risk_optimal:.4f}")
print(f"Suboptimality gap: {risk_stable - risk_optimal:.4f}")
print(f"\nRepeated retraining converges to the stable point, NOT the optimal one.")
print(f"The stable point ignores its own effect on the data distribution.")
