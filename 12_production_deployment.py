"""
Chapter 20: Production and Deployment Failures
================================================
Demonstrates common failure modes when ML models move from
notebooks to production: silent model degradation, train-serve skew,
monitoring gaps, and the "worked in the lab" problem.

Key concepts:
  - Train-serve skew (feature computation differences)
  - Model staleness and concept drift monitoring
  - Prediction latency vs accuracy tradeoff
  - A/B testing pitfalls
  - Silent failures and monitoring dashboards
"""

import numpy as np
from collections import deque

np.random.seed(42)


# ---------------------------------------------------------------------------
# 1. Train-Serve Skew: Features Computed Differently
# ---------------------------------------------------------------------------
print("=" * 70)
print("1. TRAIN-SERVE SKEW: THE SAME FEATURE, TWO IMPLEMENTATIONS")
print("=" * 70)

print("""
Train-serve skew occurs when features are computed slightly differently
during training (batch, offline) vs serving (real-time, online).
Even tiny differences compound across features and time.
""")

n = 1000
d = 5

# "True" feature computation (used in training)
X_train_true = np.random.randn(n, d)

# Skewed feature computation (serving bugs)
skew_types = {
    "None (ideal)":          lambda X: X.copy(),
    "Rounding to int":       lambda X: np.round(X).astype(float),
    "Off-by-one timestamp":  lambda X: np.roll(X, 1, axis=0),
    "Missing value -> 0":    lambda X: np.where(np.random.rand(*X.shape) < 0.05, 0, X),
    "Stale cache (lag=10)":  lambda X: np.roll(X, 10, axis=0),
    "Wrong normalization":   lambda X: (X - X.mean()) / (X.std() + 1e-8) * 0.5,  # wrong scale
}

# Train model on "true" features
y_train = (X_train_true @ np.array([1.5, -0.8, 0.3, 2.0, -1.2]) > 0).astype(float)
X_aug = np.column_stack([np.ones(n), X_train_true])
w = np.linalg.lstsq(X_aug, y_train, rcond=None)[0]

print(f"{'Skew Type':<25} {'Serving Acc':>12} {'Acc Drop':>10} {'Feature MSE':>12}")
print("-" * 63)

for skew_name, skew_fn in skew_types.items():
    X_serve = skew_fn(X_train_true)
    X_serve_aug = np.column_stack([np.ones(n), X_serve])
    preds = (X_serve_aug @ w > 0.5).astype(int)
    acc = np.mean(preds == y_train)

    baseline = np.mean((X_aug @ w > 0.5).astype(int) == y_train)
    drop = baseline - acc
    feat_mse = np.mean((X_serve - X_train_true)**2)

    print(f"{skew_name:<25} {acc:>12.1%} {drop:>10.1%} {feat_mse:>12.4f}")

print("\nEven a simple rounding error drops accuracy. Stale caches and")
print("off-by-one timestamp bugs are especially dangerous because they")
print("produce plausible-looking (but wrong) predictions.")


# ---------------------------------------------------------------------------
# 2. Model Staleness: Performance Decay Over Time
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("2. MODEL STALENESS: SILENT DEGRADATION OVER TIME")
print("=" * 70)

# Simulate a model deployed for 24 months with gradual drift
months = 24

# True relationship drifts over time
w_initial = np.array([2.0, -1.0, 0.5])
drift_rate = np.array([0.0, 0.05, -0.03])  # per month

# Model is trained once and deployed (never retrained)
w_model = w_initial.copy()

print(f"{'Month':>6} {'True w[1]':>10} {'Model w[1]':>11} {'Accuracy':>10} "
      f"{'Drift Detected?':>16}")
print("-" * 57)

monitoring_window = deque(maxlen=3)

for month in range(months + 1):
    w_current = w_initial + drift_rate * month

    # Generate that month's data
    X_month = np.random.randn(200, 3)
    y_month = (X_month @ w_current > 0).astype(int)

    # Model predictions (using stale weights)
    preds = (X_month @ w_model > 0).astype(int)
    acc = np.mean(preds == y_month)

    monitoring_window.append(acc)
    avg_acc = np.mean(monitoring_window)

    # Simple drift detection: flag if rolling accuracy drops below threshold
    detected = "WARNING" if avg_acc < 0.80 else "ALERT!" if avg_acc < 0.70 else ""

    if month % 3 == 0 or detected:
        print(f"{month:>6} {w_current[1]:>10.2f} {w_model[1]:>11.2f} "
              f"{acc:>10.1%} {detected:>16}")

print(f"\nThe model was never retrained. As the true relationship drifted,")
print(f"accuracy silently degraded from ~{95}% to ~{int(acc*100)}%.")
print(f"Without monitoring, nobody would notice until a downstream failure.")


# ---------------------------------------------------------------------------
# 3. A/B Testing Pitfalls
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("3. A/B TESTING PITFALLS IN ML DEPLOYMENT")
print("=" * 70)

# Pitfall 1: Peeking at results (inflated significance)
print("\nPitfall 1: PEEKING (checking results before sample size is reached)\n")

n_experiments = 1000
n_per_arm = 500
true_effect = 0.0  # NO real difference (null hypothesis is true)

peek_significant = 0
final_significant = 0

for exp in range(n_experiments):
    # Generate data for both arms (no real difference)
    A = np.random.binomial(1, 0.50, n_per_arm)
    B = np.random.binomial(1, 0.50, n_per_arm)

    # Peek at n=50, 100, 200, then final at 500
    peeked_sig = False
    for peek_n in [50, 100, 200, 500]:
        from scipy.stats import ttest_ind
        _, p = ttest_ind(A[:peek_n], B[:peek_n])
        if p < 0.05:
            peeked_sig = True
            break

    if peeked_sig:
        peek_significant += 1

    # Proper: only check at final sample size
    _, p_final = ttest_ind(A, B)
    if p_final < 0.05:
        final_significant += 1

print(f"  Experiments with NO real effect: {n_experiments}")
print(f"  False positives (proper test):   {final_significant} ({final_significant/n_experiments:.1%})")
print(f"  False positives (with peeking):  {peek_significant} ({peek_significant/n_experiments:.1%})")
print(f"  Peeking inflates false positive rate by "
      f"{peek_significant/max(final_significant,1):.1f}x")

# Pitfall 2: Novelty/primacy effects
print(f"\nPitfall 2: NOVELTY EFFECT\n")

days = 14
base_conversion = 0.10

daily_A = []
daily_B = []

for day in range(days):
    n_daily = 1000
    # Control: stable conversion
    conv_A = np.random.binomial(n_daily, base_conversion)

    # Treatment: novelty boost that decays
    novelty_boost = 0.03 * np.exp(-day / 3)  # decays over ~3 days
    conv_B = np.random.binomial(n_daily, base_conversion + novelty_boost)

    daily_A.append(conv_A / n_daily)
    daily_B.append(conv_B / n_daily)

print(f"{'Day':>4} {'Control':>9} {'Treatment':>10} {'Lift':>8}")
print("-" * 35)
for day in range(days):
    lift = (daily_B[day] - daily_A[day]) / daily_A[day] * 100
    marker = " <-- novelty" if day < 3 else ""
    if day < 5 or day >= 12:
        print(f"{day:>4} {daily_A[day]:>9.1%} {daily_B[day]:>10.1%} {lift:>7.1f}%{marker}")
    elif day == 5:
        print(f"  ...")

avg_lift_early = np.mean([(daily_B[d] - daily_A[d]) / daily_A[d] for d in range(3)])
avg_lift_late = np.mean([(daily_B[d] - daily_A[d]) / daily_A[d] for d in range(7, 14)])
print(f"\n  Early lift (days 0-2): {avg_lift_early*100:.1f}%")
print(f"  Late lift (days 7-13): {avg_lift_late*100:.1f}%")
print(f"  If you stop the test early, you mistake novelty for real improvement.")


# ---------------------------------------------------------------------------
# 4. Monitoring Dashboard: What to Track
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("4. MONITORING CHECKLIST: WHAT TO TRACK IN PRODUCTION")
print("=" * 70)

# Simulate a monitoring dashboard
n_days = 30
baseline_acc = 0.88
baseline_latency = 45  # ms
baseline_throughput = 1000  # requests/sec

print(f"\n{'Day':>4} {'Accuracy':>9} {'P50 Lat':>8} {'P99 Lat':>8} "
      f"{'Error Rate':>11} {'Null Pred%':>10} {'Alert':>10}")
print("-" * 65)

for day in range(n_days):
    # Normal operation with occasional issues
    acc = baseline_acc + np.random.randn() * 0.01

    # Day 10: model starts degrading
    if day >= 10:
        acc -= 0.005 * (day - 10)

    # Day 20: latency spike (memory leak)
    p50_lat = baseline_latency + np.random.randn() * 5
    p99_lat = p50_lat * 2.5
    if day >= 20:
        p50_lat += 10 * (day - 20)
        p99_lat += 30 * (day - 20)

    # Day 15: feature pipeline starts returning nulls
    null_rate = 0.01
    if day >= 15:
        null_rate += 0.02 * (day - 15)

    error_rate = 0.001 + np.random.rand() * 0.002
    if day >= 22:
        error_rate += 0.01 * (day - 22)

    # Alert logic
    alerts = []
    if acc < 0.83:
        alerts.append("ACC")
    if p99_lat > 200:
        alerts.append("LAT")
    if null_rate > 0.05:
        alerts.append("NULL")
    if error_rate > 0.01:
        alerts.append("ERR")

    alert_str = ",".join(alerts) if alerts else ""

    if day % 3 == 0 or alerts:
        print(f"{day:>4} {acc:>9.1%} {p50_lat:>7.0f}ms {p99_lat:>7.0f}ms "
              f"{error_rate:>11.2%} {null_rate:>10.1%} {alert_str:>10}")

print(f"""
Key production monitoring signals:
  - Model accuracy / business metric (track daily)
  - Prediction latency (P50 and P99)
  - Feature null/missing rates (indicates pipeline failures)
  - Error rates (serving failures)
  - Input distribution statistics (detect drift)
  - Prediction distribution (detect model collapse)
""")


# ---------------------------------------------------------------------------
# 5. The Cascade of Failures
# ---------------------------------------------------------------------------
print("=" * 70)
print("5. CASCADING FAILURES: WHEN ONE MODEL BREAKS ANOTHER")
print("=" * 70)

# In production, models feed predictions to each other.
# When an upstream model is WRONG, downstream models get corrupted input
# and their own accuracy drops. Errors compound through the pipeline.

print("""
Each model: 95% accurate with correct input, only 20% with wrong input.
When Model A makes an error, Model B gets wrong input and is much more
likely to also be wrong, which then corrupts Model C.
""")

n_cascade = 10000
y_cascade = np.random.binomial(1, 0.5, n_cascade)

# Part 1: Pipeline depth
print(f"{'Pipeline Depth':>15} {'End-to-End Acc':>15} {'Error Rate':>12}")
print("-" * 45)

standalone_acc = 0.95
degraded_acc = 0.20  # accuracy when previous model was WRONG

for n_models in [1, 2, 3, 5, 10]:
    pred = y_cascade.copy()
    for _ in range(n_models):
        correct_input = (pred == y_cascade)
        p_correct = np.where(correct_input, standalone_acc, degraded_acc)
        model_correct = np.random.rand(n_cascade) < p_correct
        pred = np.where(model_correct, y_cascade, 1 - y_cascade)

    pipeline_acc = np.mean(pred == y_cascade)
    print(f"{n_models:>15} {pipeline_acc:>15.1%} {1 - pipeline_acc:>12.1%}")

print(f"\n  Each model alone: 95%. But 5 models in series: ~84%.")
print(f"  10 models in series: ~80%. Errors compound at every stage.\n")

# Part 2: Degrading Model A in a 3-model pipeline
print(f"{'Model A Acc':>12} {'Pipeline Acc':>13} {'Extra Error':>12}")
print("-" * 40)

for model_a_acc in [0.99, 0.95, 0.90, 0.85, 0.80, 0.70, 0.60]:
    pred = y_cascade.copy()
    # Model A
    correct_A = np.random.rand(n_cascade) < model_a_acc
    pred = np.where(correct_A, y_cascade, 1 - y_cascade)

    # Models B and C
    for _ in range(2):
        correct_input = (pred == y_cascade)
        p_correct = np.where(correct_input, 0.95, 0.20)
        model_correct = np.random.rand(n_cascade) < p_correct
        pred = np.where(model_correct, y_cascade, 1 - y_cascade)

    pipeline_acc = np.mean(pred == y_cascade)
    extra_error = model_a_acc - pipeline_acc
    print(f"{model_a_acc:>12.0%} {pipeline_acc:>13.1%} {extra_error:>12.1%}")

print("\nA 1% error in Model A cascades into ~10% pipeline error (10x amplification).")
print("Each stage compounds upstream errors. Monitor EVERY model independently.")
