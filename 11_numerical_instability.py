"""
Chapter 19: Numerical and Computational Failures
=================================================
Demonstrates how floating-point arithmetic, numerical instability,
and computational shortcuts introduce silent errors in ML pipelines.

Key concepts:
  - Floating-point catastrophic cancellation
  - Numerically stable softmax and log-sum-exp
  - Vanishing and exploding gradients
  - Mixed-precision training pitfalls
  - Condition number and ill-conditioned problems
"""

import numpy as np

np.random.seed(42)


# ---------------------------------------------------------------------------
# 1. Catastrophic Cancellation
# ---------------------------------------------------------------------------
print("=" * 70)
print("1. CATASTROPHIC CANCELLATION: WHEN SUBTRACTION KILLS PRECISION")
print("=" * 70)

print("""
When subtracting two nearly-equal floating-point numbers,
most significant digits cancel, leaving only noise.
""")

# Variance calculation: naive vs stable
def variance_naive(x):
    """Naive formula: E[X^2] - (E[X])^2 -- numerically unstable!"""
    n = len(x)
    mean_sq = np.sum(x**2) / n
    sq_mean = (np.sum(x) / n)**2
    return mean_sq - sq_mean

def variance_stable(x):
    """Welford's algorithm -- numerically stable."""
    n = len(x)
    mean = 0.0
    M2 = 0.0
    for i in range(n):
        delta = x[i] - mean
        mean += delta / (i + 1)
        delta2 = x[i] - mean
        M2 += delta * delta2
    return M2 / n

print(f"{'Mean':>15} {'True Var':>12} {'Naive Var':>12} {'Stable Var':>12} {'Naive Error':>12}")
print("-" * 67)

for mean_val in [0, 1e3, 1e6, 1e9, 1e12]:
    x = np.random.randn(10000) * 0.01 + mean_val
    true_var = np.var(x)
    naive_var = variance_naive(x)
    stable_var = variance_stable(x)
    rel_err = abs(naive_var - true_var) / (true_var + 1e-30)
    print(f"{mean_val:>15.0f} {true_var:>12.6e} {naive_var:>12.6e} "
          f"{stable_var:>12.6e} {rel_err:>12.2e}")

print("\nWhen the mean is large, the naive formula subtracts two huge numbers")
print("to get a tiny result. The relative error can exceed 100%!")


# ---------------------------------------------------------------------------
# 2. Numerically Stable Softmax and Log-Sum-Exp
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("2. SOFTMAX OVERFLOW: THE IMPORTANCE OF THE MAX TRICK")
print("=" * 70)

def softmax_naive(logits):
    """Naive softmax -- overflows for large logits."""
    exp_logits = np.exp(logits)
    return exp_logits / np.sum(exp_logits)

def softmax_stable(logits):
    """Stable softmax -- subtract max first."""
    shifted = logits - np.max(logits)
    exp_shifted = np.exp(shifted)
    return exp_shifted / np.sum(exp_shifted)

print(f"{'Max Logit':>10} {'Naive Result':>25} {'Stable Result':>25}")
print("-" * 63)

for scale in [1, 10, 100, 500, 710, 1000]:
    logits = np.array([scale, scale - 1, scale - 2])
    try:
        naive = softmax_naive(logits)
        naive_str = f"[{naive[0]:.4f}, {naive[1]:.4f}, {naive[2]:.4f}]"
    except (RuntimeWarning, FloatingPointError):
        naive_str = "OVERFLOW"

    with np.errstate(over='ignore', invalid='ignore'):
        naive_raw = softmax_naive(logits)
        if np.any(np.isnan(naive_raw)) or np.any(np.isinf(naive_raw)):
            naive_str = "nan/inf (OVERFLOW)"

    stable = softmax_stable(logits)
    stable_str = f"[{stable[0]:.4f}, {stable[1]:.4f}, {stable[2]:.4f}]"

    print(f"{scale:>10} {naive_str:>25} {stable_str:>25}")

print("\nFor logits > 709, exp() returns inf in float64.")
print("The max-subtraction trick prevents this with zero extra cost.")


# ---------------------------------------------------------------------------
# 3. Vanishing and Exploding Gradients
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("3. VANISHING & EXPLODING GRADIENTS IN DEEP NETWORKS")
print("=" * 70)

# Simulate gradient flow through L layers
# For a linear network: grad = prod(W_l) * upstream_grad

def gradient_magnitude(depth, weight_scale, width=64):
    """Compute gradient magnitude after passing through L layers."""
    grad = np.ones(width)
    for _ in range(depth):
        W = np.random.randn(width, width) * weight_scale
        grad = W.T @ grad
    return np.linalg.norm(grad)

print(f"{'Depth':>6} {'scale=0.5':>12} {'scale=1/sqrt(n)':>16} "
      f"{'scale=1.0':>12} {'scale=1.5':>12}")
print("-" * 62)

for depth in [1, 5, 10, 20, 50, 100]:
    grad_small = gradient_magnitude(depth, 0.5 / 8)
    grad_xavier = gradient_magnitude(depth, 1 / np.sqrt(64))
    grad_one = gradient_magnitude(depth, 1.0 / 8)
    grad_large = gradient_magnitude(depth, 1.5 / 8)

    print(f"{depth:>6} {grad_small:>12.2e} {grad_xavier:>16.2e} "
          f"{grad_one:>12.2e} {grad_large:>12.2e}")

print(f"\nWith wrong initialization scale:")
print(f"  Too small -> gradients vanish (approach 0)")
print(f"  Too large -> gradients explode (approach infinity)")
print(f"  Xavier (1/sqrt(n)) -> gradients stay stable across depth")


# ---------------------------------------------------------------------------
# 4. Condition Number: When Your Problem Is Ill-Posed
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("4. CONDITION NUMBER: ILL-CONDITIONED REGRESSION")
print("=" * 70)

print("""
The condition number kappa(A) = sigma_max / sigma_min measures
how much output error is amplified by input perturbation.

For linear regression A*w = b:
  Relative error in w <= kappa(A) * relative error in b
""")

n, d_cond = 100, 5

print(f"\n{'Condition #':>12} {'||w_true||':>11} {'||w_hat||':>10} "
      f"{'Relative Error':>15} {'Status':>12}")
print("-" * 65)

for kappa_target in [1, 10, 100, 1000, 1e6, 1e10]:
    # Create matrix with specified condition number
    U, _, _ = np.linalg.svd(np.random.randn(n, d_cond), full_matrices=False)
    singular_values = np.logspace(0, -np.log10(kappa_target), d_cond)
    V = np.linalg.svd(np.random.randn(d_cond, d_cond))[0]
    A = U * singular_values @ V.T

    w_true = np.ones(d_cond)
    b = A @ w_true + np.random.randn(n) * 0.001  # tiny noise

    w_hat = np.linalg.lstsq(A, b, rcond=None)[0]

    actual_kappa = np.linalg.cond(A)
    rel_err = np.linalg.norm(w_hat - w_true) / np.linalg.norm(w_true)

    status = "OK" if rel_err < 0.01 else "DEGRADED" if rel_err < 1 else "FAILURE"
    print(f"{actual_kappa:>12.1e} {np.linalg.norm(w_true):>11.3f} "
          f"{np.linalg.norm(w_hat):>10.3f} {rel_err:>15.2e} {status:>12}")

print("\nHigh condition numbers amplify tiny noise into large solution errors.")
print("Multicollinear features (common in ML) create ill-conditioned problems.")


# ---------------------------------------------------------------------------
# 5. Mixed-Precision Arithmetic: float16 vs float32
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("5. MIXED PRECISION: WHEN float16 FAILS")
print("=" * 70)

# Simulate precision effects
print(f"\n{'Operation':<35} {'float64':>14} {'float32':>14} {'float16':>14}")
print("-" * 80)

# Accumulation error
n_sum = 10000
values = np.random.randn(n_sum) * 0.01

sum_64 = np.sum(values.astype(np.float64))
sum_32 = np.sum(values.astype(np.float32))
sum_16 = np.sum(values.astype(np.float16))
print(f"{'Sum of 10000 small values':<35} {sum_64:>14.6f} {float(sum_32):>14.6f} {float(sum_16):>14.6f}")

# Large + small
large = 1000.0
small = 0.001
result_64 = np.float64(large) + np.float64(small)
result_32 = np.float32(large) + np.float32(small)
result_16 = np.float16(large) + np.float16(small)
print(f"{'1000 + 0.001':<35} {float(result_64):>14.6f} {float(result_32):>14.6f} {float(result_16):>14.6f}")

# Softmax with large logits
logits_mix = np.array([100.0, 99.0, 98.0])
sm_64 = softmax_stable(logits_mix.astype(np.float64))
sm_32 = softmax_stable(logits_mix.astype(np.float32))

with np.errstate(over='ignore', invalid='ignore'):
    logits_16 = logits_mix.astype(np.float16)
    shifted = logits_16 - np.max(logits_16)
    exp_shifted = np.exp(shifted.astype(np.float32))
    sm_16 = exp_shifted / np.sum(exp_shifted)

print(f"{'softmax([100,99,98])[0]':<35} {sm_64[0]:>14.6f} {sm_32[0]:>14.6f} {sm_16[0]:>14.6f}")

# Gradient of cross-entropy near 0 and 1
p = 0.999
grad_64 = -1 / np.float64(p)
grad_32 = -1 / np.float32(p)
grad_16 = -1 / np.float16(p)
print(f"{'-1/0.999 (grad near boundary)':<35} {float(grad_64):>14.6f} {float(grad_32):>14.6f} {float(grad_16):>14.6f}")

# Maximum representable values
print(f"\n{'Property':<35} {'float64':>14} {'float32':>14} {'float16':>14}")
print("-" * 80)
print(f"{'Max value':<35} {np.finfo(np.float64).max:>14.2e} {np.finfo(np.float32).max:>14.2e} {np.finfo(np.float16).max:>14.2e}")
print(f"{'Smallest normal':<35} {np.finfo(np.float64).tiny:>14.2e} {np.finfo(np.float32).tiny:>14.2e} {np.finfo(np.float16).tiny:>14.2e}")
print(f"{'Machine epsilon':<35} {np.finfo(np.float64).eps:>14.2e} {np.finfo(np.float32).eps:>14.2e} {np.finfo(np.float16).eps:>14.2e}")

print(f"\nfloat16 has only ~3 decimal digits of precision and max value ~65500.")
print(f"Gradient accumulation, loss scaling, and normalization statistics")
print(f"must stay in float32 to avoid training instabilities.")
