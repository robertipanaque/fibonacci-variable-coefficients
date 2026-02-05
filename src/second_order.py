"""
Second-order linear recurrence solver (Algorithms B & C).

Implements:
    Algorithm B: Path-expansion (exact, exponential complexity)
    Algorithm C: Regime detection and collapse (efficient)
for:
    f_{n+2} = p(n) * f_{n+1} + q(n) * f_n, n >= 0
"""

import numpy as np
from typing import List, Tuple, Optional, Union
import math

# ==================== Helper Functions ====================

def _compute_qbar(p: List[float], q: List[float]) -> List[float]:
    """
    Compute scaled ratios: qbar[0] = q(0)/p(0)
                          qbar[j] = q(j)/(p(j-1)*p(j)) for j >= 1
    """
    qbar = [q[0] / p[0]] if p[0] != 0 else [0.0]
    for j in range(1, len(q)):
        if j-1 < len(p) and j < len(p) and p[j-1] != 0 and p[j] != 0:
            qbar.append(q[j] / (p[j-1] * p[j]))
        else:
            qbar.append(0.0)
    return qbar

def _product_p(p: List[float], start: int, end: int) -> float:
    """Compute product of p[t] from t=start to t=end-1."""
    if start >= end:
        return 1.0
    prod = 1.0
    for t in range(start, end):
        prod *= p[t]
    return prod

# ==================== Algorithm B: Path Expansion ====================

def _admissible_subsets(max_index: int, k: int) -> List[List[int]]:
    """
    Enumerate all k-subsets of {1,...,max_index} with no consecutive elements.
    This corresponds to Fibonacci combinatorial pattern.
    """
    result = []
    
    def backtrack(start: int, current: List[int]):
        if len(current) == k:
            result.append(current.copy())
            return
        for i in range(start, max_index + 1):
            if not current or i > current[-1] + 1:
                current.append(i)
                backtrack(i + 1, current)
                current.pop()
    
    backtrack(1, [])
    return result

def solve_second_order_path_expansion(p: List[float], 
                                     q: List[float], 
                                     c0: float, 
                                     c1: float, 
                                     n: int) -> float:
    """
    Algorithm B: Exact path-expansion solution (exponential complexity).
    Only practical for small n (n <= 20-25).
    """
    if n == 0:
        return c0
    if n == 1:
        return c1
    
    qbar = _compute_qbar(p, q)
    
    total = 0.0
    
    # Branch from c0
    max_k0 = n // 2
    for k in range(max_k0 + 1):
        subsets = _admissible_subsets(n - k, k)
        for subset in subsets:
            # Weight from qbar terms
            weight = 1.0
            for idx in subset:
                weight *= qbar[idx]
            
            # Product of p terms
            p_prod = _product_p(p, 0, n - 2 * k)
            
            total += c0 * weight * p_prod
    
    # Branch from c1
    max_k1 = (n - 1) // 2
    for k in range(max_k1 + 1):
        subsets = _admissible_subsets(n - k - 1, k)
        for subset in subsets:
            weight = 1.0
            for idx in subset:
                weight *= qbar[idx + 1]
            
            p_prod = _product_p(p, 1, n - 2 * k)
            
            total += c1 * weight * p_prod
    
    return total

# ==================== Algorithm C: Regime Detection ====================

def detect_regime(p: List[float], 
                 q: List[float], 
                 tol: float = 1e-12,
                 max_period: int = 12) -> Tuple[str, Optional[float], Optional[int]]:
    """
    Detect special regimes in the scaled ratios.
    
    Returns:
        ('constant', lambda, None) if qbar[j] = lambda for all j >= 1
        ('periodic', None, T) if qbar[j] is periodic with period T
        ('general', None, None) otherwise
    """
    qbar = _compute_qbar(p, q)
    
    if len(qbar) <= 1:
        return ('general', None, None)
    
    # Check constant regime (ignore qbar[0] which has different form)
    seq = qbar[1:]  # Only consider j >= 1
    lambda_val = seq[0]
    constant = all(abs(x - lambda_val) < tol for x in seq)
    
    if constant:
        return ('constant', lambda_val, None)
    
    # Check periodic regime
    for T in range(2, min(max_period, len(seq)) + 1):
        periodic = True
        for i in range(len(seq)):
            if abs(seq[i] - seq[i % T]) > tol:
                periodic = False
                break
        if periodic:
            return ('periodic', None, T)
    
    return ('general', None, None)

def solve_second_order_collapsed(p: List[float],
                                q: List[float],
                                c0: float,
                                c1: float,
                                n: int) -> float:
    """
    Algorithm C: Solve when qbar is constant (collapsible regime).
    Returns Binet-type closed form.
    """
    if n == 0:
        return c0
    if n == 1:
        return c1
    
    qbar = _compute_qbar(p, q)
    lam = qbar[1]  # Constant for j >= 1
    
    # Characteristic roots
    disc = 1.0 + 4.0 * lam
    if disc >= 0:
        sqrt_disc = math.sqrt(disc)
        r_plus = (1.0 + sqrt_disc) / 2.0
        r_minus = (1.0 - sqrt_disc) / 2.0
    else:
        sqrt_disc = math.sqrt(-disc)
        r_plus = complex(0.5, 0.5 * sqrt_disc)
        r_minus = complex(0.5, -0.5 * sqrt_disc)
    
    # Product of p(t) from t=0 to n-2
    Pn = _product_p(p, 0, n-1)  # Adjusted index
    
    # Binet-type formula
    if isinstance(r_plus, complex) or abs(r_plus - r_minus) > 1e-12:
        num = (qbar[0] * c0 + r_plus * c1) * (r_plus ** (n-1)) \
              - (qbar[0] * c0 + r_minus * c1) * (r_minus ** (n-1))
        den = r_plus - r_minus
        return Pn * (num / den)
    else:
        # Repeated roots case
        r = r_plus
        return Pn * ((qbar[0] * c0 + r * c1) * (r ** (n-1)) \
                     + (n-1) * (c1 - qbar[0] * c0) * (r ** (n-2)))

def solve_second_order_iterative(p: List[float],
                                q: List[float],
                                c0: float,
                                c1: float,
                                n: int) -> float:
    """
    Safe iterative solver for general case (O(n) complexity).
    Used as fallback when no special structure is detected.
    """
    if n == 0:
        return c0
    if n == 1:
        return c1
    
    fn_2, fn_1 = c0, c1
    for k in range(2, n+1):
        fn = p[k-2] * fn_1 + q[k-2] * fn_2
        fn_2, fn_1 = fn_1, fn
    
    return fn_1

def solve_second_order(p: List[float],
                      q: List[float],
                      c0: float,
                      c1: float,
                      n: int,
                      detect: bool = True) -> float:
    """
    Main solver for second-order recurrences (Algorithm C with fallback).
    
    Parameters
    ----------
    p, q : coefficient sequences (length >= n)
    c0, c1 : initial conditions
    n : index to compute
    detect : if True, attempt regime detection and collapse
    
    Returns
    -------
    float
        Solution f_n
    """
    if not detect or n <= 2:
        return solve_second_order_iterative(p, q, c0, c1, n)
    
    regime, lam, period = detect_regime(p, q)
    
    if regime == 'constant':
        return solve_second_order_collapsed(p, q, c0, c1, n)
    else:
        # General case: use iterative method
        return solve_second_order_iterative(p, q, c0, c1, n)

# ==================== Example Usage ====================

if __name__ == "__main__":
    # Example 1: Constant scaled ratio (collapsible)
    print("=== Example 1: Constant scaled ratio ===")
    N = 10
    p_seq = [k+1 for k in range(max(N, 2))]
    q_seq = [0.3 * k * (k+1) for k in range(max(N, 2))]
    
    f10 = solve_second_order(p_seq, q_seq, c0=1.0, c1=0.5, n=10)
    print(f"f_10 (with collapse) = {f10:.6f}")
    
    # Example 2: Verify with path expansion for small n
    print("\n=== Example 2: Verification (n=5) ===")
    n_small = 5
    f_path = solve_second_order_path_expansion(p_seq, q_seq, 1.0, 0.5, n_small)
    f_iter = solve_second_order_iterative(p_seq, q_seq, 1.0, 0.5, n_small)
    print(f"Path expansion: {f_path:.6f}")
    print(f"Iterative:      {f_iter:.6f}")
    print(f"Difference:     {abs(f_path - f_iter):.2e}")
    
    # Example 3: Regime detection
    print("\n=== Example 3: Regime detection ===")
    regime, lam, period = detect_regime(p_seq, q_seq)
    print(f"Regime: {regime}, lambda: {lam}, period: {period}")
