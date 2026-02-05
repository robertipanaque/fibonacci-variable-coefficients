"""
First-order linear recurrence solver (Algorithm A).

Implements the product-sum method for:
    x_{n+1} = a_n * x_n + b_n, n >= 0
"""

import numpy as np
from typing import List, Union

def solve_first_order(a: List[float], 
                     b: List[float], 
                     x0: float, 
                     n: int) -> float:
    """
    Compute x_n using the closed-form product-sum representation.
    
    Parameters
    ----------
    a : list of float
        Coefficient sequence a_k for k = 0,...,n-1
    b : list of float
        Forcing sequence b_k for k = 0,...,n-1
    x0 : float
        Initial condition x_0
    n : int
        Time index to compute (x_n)
    
    Returns
    -------
    float
        The solution x_n
    """
    if n == 0:
        return x0
    
    # Product of a_k from k=0 to n-1
    mu = 1.0
    for k in range(n):
        mu *= a[k]
    
    # Summation term
    S = 0.0
    for j in range(n):
        # Product of a_k from k=j+1 to n-1
        prod_suffix = 1.0
        for k in range(j+1, n):
            prod_suffix *= a[k]
        S += prod_suffix * b[j]
    
    return mu * x0 + S

def solve_first_order_efficient(a: List[float],
                               b: List[float],
                               x0: float,
                               n: int) -> float:
    """
    More efficient O(n) implementation using prefix products.
    
    Uses the representation:
        x_n = (∏_{k=0}^{n-1} a_k) * x0 
              + Σ_{j=0}^{n-1} (∏_{k=j+1}^{n-1} a_k) * b_j
    """
    if n == 0:
        return x0
    
    # Compute suffix products efficiently
    suffix_prods = [1.0] * (n + 1)
    for k in range(n-1, -1, -1):
        suffix_prods[k] = a[k] * suffix_prods[k+1]
    
    # Compute the solution
    result = suffix_prods[0] * x0
    for j in range(n):
        result += suffix_prods[j+1] * b[j]
    
    return result

def solve_first_order_log(a: List[float],
                         b: List[float],
                         x0: float,
                         n: int) -> float:
    """
    Numerically stable version using logarithms.
    Useful when products might overflow/underflow.
    """
    if n == 0:
        return x0
    
    # Compute log of absolute products
    log_mu = 0.0
    sign_mu = 1
    for k in range(n):
        log_mu += np.log(abs(a[k]))
        if a[k] < 0:
            sign_mu *= -1
    
    # For simplicity, this version handles the homogeneous part only
    # Full implementation would handle the summation similarly
    homogeneous = sign_mu * np.exp(log_mu) * x0
    
    return homogeneous  # Simplified version for demonstration

# Example usage
if __name__ == "__main__":
    # Example from the paper: x_{n+1} = ((n+1)/(n+2)) x_n + 1/(n+2)
    N = 10
    a_coeffs = [(k+1)/(k+2) for k in range(N)]
    b_coeffs = [1/(k+2) for k in range(N)]
    
    x10 = solve_first_order(a_coeffs, b_coeffs, x0=1.0, n=10)
    print(f"x_10 (basic) = {x10:.6f}")
    
    x10_eff = solve_first_order_efficient(a_coeffs, b_coeffs, x0=1.0, n=10)
    print(f"x_10 (efficient) = {x10_eff:.6f}")
    
    print(f"Difference: {abs(x10 - x10_eff):.2e}")
