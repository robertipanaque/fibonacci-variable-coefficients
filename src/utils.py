"""
Utility functions for the variable-coefficient recurrence framework.
"""

import numpy as np
from typing import List, Tuple, Optional
from .first_order import solve_first_order_efficient
from .second_order import solve_second_order, detect_regime

def generate_time_varying_coefficients(n: int, 
                                      coeff_type: str = 'periodic',
                                      **kwargs) -> Tuple[List[float], List[float]]:
    """
    Generate example coefficient sequences for testing.
    
    Parameters
    ----------
    n : int
        Length of sequences
    coeff_type : str
        Type of coefficients: 'constant', 'linear', 'periodic', 'exponential'
    **kwargs : additional parameters
    
    Returns
    -------
    tuple of (a or p sequence, b or q sequence)
    """
    if coeff_type == 'constant':
        a = [kwargs.get('a0', 0.8)] * n
        b = [kwargs.get('b0', 0.2)] * n
        return a, b
    
    elif coeff_type == 'linear':
        a = [kwargs.get('a_slope', 0.01) * k + kwargs.get('a_intercept', 0.8) 
             for k in range(n)]
        b = [kwargs.get('b_slope', 0.005) * k + kwargs.get('b_intercept', 0.1) 
             for k in range(n)]
        return a, b
    
    elif coeff_type == 'periodic':
        period = kwargs.get('period', 10)
        amplitude = kwargs.get('amplitude', 0.2)
        offset = kwargs.get('offset', 0.8)
        a = [offset + amplitude * np.sin(2 * np.pi * k / period) 
             for k in range(n)]
        b = [0.1 + 0.05 * np.cos(2 * np.pi * k / period) 
             for k in range(n)]
        return a, b
    
    elif coeff_type == 'exponential':
        a = [kwargs.get('a0', 0.9) * np.exp(kwargs.get('alpha', -0.01) * k) 
             for k in range(n)]
        b = [kwargs.get('b0', 0.1) * np.exp(kwargs.get('beta', -0.005) * k) 
             for k in range(n)]
        return a, b
    
    else:
        raise ValueError(f"Unknown coefficient type: {coeff_type}")

def verify_solution_first_order(a: List[float], 
                               b: List[float], 
                               x0: float, 
                               n: int,
                               solution: float,
                               tol: float = 1e-10) -> bool:
    """
    Verify a first-order solution by direct iteration.
    """
    x = x0
    for k in range(n):
        x = a[k] * x + b[k]
    
    return abs(x - solution) < tol

def verify_solution_second_order(p: List[float],
                                q: List[float],
                                c0: float,
                                c1: float,
                                n: int,
                                solution: float,
                                tol: float = 1e-10) -> bool:
    """
    Verify a second-order solution by direct iteration.
    """
    if n == 0:
        return abs(c0 - solution) < tol
    if n == 1:
        return abs(c1 - solution) < tol
    
    fn_2, fn_1 = c0, c1
    for k in range(2, n+1):
        fn = p[k-2] * fn_1 + q[k-2] * fn_2
        fn_2, fn_1 = fn_1, fn
    
    return abs(fn_1 - solution) < tol

def compute_fibonacci_count(n: int) -> int:
    """
    Compute F_{n+1} = number of terms in the path expansion.
    
    This demonstrates the Fibonacci combinatorial structure.
    """
    if n <= 1:
        return 1
    
    fib_prev, fib_curr = 1, 1
    for _ in range(1, n):
        fib_next = fib_prev + fib_curr
        fib_prev, fib_curr = fib_curr, fib_next
    
    return fib_curr

def analyze_complexity(n_values: List[int]) -> dict:
    """
    Analyze computational complexity for different n.
    
    Returns dictionary with:
        - Fibonacci numbers F_{n+1} (path expansion term count)
        - Estimated operations
    """
    results = {}
    for n in n_values:
        fib_count = compute_fibonacci_count(n)
        results[n] = {
            'fibonacci_count': fib_count,
            'log10_fib_count': np.log10(fib_count),
            'n_operations': n,  # For iterative methods
            'expansion_operations': fib_count * n  # Rough estimate for path expansion
        }
    return results

def print_complexity_table(n_values: List[int] = [5, 10, 15, 20, 25]):
    """
    Print a table showing the exponential growth of path expansion terms.
    """
    print("\n" + "="*60)
    print("COMPLEXITY ANALYSIS: Fibonacci Growth of Path Expansion")
    print("="*60)
    print(f"{'n':>5} {'F_{n+1}':>15} {'log10(F_{n+1})':>15} {'Iterative O(n)':>15}")
    print("-"*60)
    
    for n in n_values:
        fib = compute_fibonacci_count(n)
        log_fib = np.log10(fib) if fib > 0 else 0
        print(f"{n:5d} {fib:15d} {log_fib:15.2f} {n:15d}")
    
    print("="*60)
    print("Note: F_{n+1} = number of terms in Algorithm B (path expansion)")
    print("      Demonstrates exponential vs linear complexity")

# Example usage
if __name__ == "__main__":
    # Generate test coefficients
    a_seq, b_seq = generate_time_varying_coefficients(10, 'periodic')
    print("Generated periodic coefficients:")
    print(f"a: {[f'{x:.3f}' for x in a_seq[:5]]}...")
    print(f"b: {[f'{x:.3f}' for x in b_seq[:5]]}...")
    
    # Compute Fibonacci counts
    print("\nFibonacci combinatorial counts (F_{n+1}):")
    for n in [5, 10, 15, 20]:
        print(f"  n={n}: F_{n+1} = {compute_fibonacci_count(n)}")
    
    # Print complexity table
    print_complexity_table([5, 10, 15, 20, 25])
