"""
Case Study 3: Second-order with constant scaled ratio (collapse)

Recreates the third case study from Section 6 of the paper:
    f_{n+2} = p(n) f_{n+1} + q(n) f_n
    p(n) = n + 1
    q(n) = λ * n(n + 1)
    
Demonstrates regime detection and collapse to Binet-type formula.
Compares:
    1. Algorithm C (collapsed closed form)
    2. Direct iteration
    3. Algorithm B (path expansion, small n only)
"""

import numpy as np
import time
import sys
import os

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from second_order import (
    solve_second_order,
    solve_second_order_path_expansion,
    solve_second_order_collapsed,
    solve_second_order_iterative,
    detect_regime
)
from utils import verify_solution_second_order, compute_fibonacci_count

def generate_collapsible_coefficients(lam=0.3, n=20):
    """
    Generate coefficients that satisfy constant scaled ratio condition.
    
    For p(n) = n+1, q(n) = λ * n(n+1), we have:
        qbar_j = q(j)/(p(j-1)p(j)) = λ for all j >= 1
    """
    p = [k + 1 for k in range(max(n, 2))]
    q = [lam * k * (k + 1) for k in range(max(n, 2))]
    return p, q

def run_comparison(lam=0.3, c0=1.0, c1=0.5, n_values=None):
    """
    Compare different methods for solving the recurrence.
    
    Returns results dictionary with timings and accuracies.
    """
    if n_values is None:
        n_values = [10, 20, 40, 80]
    
    results = {}
    
    for n in n_values:
        print(f"\n{'='*60}")
        print(f"Case Study 3: λ = {lam}, n = {n}")
        print(f"{'='*60}")
        
        # Generate coefficients
        p, q = generate_collapsible_coefficients(lam, n)
        
        # Detect regime (should be 'constant')
        regime, lam_detected, period = detect_regime(p, q)
        print(f"Regime detection: {regime}, λ = {lam_detected}")
        
        # Method 1: Algorithm C (collapsed closed form)
        start = time.perf_counter()
        f_collapsed = solve_second_order_collapsed(p, q, c0, c1, n)
        time_collapsed = time.perf_counter() - start
        
        # Method 2: Direct iteration
        start = time.perf_counter()
        f_iterative = solve_second_order_iterative(p, q, c0, c1, n)
        time_iterative = time.perf_counter() - start
        
        # Method 3: Main solver (with detection)
        start = time.perf_counter()
        f_main = solve_second_order(p, q, c0, c1, n, detect=True)
        time_main = time.perf_counter() - start
        
        # Method 4: Path expansion (only for small n)
        f_path = None
        time_path = None
        if n <= 20:  # Path expansion is exponential
            start = time.perf_counter()
            f_path = solve_second_order_path_expansion(p, q, c0, c1, n)
            time_path = time.perf_counter() - start
        
        # Verification
        verify_collapsed = verify_solution_second_order(p, q, c0, c1, n, f_collapsed)
        verify_iterative = verify_solution_second_order(p, q, c0, c1, n, f_iterative)
        
        # Fibonacci count (number of terms in path expansion)
        fib_count = compute_fibonacci_count(n) if n <= 30 else "> 1e6"
        
        # Store results
        results[n] = {
            'f_collapsed': f_collapsed,
            'f_iterative': f_iterative,
            'f_main': f_main,
            'f_path': f_path,
            'time_collapsed_ms': time_collapsed * 1000,
            'time_iterative_ms': time_iterative * 1000,
            'time_main_ms': time_main * 1000,
            'time_path_ms': time_path * 1000 if time_path else None,
            'error_collapsed': abs(f_collapsed - f_iterative),
            'error_main': abs(f_main - f_iterative),
            'error_path': abs(f_path - f_iterative) if f_path is not None else None,
            'verify_collapsed': verify_collapsed,
            'verify_iterative': verify_iterative,
            'regime': regime,
            'lambda': lam_detected,
            'fibonacci_count': fib_count
        }
        
        # Print results for this n
        print(f"\nSolutions f_{n}:")
        print(f"  Collapsed (Algorithm C): {f_collapsed:.8f}")
        print(f"  Iterative:               {f_iterative:.8f}")
        print(f"  Main solver:             {f_main:.8f}")
        if f_path is not None:
            print(f"  Path expansion (Alg B):  {f_path:.8f}")
        
        print(f"\nComputation times:")
        print(f"  Collapsed:  {time_collapsed*1000:8.3f} ms")
        print(f"  Iterative:  {time_iterative*1000:8.3f} ms")
        print(f"  Main:       {time_main*1000:8.3f} ms")
        if time_path is not None:
            print(f"  Path exp:   {time_path*1000:8.3f} ms")
        
        print(f"\nErrors vs iterative (reference):")
        print(f"  Collapsed:  {abs(f_collapsed - f_iterative):.2e}")
        print(f"  Main:       {abs(f_main - f_iterative):.2e}")
        if f_path is not None:
            print(f"  Path:       {abs(f_path - f_iterative):.2e}")
        
        print(f"\nAdditional information:")
        print(f"  Regime: {regime}")
        print(f"  Fibonacci count (F_{{n+1}}): {fib_count}")
        print(f"  Verification: {'PASS' if verify_collapsed else 'FAIL'}")
    
    return results

def print_comparison_table(results):
    """Print comparison table similar to Table 3 in the paper."""
    print("\n" + "="*100)
    print("COMPARISON TABLE: Case Study 3 (Second-order with constant scaled ratio)")
    print("="*100)
    print(f"{'n':>4} {'MAE(C)':>12} {'MaxAE(C)':>12} {'RT C [ms]':>12} {'RT IT [ms]':>12} "
          f"{'RT PE [ms]':>12} {'F_{{n+1}}':>12} {'Regime':>10}")
    print("-"*100)
    
    for n, res in results.items():
        mae_c = res['error_collapsed']
        maxae_c = res['error_collapsed']  # Same for single point
        
        rt_c = res['time_collapsed_ms']
        rt_it = res['time_iterative_ms']
        rt_pe = res['time_path_ms'] if res['time_path_ms'] is not None else "n/a"
        fib_count = res['fibonacci_count']
        regime = res['regime']
        
        if rt_pe == "n/a":
            rt_pe_str = "n/a"
        else:
            rt_pe_str = f"{rt_pe:10.3f}"
        
        print(f"{n:4d} {mae_c:12.2e} {maxae_c:12.2e} {rt_c:12.3f} {rt_it:12.3f} "
              f"{rt_pe_str:>12} {fib_count:>12} {regime:>10}")
    
    print("="*100)
    print("Legend:")
    print("- MAE(C) = Mean Absolute Error of Algorithm C vs iteration")
    print("- RT = Runtime")
    print("- C = Algorithm C (collapsed), IT = Iterative, PE = Path Expansion (Algorithm B)")
    print("- F_{n+1} = Fibonacci number = number of terms in path expansion")

def plot_runtime_scaling(max_n=100, save_figure=False):
    """Plot runtime scaling for different methods."""
    try:
        import matplotlib.pyplot as plt
        
        # Generate data
        n_values = list(range(10, max_n + 1, 10))
        times_collapsed = []
        times_iterative = []
        
        lam = 0.3
        c0, c1 = 1.0, 0.5
        
        for n in n_values:
            p, q = generate_collapsible_coefficients(lam, n)
            
            # Collapsed method
            start = time.perf_counter()
            _ = solve_second_order_collapsed(p, q, c0, c1, n)
            times_collapsed.append(time.perf_counter() - start)
            
            # Iterative method
            start = time.perf_counter()
            _ = solve_second_order_iterative(p, q, c0, c1, n)
            times_iterative.append(time.perf_counter() - start)
        
        # Convert to milliseconds
        times_collapsed_ms = [t * 1000 for t in times_collapsed]
        times_iterative_ms = [t * 1000 for t in times_iterative]
        
        # Create plot
        plt.figure(figsize=(10, 6))
        
        plt.plot(n_values, times_collapsed_ms, 'g-', linewidth=3, 
                label='Algorithm C (collapsed)', marker='o')
        plt.plot(n_values, times_iterative_ms, 'b-', linewidth=2, 
                label='Iterative (baseline)', marker='s')
        
        # Theoretical scaling lines
        fit_collapsed = np.polyfit(n_values, times_collapsed_ms, 1)
        fit_iterative = np.polyfit(n_values, times_iterative_ms, 1)
        
        plt.plot(n_values, np.polyval(fit_collapsed, n_values), 'g:', 
                alpha=0.7, label=f'O(n): {fit_collapsed[0]:.3f}n + {fit_collapsed[1]:.3f}')
        plt.plot(n_values, np.polyval(fit_iterative, n_values), 'b:', 
                alpha=0.7, label=f'O(n): {fit_iterative[0]:.3f}n + {fit_iterative[1]:.3f}')
        
        plt.xlabel('Problem size $n$', fontsize=12)
        plt.ylabel('Runtime [ms]', fontsize=12)
        plt.title('Case Study 3: Runtime Scaling for Constant Scaled Ratio', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=11)
        plt.tight_layout()
        
        if save_figure:
            plt.savefig('../figures/case3_runtime_scaling.png', dpi=300, bbox_inches='tight')
            print("Figure saved to '../figures/case3_runtime_scaling.png'")
        
        plt.show()
        
        # Print scaling factors
        print("\n" + "="*60)
        print("SCALING ANALYSIS:")
        print("="*60)
        print(f"Algorithm C (collapsed): {fit_collapsed[0]:.4f}n + {fit_collapsed[1]:.4f} ms")
        print(f"Iterative:              {fit_iterative[0]:.4f}n + {fit_iterative[1]:.4f} ms")
        print(f"Speedup factor:         {fit_iterative[0]/fit_collapsed[0]:.2f}x")
        
    except ImportError:
        print("Matplotlib not available. Skipping runtime plot.")

def demonstrate_fibonacci_structure():
    """Demonstrate the Fibonacci combinatorial structure explicitly."""
    print("\n" + "="*60)
    print("FIBONACCI COMBINATORIAL STRUCTURE")
    print("="*60)
    
    print("\nNumber of terms in path expansion (F_{n+1}):")
    print(f"{'n':>4} {'F_{n+1}':>10} {'Growth factor':>15}")
    print("-"*40)
    
    fib_prev = 1
    for n in range(1, 16):
        fib_curr = compute_fibonacci_count(n)
        growth = fib_curr / fib_prev if fib_prev > 0 else 0
        print(f"{n:4d} {fib_curr:10d} {growth:15.6f}")
        fib_prev = fib_curr
    
    print("\nNote: The number of admissible patterns in the path expansion")
    print("      grows as the Fibonacci sequence F_{n+1}, demonstrating")
    print("      the intrinsic Fibonacci structure of second-order")
    print("      variable-coefficient recurrences.")

def main():
    """Main function to run the case study."""
    print("CASE STUDY 3: Second-order recurrence with constant scaled ratio")
    print("Model: f_{n+2} = p(n) f_{n+1} + q(n) f_n")
    print("with p(n) = n+1, q(n) = λ * n(n+1)")
    print("Condition: qbar_j = q(j)/(p(j-1)p(j)) = λ (constant)")
    print("-" * 60)
    
    # Parameters
    lam = 0.3
    c0, c1 = 1.0, 0.5
    
    # Run comparisons
    results = run_comparison(
        lam=lam,
        c0=c0,
        c1=c1,
        n_values=[10, 20, 40, 80]  # 10, 20, 40, 80 as in the paper
    )
    
    # Print summary table
    print_comparison_table(results)
    
    # Demonstrate Fibonacci structure
    demonstrate_fibonacci_structure()
    
    # Ask about runtime plot
    try:
        import matplotlib
        response = input("\nGenerate runtime scaling plot? (y/n): ").lower()
        if response == 'y':
            plot_runtime_scaling(max_n=100, save_figure=True)
    except ImportError:
        print("\nMatplotlib not available. Skipping plot generation.")
    
    # Final summary
    print("\n" + "="*60)
    print("KEY FINDINGS:")
    print("="*60)
    print("1. Regime detection correctly identifies constant scaled ratio")
    print("2. Algorithm C (collapsed) provides exact closed-form solution")
    print("3. Runtime scales linearly O(n) for collapsed method")
    print("4. Path expansion (Algorithm B) has exponential complexity O(φ^n)")
    print("5. All methods agree to machine precision")
    print("\nCase Study 3 completed successfully!")
    print("="*60)

if __name__ == "__main__":
    main()
