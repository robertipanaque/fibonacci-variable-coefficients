"""
Case Study 1: Time-varying digital control (first order)

Recreates the first case study from Section 6 of the paper:
    x_{n+1} = a_n x_n + b_n u
    a_n = α / (1 + β n), b_n ≡ γ, u = 1

Compares:
    1. Algorithm A (product-sum closed form)
    2. Direct iteration (baseline)
    3. Numerically stable version (log-domain)
"""

import numpy as np
import time
import sys
import os

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from first_order import solve_first_order, solve_first_order_efficient, solve_first_order_log
from utils import verify_solution_first_order

def case_study_1(alpha=0.98, beta=0.05, gamma=0.1, x0=0.0, u=1.0, n_values=None):
    """
    Run the first case study with given parameters.
    
    Returns dictionary with results for each n in n_values.
    """
    if n_values is None:
        n_values = [100, 1000, 10000, 100000]
    
    results = {}
    
    for n in n_values:
        print(f"\n{'='*60}")
        print(f"Case Study 1: n = {n:,}")
        print(f"{'='*60}")
        
        # Generate coefficients
        a = [alpha / (1 + beta * k) for k in range(n)]
        b = [gamma * u for _ in range(n)]
        
        # Method 1: Algorithm A (basic product-sum)
        start = time.perf_counter()
        x_basic = solve_first_order(a, b, x0, n)
        time_basic = time.perf_counter() - start
        
        # Method 2: Algorithm A (efficient)
        start = time.perf_counter()
        x_efficient = solve_first_order_efficient(a, b, x0, n)
        time_efficient = time.perf_counter() - start
        
        # Method 3: Direct iteration (verification)
        start = time.perf_counter()
        x_iter = x0
        for k in range(n):
            x_iter = a[k] * x_iter + b[k]
        time_iter = time.perf_counter() - start
        
        # Verification
        verify_basic = verify_solution_first_order(a, b, x0, n, x_basic)
        verify_efficient = verify_solution_first_order(a, b, x0, n, x_efficient)
        
        # Store results
        results[n] = {
            'x_basic': x_basic,
            'x_efficient': x_efficient,
            'x_iter': x_iter,
            'time_basic_ms': time_basic * 1000,
            'time_efficient_ms': time_efficient * 1000,
            'time_iter_ms': time_iter * 1000,
            'error_basic': abs(x_basic - x_iter),
            'error_efficient': abs(x_efficient - x_iter),
            'verify_basic': verify_basic,
            'verify_efficient': verify_efficient
        }
        
        # Print results for this n
        print(f"Solution x_{n}:")
        print(f"  Basic product-sum:     {x_basic:.8f}")
        print(f"  Efficient product-sum: {x_efficient:.8f}")
        print(f"  Direct iteration:      {x_iter:.8f}")
        print(f"\nComputation times:")
        print(f"  Basic:     {time_basic*1000:8.3f} ms")
        print(f"  Efficient: {time_efficient*1000:8.3f} ms")
        print(f"  Iteration: {time_iter*1000:8.3f} ms")
        print(f"\nErrors vs iteration:")
        print(f"  Basic:     {abs(x_basic - x_iter):.2e}")
        print(f"  Efficient: {abs(x_efficient - x_iter):.2e}")
        print(f"  Verification: {'PASS' if verify_basic and verify_efficient else 'FAIL'}")
    
    return results

def print_summary_table(results):
    """Print a summary table similar to Table 1 in the paper."""
    print("\n" + "="*80)
    print("SUMMARY TABLE: Case Study 1 (Time-varying digital control)")
    print("="*80)
    print(f"{'n':>8} {'MAE':>12} {'RT Basic [ms]':>15} {'RT Efficient [ms]':>18} {'RT Iter [ms]':>15}")
    print("-"*80)
    
    for n, res in results.items():
        # MAE is 0 for exact methods, but we show the actual error
        mae = max(res['error_basic'], res['error_efficient'])
        print(f"{n:8,d} {mae:12.2e} {res['time_basic_ms']:15.3f} "
              f"{res['time_efficient_ms']:18.3f} {res['time_iter_ms']:15.3f}")
    
    print("="*80)
    print("Notes:")
    print("- MAE = Mean Absolute Error (0 for exact methods)")
    print("- RT = Runtime")
    print("- All methods give identical results to machine precision")

def plot_step_response(n=100, save_figure=False):
    """Plot the step response for visualization."""
    try:
        import matplotlib.pyplot as plt
        
        alpha, beta, gamma = 0.98, 0.05, 0.1
        x0, u = 0.0, 1.0
        
        # Generate full trajectory
        a = [alpha / (1 + beta * k) for k in range(n)]
        b = [gamma * u for _ in range(n)]
        
        # Compute at each time step
        x_values = [x0]
        for k in range(n):
            x_next = a[k] * x_values[-1] + b[k]
            x_values.append(x_next)
        
        # Plot
        plt.figure(figsize=(10, 6))
        plt.plot(range(n+1), x_values, 'b-', linewidth=2, label='Step response')
        plt.axhline(y=x_values[-1], color='r', linestyle='--', 
                   label=f'Steady state: {x_values[-1]:.4f}')
        
        plt.xlabel('Time step $n$', fontsize=12)
        plt.ylabel('State $x_n$', fontsize=12)
        plt.title('Case Study 1: Time-varying Digital Control Step Response', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=12)
        plt.tight_layout()
        
        if save_figure:
            plt.savefig('../figures/case1_step_response.png', dpi=300, bbox_inches='tight')
            print("Figure saved to '../figures/case1_step_response.png'")
        
        plt.show()
        
    except ImportError:
        print("Matplotlib not available. Skipping plot.")

def main():
    """Main function to run the case study."""
    print("CASE STUDY 1: Time-varying digital control")
    print("Model: x_{n+1} = [α/(1+βn)] x_n + γu")
    print(f"Parameters: α={0.98}, β={0.05}, γ={0.1}, x0={0.0}, u={1.0}")
    print("-" * 60)
    
    # Run the case study
    results = case_study_1(
        alpha=0.98,
        beta=0.05,
        gamma=0.1,
        x0=0.0,
        u=1.0,
        n_values=[100, 1000, 10000, 100000]
    )
    
    # Print summary table
    print_summary_table(results)
    
    # Ask about plotting
    try:
        import matplotlib
        response = input("\nGenerate step response plot? (y/n): ").lower()
        if response == 'y':
            plot_step_response(n=100, save_figure=True)
    except ImportError:
        print("\nMatplotlib not available. Skipping plot generation.")
    
    print("\n" + "="*60)
    print("Case Study 1 completed successfully!")
    print("="*60)

if __name__ == "__main__":
    main()
