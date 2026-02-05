"""
Case Study 2: Nonstationary AR(1)-type filter (first order)

Recreates the second case study from Section 6 of the paper:
    y_{n+1} = a_n y_n + w_n
    a_n = a_0 + δ sin(2πn/T)
    w_n = impulse at n=0

Analyzes impulse response and settling time.
"""

import numpy as np
import time
import sys
import os

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from first_order import solve_first_order_efficient
from utils import generate_time_varying_coefficients

def compute_impulse_response(a0=0.8, delta=0.1, T=20, n_steps=100):
    """
    Compute impulse response for the nonstationary AR(1) filter.
    
    Returns:
        y: impulse response sequence
        a: time-varying coefficients
        settling_time: steps until |y_n| < 1e-3 for 10 consecutive samples
    """
    # Generate time-varying coefficients
    a, _ = generate_time_varying_coefficients(
        n_steps, 
        coeff_type='periodic',
        offset=a0,
        amplitude=delta,
        period=T
    )
    
    # Impulse at n=0 (w_0 = 1, w_n = 0 for n>0)
    w = [1.0] + [0.0] * (n_steps - 1)
    
    # Compute response using efficient solver
    y = [0.0]  # y_0 = 0
    for n in range(1, n_steps + 1):
        y_n = solve_first_order_efficient(a[:n], w[:n], y0=0.0, n=n)
        y.append(y_n)
    
    # Compute settling time
    settling_time = None
    for i in range(10, len(y)):
        if all(abs(y[j]) < 1e-3 for j in range(i-9, i+1)):
            settling_time = i - 10
            break
    
    return np.array(y), np.array(a), settling_time

def run_parameter_sweep(parameter_sets):
    """
    Run case study for different parameter sets.
    
    Returns results dictionary similar to Table 2 in the paper.
    """
    results = {}
    
    for i, params in enumerate(parameter_sets):
        a0, delta, T = params
        print(f"\n{'='*60}")
        print(f"Parameter Set {i+1}: a0={a0}, δ={delta}, T={T}")
        print(f"{'='*60}")
        
        # Compute impulse response
        start_time = time.perf_counter()
        y, a, settling_time = compute_impulse_response(a0, delta, T, n_steps=200)
        comp_time = time.perf_counter() - start_time
        
        # Compute statistics
        max_amplitude = np.max(np.abs(y))
        energy = np.sum(y**2)
        
        # Verify via direct iteration
        y_verify = np.zeros_like(y)
        y_verify[0] = 0.0
        for n in range(1, len(y)):
            y_verify[n] = a[n-1] * y_verify[n-1] + (1.0 if n == 1 else 0.0)
        
        mae = np.mean(np.abs(y - y_verify))
        max_ae = np.max(np.abs(y - y_verify))
        
        # Store results
        results[i+1] = {
            'parameters': (a0, delta, T),
            'impulse_response': y,
            'coefficients': a,
            'settling_time': settling_time,
            'max_amplitude': max_amplitude,
            'energy': energy,
            'mae': mae,
            'max_ae': max_ae,
            'computation_time_ms': comp_time * 1000,
            'verification': mae < 1e-10
        }
        
        # Print summary
        print(f"Impulse response statistics:")
        print(f"  Settling time (<1e-3): {settling_time if settling_time else '>200'} steps")
        print(f"  Maximum amplitude:    {max_amplitude:.6f}")
        print(f"  Energy:               {energy:.6f}")
        print(f"\nVerification:")
        print(f"  MAE vs iteration:     {mae:.2e}")
        print(f"  Max AE vs iteration:  {max_ae:.2e}")
        print(f"  Computation time:     {comp_time*1000:.2f} ms")
        print(f"  Verification:         {'PASS' if mae < 1e-10 else 'FAIL'}")
    
    return results

def print_results_table(results):
    """Print results table similar to Table 2 in the paper."""
    print("\n" + "="*80)
    print("RESULTS TABLE: Case Study 2 (Nonstationary AR(1)-type filter)")
    print("="*80)
    print(f"{'Set':>4} {'a₀':>6} {'δ':>6} {'T':>4} {'MAE':>12} {'MaxAE':>12} {'Settling':>10}")
    print("-"*80)
    
    for set_id, res in results.items():
        a0, delta, T = res['parameters']
        settling = res['settling_time'] if res['settling_time'] else ">200"
        
        print(f"{set_id:4d} {a0:6.2f} {delta:6.2f} {T:4d} "
              f"{res['mae']:12.2e} {res['max_ae']:12.2e} {settling:>10}")
    
    print("="*80)
    print("Notes:")
    print("- MAE = Mean Absolute Error vs direct iteration")
    print("- MaxAE = Maximum Absolute Error")
    print("- Settling = Steps until |y_n| < 1e-3 for 10 consecutive samples")

def plot_impulse_responses(results, save_figure=False):
    """Plot impulse responses for all parameter sets."""
    try:
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(12, 8))
        
        for set_id, res in results.items():
            a0, delta, T = res['parameters']
            y = res['impulse_response'][:100]  # First 100 steps
            
            plt.subplot(2, 2, set_id)
            plt.plot(y, 'b-', linewidth=2, label=f'a₀={a0}, δ={delta}, T={T}')
            
            # Add envelope if delta > 0
            if delta > 0:
                n = len(y)
                envelope_upper = [(a0 + delta) ** k for k in range(n)]
                envelope_lower = [-(a0 + delta) ** k for k in range(n)]
                plt.fill_between(range(n), envelope_lower, envelope_upper, 
                                alpha=0.2, color='gray', label='Response envelope')
            
            plt.xlabel('Time step $n$', fontsize=10)
            plt.ylabel('$y_n$', fontsize=10)
            plt.title(f'Parameter Set {set_id}', fontsize=12)
            plt.grid(True, alpha=0.3)
            plt.legend(fontsize=9)
            
            # Mark settling time if found
            if res['settling_time']:
                plt.axvline(x=res['settling_time'], color='r', linestyle=':', 
                           alpha=0.7, label=f'Settling: {res["settling_time"]}')
        
        plt.suptitle('Case Study 2: Nonstationary AR(1) Filter Impulse Responses', 
                    fontsize=14, y=1.02)
        plt.tight_layout()
        
        if save_figure:
            plt.savefig('../figures/case2_impulse_response.png', dpi=300, bbox_inches='tight')
            print("Figure saved to '../figures/case2_impulse_response.png'")
        
        plt.show()
        
    except ImportError:
        print("Matplotlib not available. Skipping plot.")

def main():
    """Main function to run the case study."""
    print("CASE STUDY 2: Nonstationary AR(1)-type filter")
    print("Model: y_{n+1} = (a₀ + δ sin(2πn/T)) y_n + w_n")
    print("w_n = impulse at n=0")
    print("-" * 60)
    
    # Parameter sets from Table 2 in the paper
    parameter_sets = [
        (0.80, 0.00, 20),  # Constant case
        (0.80, 0.10, 20),  # Small modulation
        (0.80, 0.15, 30),  # Larger modulation, different period
    ]
    
    # Run the case study
    results = run_parameter_sweep(parameter_sets)
    
    # Print summary table
    print_results_table(results)
    
    # Ask about plotting
    try:
        import matplotlib
        response = input("\nGenerate impulse response plots? (y/n): ").lower()
        if response == 'y':
            plot_impulse_responses(results, save_figure=True)
    except ImportError:
        print("\nMatplotlib not available. Skipping plot generation.")
    
    # Additional analysis
    print("\n" + "="*60)
    print("Additional Analysis:")
    print("="*60)
    
    # Compare settling times
    print("\nSettling time comparison:")
    for set_id, res in results.items():
        a0, delta, T = res['parameters']
        settling = res['settling_time'] if res['settling_time'] else ">200"
        print(f"  Set {set_id} (δ={delta}, T={T}): {settling} steps")
    
    # Effect of modulation
    print("\nEffect of time-varying modulation (δ):")
    constant_settling = results[1]['settling_time'] or 200
    for set_id in [2, 3]:
        if results[set_id]['settling_time']:
            increase = ((results[set_id]['settling_time'] - constant_settling) / constant_settling * 100)
            print(f"  Set {set_id}: {increase:.1f}% increase in settling time")
    
    print("\n" + "="*60)
    print("Case Study 2 completed successfully!")
    print("="*60)

if __name__ == "__main__":
    main()
