"""
Basic tests for the variable-coefficient recurrence solvers.
"""

import sys
import os
import numpy as np

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from first_order import solve_first_order, solve_first_order_efficient
from second_order import solve_second_order, solve_second_order_iterative
from utils import verify_solution_first_order, verify_solution_second_order

def test_first_order_constant():
    """Test first-order solver with constant coefficients."""
    print("Test 1: First-order with constant coefficients")
    
    a = [0.5] * 10
    b = [1.0] * 10
    x0 = 2.0
    n = 5
    
    # Solve
    x_basic = solve_first_order(a, b, x0, n)
    x_efficient = solve_first_order_efficient(a, b, x0, n)
    
    # Verify
    verify_basic = verify_solution_first_order(a, b, x0, n, x_basic)
    verify_efficient = verify_solution_first_order(a, b, x0, n, x_efficient)
    
    print(f"  Basic method:     {x_basic:.6f}, Verification: {'PASS' if verify_basic else 'FAIL'}")
    print(f"  Efficient method: {x_efficient:.6f}, Verification: {'PASS' if verify_efficient else 'FAIL'}")
    print(f"  Difference:       {abs(x_basic - x_efficient):.2e}")
    
    assert verify_basic and verify_efficient
    assert abs(x_basic - x_efficient) < 1e-10
    print("  ✓ Test passed\n")

def test_first_order_variable():
    """Test first-order solver with variable coefficients."""
    print("Test 2: First-order with variable coefficients")
    
    a = [0.9 - 0.01*k for k in range(10)]
    b = [0.1 + 0.02*k for k in range(10)]
    x0 = 1.0
    n = 7
    
    # Solve
    x_basic = solve_first_order(a, b, x0, n)
    x_efficient = solve_first_order_efficient(a, b, x0, n)
    
    # Verify
    verify_basic = verify_solution_first_order(a, b, x0, n, x_basic)
    verify_efficient = verify_solution_first_order(a, b, x0, n, x_efficient)
    
    print(f"  Basic method:     {x_basic:.6f}, Verification: {'PASS' if verify_basic else 'FAIL'}")
    print(f"  Efficient method: {x_efficient:.6f}, Verification: {'PASS' if verify_efficient else 'FAIL'}")
    print(f"  Difference:       {abs(x_basic - x_efficient):.2e}")
    
    assert verify_basic and verify_efficient
    assert abs(x_basic - x_efficient) < 1e-10
    print("  ✓ Test passed\n")

def test_second_order_constant():
    """Test second-order solver with constant coefficients."""
    print("Test 3: Second-order with constant coefficients")
    
    # This should be collapsible
    p = [1.0] * 10
    q = [0.25] * 10  # qbar = 0.25
    c0, c1 = 1.0, 1.0
    n = 8
    
    # Solve
    f_main = solve_second_order(p, q, c0, c1, n, detect=True)
    f_iter = solve_second_order_iterative(p, q, c0, c1, n)
    
    # Verify
    verify_main = verify_solution_second_order(p, q, c0, c1, n, f_main)
    verify_iter = verify_solution_second_order(p, q, c0, c1, n, f_iter)
    
    print(f"  Main solver:      {f_main:.6f}, Verification: {'PASS' if verify_main else 'FAIL'}")
    print(f"  Iterative:        {f_iter:.6f}, Verification: {'PASS' if verify_iter else 'FAIL'}")
    print(f"  Difference:       {abs(f_main - f_iter):.2e}")
    
    assert verify_main and verify_iter
    assert abs(f_main - f_iter) < 1e-10
    print("  ✓ Test passed\n")

def test_second_order_collapsible():
    """Test second-order solver with collapsible coefficients."""
    print("Test 4: Second-order with collapsible coefficients")
    
    # p(n) = n+1, q(n) = λ*n(n+1) => qbar = λ
    lam = 0.3
    p = [k+1 for k in range(10)]
    q = [lam * k * (k+1) for k in range(10)]
    c0, c1 = 1.0, 0.5
    n = 6
    
    # Solve
    f_main = solve_second_order(p, q, c0, c1, n, detect=True)
    f_iter = solve_second_order_iterative(p, q, c0, c1, n)
    
    # Verify
    verify_main = verify_solution_second_order(p, q, c0, c1, n, f_main)
    verify_iter = verify_solution_second_order(p, q, c0, c1, n, f_iter)
    
    print(f"  Main solver:      {f_main:.6f}, Verification: {'PASS' if verify_main else 'FAIL'}")
    print(f"  Iterative:        {f_iter:.6f}, Verification: {'PASS' if verify_iter else 'FAIL'}")
    print(f"  Difference:       {abs(f_main - f_iter):.2e}")
    
    assert verify_main and verify_iter
    assert abs(f_main - f_iter) < 1e-10
    print("  ✓ Test passed\n")

def test_fibonacci_sequence():
    """Test that we recover the Fibonacci sequence with p=q=1."""
    print("Test 5: Recovering Fibonacci sequence")
    
    # Fibonacci: f_{n+2} = f_{n+1} + f_n
    p = [1.0] * 15
    q = [1.0] * 15
    c0, c1 = 0.0, 1.0  # Standard Fibonacci: F0=0, F1=1
    
    # Compute first 10 Fibonacci numbers
    fib_expected = [0, 1, 1, 2, 3, 5, 8, 13, 21, 34]
    
    print("  Computing Fibonacci numbers F0 to F9:")
    all_pass = True
    for n in range(10):
        f_computed = solve_second_order_iterative(p, q, c0, c1, n)
        f_expected = fib_expected[n]
        error = abs(f_computed - f_expected)
        
        status = "✓" if error < 1e-10 else "✗"
        print(f"    F{n} = {f_computed:.0f} (expected {f_expected}), error = {error:.2e} {status}")
        
        if error >= 1e-10:
            all_pass = False
    
    assert all_pass
    print("  ✓ All Fibonacci numbers computed correctly\n")

def run_all_tests():
    """Run all tests."""
    print("="*60)
    print("RUNNING BASIC TESTS FOR VARIABLE-COEFFICIENT SOLVERS")
    print("="*60)
    
    tests = [
        test_first_order_constant,
        test_first_order_variable,
        test_second_order_constant,
        test_second_order_collapsible,
        test_fibonacci_sequence,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            failed += 1
            print(f"  ✗ Test failed: {e}")
        except Exception as e:
            failed += 1
            print(f"  ✗ Test error: {e}")
    
    print("="*60)
    print("TEST SUMMARY:")
    print(f"  Passed: {passed}")
    print(f"  Failed: {failed}")
    print(f"  Total:  {passed + failed}")
    print("="*60)
    
    if failed == 0:
        print("✓ All tests passed successfully!")
    else:
        print(f"✗ {failed} test(s) failed.")
    
    return failed == 0

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
