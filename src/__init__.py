"""
Fibonacci Variable Coefficients Package

A combinatorial framework for variable-coefficient linear recurrences
with Fibonacci structure and closed-form solutions.

This package implements Algorithms A, B, and C from the paper:
"A Combinatorial Framework for Variable-Coefficient Linear Recurrences:
Fibonacci Structure and Closed-Form Solutions"
"""

# First-order solvers
from .first_order import (
    solve_first_order,
    solve_first_order_efficient,
    solve_first_order_log
)

# Second-order solvers
from .second_order import (
    solve_second_order,
    solve_second_order_path_expansion,
    solve_second_order_collapsed,
    solve_second_order_iterative,
    detect_regime
)

# Utility functions
from .utils import (
    generate_time_varying_coefficients,
    verify_solution_first_order,
    verify_solution_second_order,
    compute_fibonacci_count,
    analyze_complexity,
    print_complexity_table
)

# Package metadata
__version__ = "1.0.0"
__author__ = "Luis A. Fiestas-Llenque, Robert Ipanaqué-Chero"
__email__ = "ripanaquec@unp.edu.pe"
__description__ = "Variable-coefficient linear recurrence solvers with Fibonacci structure"

__all__ = [
    # First-order
    'solve_first_order',
    'solve_first_order_efficient',
    'solve_first_order_log',
    
    # Second-order
    'solve_second_order',
    'solve_second_order_path_expansion',
    'solve_second_order_collapsed',
    'solve_second_order_iterative',
    'detect_regime',
    
    # Utilities
    'generate_time_varying_coefficients',
    'verify_solution_first_order',
    'verify_solution_second_order',
    'compute_fibonacci_count',
    'analyze_complexity',
    'print_complexity_table'
]
