import numpy as np
from simplex import solve_simplex

def test_exemplo_classico():
    A = [[1, 0], [0, 2], [3, 2]]
    b = [4, 12, 18]
    c = [3, 5]
    status, x, val = solve_simplex(A, b, c)
    assert status == 'optimal'
    assert np.allclose(x, [2, 6], atol=1e-6)
    assert abs(val - 36) < 1e-6

def test_unbounded():
    A = [[1, -1]]
    b = [1]
    c = [1, 1]
    status, x, val = solve_simplex(A, b, c)
    assert status == 'unbounded'
