"""simplex.py
Implementação simples do método simplex (padrão: max c^T x, Ax <= b, x >= 0)
"""
import numpy as np
from typing import Tuple

def _to_numpy(*arrays):
    return [np.array(a, dtype=float) for a in arrays]

def solve_simplex(A, b, c) -> Tuple[str, np.ndarray, float]:
    """Resolve o problema de maximização:
        max c^T x
        s.a. A x <= b, x >= 0
    Retorna (status, x, value).
    status: 'optimal', 'unbounded', 'error'
    """
    A, b, c = _to_numpy(A, b, c)
    m, n = A.shape

    for i in range(m):
        if b[i] < 0:
            A[i, :] *= -1
            b[i] *= -1

    I = np.eye(m)
    A_slack = np.hstack((A, I))
    c_slack = np.hstack((c, np.zeros(m)))

    tableau = np.zeros((m + 1, n + m + 1))
    tableau[:m, :n + m] = A_slack
    tableau[:m, -1] = b
    tableau[-1, :n + m] = -c_slack
    tableau[-1, -1] = 0.0

    basis = list(range(n, n + m))

    def pivot_col(tableau):
        cost_row = tableau[-1, :-1]
        col = np.where(cost_row < -1e-9)[0]
        return int(col[0]) if col.size > 0 else None

    def pivot_row(tableau, col):
        col_vals = tableau[:-1, col]
        rhs = tableau[:-1, -1]
        with np.errstate(divide='ignore', invalid='ignore'):
            ratios = np.where(col_vals > 1e-12, rhs / col_vals, np.inf)
        if np.all(np.isinf(ratios)):
            return None
        return int(np.argmin(ratios))

    while True:
        col = pivot_col(tableau)
        if col is None:
            break
        row = pivot_row(tableau, col)
        if row is None:
            return 'unbounded', None, float('inf')
        pivot_val = tableau[row, col]
        tableau[row, :] /= pivot_val
        for r in range(tableau.shape[0]):
            if r != row:
                tableau[r, :] -= tableau[r, col] * tableau[row, :]
        basis[row] = col

    n_total = n + m
    x = np.zeros(n_total)
    for i, bi in enumerate(basis):
        if bi < n_total:
            x[bi] = tableau[i, -1]

    value = tableau[-1, -1]
    return 'optimal', x[:n], value

if __name__ == '__main__':
    A = [[1, 0], [0, 2], [3, 2]]
    b = [4, 12, 18]
    c = [3, 5]
    status, x, val = solve_simplex(A, b, c)
    print('status:', status)
    print('x:', x)
    print('valor ótimo:', val)
