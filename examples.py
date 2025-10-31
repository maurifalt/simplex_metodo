from simplex import solve_simplex

A = [[1, 0], [0, 2], [3, 2]]
b = [4, 12, 18]
c = [3, 5]

status, x, val = solve_simplex(A, b, c)
print(f'Status: {status}')
print(f'Solução x = {x}')
print(f'Valor ótimo = {val}')