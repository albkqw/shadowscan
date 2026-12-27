from __future__ import annotations

from typing import Sequence

from algorithms.matrix_operations import validate_matrix, validate_tolerance


def determinant(A: Sequence[Sequence[float]], tol: float = 1e-10) -> float:
    """the determinant of a square matrix A"""
    tol_val = validate_tolerance(tol)
    upper = validate_matrix(A, name="A", require_square=True)
    n = len(upper)
    swap_count = 0

    for col in range(n):
        pivot_row = col
        max_abs = abs(upper[col][col])
        for row in range(col + 1, n):
            candidate = abs(upper[row][col])
            if candidate > max_abs:
                max_abs = candidate
                pivot_row = row

        if max_abs <= tol_val:
            return 0.0

        if pivot_row != col:
            upper[col], upper[pivot_row] = upper[pivot_row], upper[col]
            swap_count += 1

        pivot = upper[col][col]
        for row in range(col + 1, n):
            factor = upper[row][col] / pivot
            if factor == 0.0:
                continue
            upper[row][col] = 0.0
            for j in range(col + 1, n):
                upper[row][j] -= factor * upper[col][j]

    det = -1.0 if (swap_count % 2 == 1) else 1.0
    for i in range(n):
        det *= upper[i][i]

    return 0.0 if det == 0.0 else det
