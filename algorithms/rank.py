from __future__ import annotations

from typing import Sequence

from algorithms.matrix_operations import validate_matrix, validate_tolerance


def matrix_rank(A: Sequence[Sequence[float]], tol: float = 1e-10) -> int:
    """Compute the rank of an ``m x n`` matrix via row-echelon elimination"""
    tol_val = validate_tolerance(tol)
    mat = validate_matrix(A, name="A")
    rows = len(mat)
    cols = len(mat[0])

    pivot_row = 0
    for col in range(cols):
        if pivot_row >= rows:
            break

        best_row = pivot_row
        max_abs = abs(mat[pivot_row][col])
        for row in range(pivot_row + 1, rows):
            candidate = abs(mat[row][col])
            if candidate > max_abs:
                max_abs = candidate
                best_row = row

        if max_abs <= tol_val:
            continue

        if best_row != pivot_row:
            mat[pivot_row], mat[best_row] = mat[best_row], mat[pivot_row]

        pivot = mat[pivot_row][col]
        for row in range(pivot_row + 1, rows):
            factor = mat[row][col] / pivot
            if factor == 0.0:
                continue
            mat[row][col] = 0.0
            for j in range(col + 1, cols):
                mat[row][j] -= factor * mat[pivot_row][j]

        pivot_row += 1

    return pivot_row
