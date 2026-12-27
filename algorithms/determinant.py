from __future__ import annotations

from typing import Sequence

from algorithms.matrix_operations import (
    check_result,
    validate_matrix,
    validate_tolerance,
)


def determinant(A: Sequence[Sequence[float]], tol: float = 1e-10) -> float:
    """Compute the determinant of a square matrix.

    The matrix is reduced to upper-triangular form U. Subtracting a multiple of
    one row from another keeps the determinant; swapping two rows flips its sign:
    det(A) = (-1)^swaps * U[0][0] * U[1][1] * ... * U[n-1][n-1]
    """
    tol_val = validate_tolerance(tol)
    upper = validate_matrix(A, name="A", require_square=True)
    n = len(upper)
    swap_count = 0

    for col in range(n):
        # Partial pivoting: take the largest |value| in this column as the pivot.
        # It avoids division by zero and keeps rounding errors small.
        pivot_row = col
        max_abs = abs(upper[col][col])
        for row in range(col + 1, n):
            candidate = abs(upper[row][col])
            if candidate > max_abs:
                max_abs = candidate
                pivot_row = row

        # No usable pivot: the columns are dependent, so the matrix is singular
        if max_abs <= tol_val:
            return 0.0

        if pivot_row != col:
            upper[col], upper[pivot_row] = upper[pivot_row], upper[col]
            swap_count += 1

        # Make every entry below the pivot zero
        pivot = upper[col][col]
        for row in range(col + 1, n):
            factor = upper[row][col] / pivot
            if factor == 0.0:
                continue
            upper[row][col] = 0.0
            for j in range(col + 1, n):
                upper[row][j] -= factor * upper[col][j]

    # Sign from the row swaps, then the product of the diagonal
    det = -1.0 if (swap_count % 2 == 1) else 1.0
    for i in range(n):
        det *= upper[i][i]

    check_result(det)
    return 0.0 if det == 0.0 else det  # turns -0.0 into 0.0
