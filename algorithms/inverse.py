from __future__ import annotations

from typing import Sequence

from algorithms.matrix_operations import (
    check_result,
    identity_matrix,
    validate_matrix,
    validate_tolerance,
)


def matrix_inverse(
    A: Sequence[Sequence[float]],
    tol: float = 1e-10,
) -> list[list[float]]:
    """Compute the inverse ``A^-1`` of a square matrix using Gauss-Jordan elimination.

    Row operations that turn A into I also turn I into A^-1, so we apply them
    to both at once: [A | I] -> [I | A^-1].
    Raises ValueError if A is singular (the inverse does not exist).
    """
    tol_val = validate_tolerance(tol)
    mat_a = validate_matrix(A, name="A", require_square=True)
    n = len(mat_a)
    ident = identity_matrix(n)

    # Construct [A | I]
    aug = [mat_a[i] + ident[i] for i in range(n)]

    for col in range(n):
        # Partial pivoting: take the largest |value| in this column as the pivot.
        # It avoids division by zero and keeps rounding errors small.
        pivot_row = col
        max_abs = abs(aug[col][col])
        for row in range(col + 1, n):
            candidate = abs(aug[row][col])
            if candidate > max_abs:
                max_abs = candidate
                pivot_row = row

        if max_abs <= tol_val:
            raise ValueError(
                f"Matrix is singular or numerically singular at column {col} "
                f"(max pivot {max_abs:.3e} <= tol {tol_val:.1e}); inverse does not exist."
            )

        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        # Scale pivot row so pivot becomes 1
        pivot = aug[col][col]
        aug[col][col] = 1.0
        for j in range(col + 1, 2 * n):
            aug[col][j] /= pivot

        # Eliminate all other rows in this column (above and below)
        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            if factor == 0.0:
                continue
            aug[row][col] = 0.0
            for j in range(col + 1, 2 * n):
                aug[row][j] -= factor * aug[col][j]

    # The right half of the augmented matrix is now A^-1
    inverse: list[list[float]] = []
    for row in range(n):
        inv_row = [0.0 if val == 0.0 else check_result(val) for val in aug[row][n:]]
        inverse.append(inv_row)
    return inverse
