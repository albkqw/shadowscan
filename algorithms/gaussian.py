"""Gaussian elimination with partial pivoting and back substitution."""

from __future__ import annotations

from typing import Sequence

from algorithms.matrix_operations import (
    augment_matrix,
    validate_matrix,
    validate_tolerance,
    validate_vector,
)


def gaussian_solve(
    A: Sequence[Sequence[float]],
    b: Sequence[float],
    tol: float = 1e-10,
) -> list[float]:
    """Solve a square linear system ``A * x = b`` via Gaussian elimination.

    Uses partial pivoting during forward elimination to improve numerical
    stability and handle zero pivots, followed by back substitution. Does not
    mutate ``A`` or ``b``.

    Args:
        A: Nonsingular square ``n x n`` coefficient matrix.
        b: Right-hand side vector of length ``n``.
        tol: Threshold below which a pivot magnitude is treated as zero.

    Returns:
        Unique solution vector ``x`` of length ``n`` as ``list[float]``.

    Raises:
        ValueError: If ``A`` is not square, ``b`` has incompatible length,
            entries are invalid, or ``A`` is singular/nearly singular.
    """
    tol_val = validate_tolerance(tol)
    mat_a = validate_matrix(A, name="A", require_square=True)
    n = len(mat_a)
    vec_b = validate_vector(b, name="b", expected_length=n)

    aug = augment_matrix(mat_a, vec_b)

    # forward elimination with partial pivoting
    for col in range(n):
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
                f"(max pivot {max_abs:.3e} <= tol {tol_val:.1e}); "
                "cannot compute a unique solution."
            )

        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        pivot = aug[col][col]
        for row in range(col + 1, n):
            factor = aug[row][col] / pivot
            if factor == 0.0:   
                continue
            aug[row][col] = 0.0
            for j in range(col + 1, n + 1):
                aug[row][j] -= factor * aug[col][j]

    # back substitution
    solution = [0.0] * n
    for i in range(n - 1, -1, -1):
        rhs = aug[i][n]
        for j in range(i + 1, n):
            rhs -= aug[i][j] * solution[j]
        val = rhs / aug[i][i]
        solution[i] = 0.0 if val == 0.0 else val

    return solution
