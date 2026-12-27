from __future__ import annotations

from typing import Sequence

from algorithms.matrix_operations import (
    augment_matrix,
    check_result,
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

    1. Join A and b into one augmented matrix [A | b].
    2. Forward elimination: make all entries below the diagonal zero.
    3. Back substitution: find x from the last unknown up to the first.
    Raises ValueError if A is singular (there is no unique solution).
    """
    tol_val = validate_tolerance(tol)
    mat_a = validate_matrix(A, name="A", require_square=True)
    n = len(mat_a)
    vec_b = validate_vector(b, name="b", expected_length=n)

    aug = augment_matrix(mat_a, vec_b)

    # Step 2: forward elimination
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
                f"(max pivot {max_abs:.3e} <= tol {tol_val:.1e}); "
                "cannot compute a unique solution."
            )

        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        # Subtract a multiple of the pivot row from every row below it
        pivot = aug[col][col]
        for row in range(col + 1, n):
            factor = aug[row][col] / pivot
            if factor == 0.0:
                continue
            aug[row][col] = 0.0
            for j in range(col + 1, n + 1):
                aug[row][j] -= factor * aug[col][j]

    # Step 3: back substitution (x[i+1..n-1] are already known here)
    solution = [0.0] * n
    for i in range(n - 1, -1, -1):
        rhs = aug[i][n]
        for j in range(i + 1, n):
            rhs -= aug[i][j] * solution[j]
        val = check_result(rhs / aug[i][i])
        solution[i] = 0.0 if val == 0.0 else val

    return solution
