from __future__ import annotations

import math
from typing import Sequence


def validate_number(value: object, name: str = "value") -> float:
    """Validate that a single value is a finite real number (excluding bool)"""
    # bool is a subclass of int in Python, so True would silently become 1.0
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        numeric = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite (no NaN or Infinity)")
    return 0.0 if numeric == 0.0 else numeric


def check_result(value: float) -> float:
    """Return a computed value, or raise ValueError if it overflowed to inf/nan"""
    if not math.isfinite(value):
        raise ValueError("Result is too large to compute (floating-point overflow)")
    return value


def validate_tolerance(tol: object) -> float:
    """Validate a numerical tolerance threshold"""
    numeric = validate_number(tol, name="tol")
    if numeric < 0.0:
        raise ValueError("Tolerance 'tol' must be non-negative")
    return numeric


def validate_matrix(
    matrix: object,
    name: str = "matrix",
    require_square: bool = False,
) -> list[list[float]]:
    """Validate a nonempty rectangular matrix and return a deep float copy"""
    if not isinstance(matrix, (list, tuple)) or len(matrix) == 0:
        raise ValueError(f"{name} must be a nonempty 2D list of numbers")

    copied: list[list[float]] = []
    expected_cols: int | None = None

    for row_idx, row in enumerate(matrix):
        if not isinstance(row, (list, tuple)) or len(row) == 0:
            raise ValueError(f"{name} row {row_idx} must be a nonempty list of numbers")
        if expected_cols is None:
            expected_cols = len(row)
        elif len(row) != expected_cols:
            raise ValueError(
                f"{name} must be rectangular: row 0 has {expected_cols} columns, "
                f"but row {row_idx} has {len(row)}"
            )
        copied_row = [
            validate_number(entry, name=f"{name}[{row_idx}][{col_idx}]")
            for col_idx, entry in enumerate(row)
        ]
        copied.append(copied_row)

    if require_square and len(copied) != expected_cols:
        raise ValueError(
            f"{name} must be a square matrix, got {len(copied)}x{expected_cols}."
        )
    return copied


def validate_vector(
    vector: object,
    name: str = "vector",
    expected_length: int | None = None,
) -> list[float]:
    """Validate a nonempty numeric 1D vector and return a fresh float copy"""
    if not isinstance(vector, (list, tuple)) or len(vector) == 0:
        raise ValueError(f"{name} must be a nonempty list of numbers")

    copied = [
        validate_number(entry, name=f"{name}[{idx}]")
        for idx, entry in enumerate(vector)
    ]

    if expected_length is not None and len(copied) != expected_length:
        raise ValueError(
            f"{name} length mismatch: expected {expected_length}, got {len(copied)}"
        )
    return copied


def identity_matrix(size: int) -> list[list[float]]:
    """Create an ``size x size`` identity matrix"""
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ValueError("Identity matrix size must be a positive integer")
    return [
        [1.0 if row == col else 0.0 for col in range(size)]
        for row in range(size)
    ]


def augment_matrix(
    A: Sequence[Sequence[float]],
    b: Sequence[float],
) -> list[list[float]]:
    """Return a newly allocated augmented matrix ``[A | b]`` """
    mat = validate_matrix(A, name="A")
    vec = validate_vector(b, name="b", expected_length=len(mat))
    return [row + [rhs] for row, rhs in zip(mat, vec)]


def matrix_multiply(
    A: Sequence[Sequence[float]],
    B: Sequence[Sequence[float]],
) -> list[list[float]]:
    """Multiply matrices ``A`` (m x n) and ``B`` (n x k); the result is m x k.

    Each entry is row i of A times column j of B:
    C[i][j] = A[i][0]*B[0][j] + A[i][1]*B[1][j] + ... + A[i][n-1]*B[n-1][j]
    """
    mat_a = validate_matrix(A, name="A")
    mat_b = validate_matrix(B, name="B")

    rows_a = len(mat_a)
    cols_a = len(mat_a[0])
    rows_b = len(mat_b)
    cols_b = len(mat_b[0])

    if cols_a != rows_b:
        raise ValueError(
            f"incompatible matrix dimensions for multiplication: "
            f"A is {rows_a}x{cols_a} and B is {rows_b}x{cols_b}"
        )

    result: list[list[float]] = []
    for i in range(rows_a):
        row_c: list[float] = []
        for j in range(cols_b):
            total = 0.0
            for t in range(cols_a):
                total += mat_a[i][t] * mat_b[t][j]
            row_c.append(check_result(total))
        result.append(row_c)
    return result


def matrix_vector_multiply(
    A: Sequence[Sequence[float]],
    x: Sequence[float],
) -> list[float]:
    """Compute the matrix-vector product ``A * x`` via ``matrix_multiply`` """
    mat_a = validate_matrix(A, name="A")
    vec_x = validate_vector(x, name="x", expected_length=len(mat_a[0]))
    col_x = [[val] for val in vec_x]
    product = matrix_multiply(mat_a, col_x)
    return [row[0] for row in product]
