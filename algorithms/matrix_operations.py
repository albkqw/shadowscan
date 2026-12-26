"""Matrix multiplication and shared matrix/vector validation utilities.

All routines operate on standard Python lists/tuples of real finite numbers
and never mutate caller-provided data structures.
"""

from __future__ import annotations

import math
from typing import Sequence


def validate_number(value: object, name: str = "value") -> float:
    """Validate that a single value is a finite real number (excluding bool).

    Args:
        value: Candidate numeric value.
        name: Descriptive name used in error messages.

    Returns:
        The validated value converted to ``float``.

    Raises:
        ValueError: If ``value`` is a boolean, not an int/float, or not finite.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}.")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite (no NaN or Infinity).")
    return 0.0 if numeric == 0.0 else numeric


def validate_tolerance(tol: object) -> float:
    """Validate a numerical tolerance threshold.

    Args:
        tol: Non-negative finite tolerance value.

    Returns:
        Validated tolerance as a ``float``.

    Raises:
        ValueError: If ``tol`` is not a finite number or is negative.
    """
    numeric = validate_number(tol, name="tol")
    if numeric < 0.0:
        raise ValueError("Tolerance 'tol' must be non-negative.")
    return numeric


def validate_matrix(
    matrix: object,
    name: str = "matrix",
    require_square: bool = False,
) -> list[list[float]]:
    """Validate a nonempty rectangular matrix and return a deep float copy.

    Args:
        matrix: Sequence of equal-length numeric sequences.
        name: Descriptive name used in error messages.
        require_square: If True, enforce that row count equals column count.

    Returns:
        A newly allocated ``list[list[float]]`` copy of ``matrix``.

    Raises:
        ValueError: If ``matrix`` is empty, non-rectangular, contains invalid
            or non-finite entries, or fails the square check.
    """
    if not isinstance(matrix, (list, tuple)) or len(matrix) == 0:
        raise ValueError(f"{name} must be a nonempty 2D list of numbers.")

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
    """Validate a nonempty numeric 1D vector and return a fresh float copy.

    Args:
        vector: Sequence of finite real numbers.
        name: Descriptive name used in error messages.
        expected_length: Optional required length.

    Returns:
        A newly allocated ``list[float]`` copy of ``vector``.

    Raises:
        ValueError: If ``vector`` is empty, has wrong length, or contains
            invalid/non-finite entries.
    """
    if not isinstance(vector, (list, tuple)) or len(vector) == 0:
        raise ValueError(f"{name} must be a nonempty list of numbers")

    copied = [
        validate_number(entry, name=f"{name}[{idx}]")
        for idx, entry in enumerate(vector)
    ]

    if expected_length is not None and len(copied) != expected_length:
        raise ValueError(
            f"{name} length mismatch: expected {expected_length}, got {len(copied)}."
        )
    return copied


def identity_matrix(size: int) -> list[list[float]]:
    """Create an ``size x size`` identity matrix.

    Args:
        size: Positive integer dimension.

    Returns:
        ``size x size`` identity matrix as ``list[list[float]]``.

    Raises:
        ValueError: If ``size`` is not a positive integer.
    """
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ValueError("Identity matrix size must be a positive integer.")
    return [
        [1.0 if row == col else 0.0 for col in range(size)]
        for row in range(size)
    ]


def augment_matrix(
    A: Sequence[Sequence[float]],
    b: Sequence[float],
) -> list[list[float]]:
    """Return a newly allocated augmented matrix ``[A | b]``.

    Args:
        A: ``m x n`` coefficient matrix.
        b: Vector of length ``m``.

    Returns:
        ``m x (n + 1)`` augmented matrix.

    Raises:
        ValueError: If ``A`` or ``b`` is invalid or row counts do not match.
    """
    mat = validate_matrix(A, name="A")
    vec = validate_vector(b, name="b", expected_length=len(mat))
    return [row + [rhs] for row, rhs in zip(mat, vec)]


def matrix_multiply(
    A: Sequence[Sequence[float]],
    B: Sequence[Sequence[float]],
) -> list[list[float]]:
    """Multiply two matrices ``A`` (m x n) and ``B`` (n x k) from scratch.

    Computes ``C[i][j] = sum_{t=0}^{n-1} A[i][t] * B[t][j]`` using explicit
    nested loops without mutating the input matrices.

    Args:
        A: Left matrix of shape ``m x n``.
        B: Right matrix of shape ``n x k``.

    Returns:
        Product matrix ``C`` of shape ``m x k`` as ``list[list[float]]``.

    Raises:
        ValueError: If ``A`` or ``B`` is invalid or if inner dimensions
            do not match (``cols(A) != rows(B)``).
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
            row_c.append(total)
        result.append(row_c)
    return result


def matrix_vector_multiply(
    A: Sequence[Sequence[float]],
    x: Sequence[float],
) -> list[float]:
    """Compute the matrix-vector product ``A * x`` via ``matrix_multiply``.

    Args:
        A: Matrix of shape ``m x n``.
        x: Vector of length ``n``.

    Returns:
        Result vector of length ``m``.

    Raises:
        ValueError: If ``A`` or ``x`` is invalid or dimensions are incompatible.
    """
    mat_a = validate_matrix(A, name="A")
    vec_x = validate_vector(x, name="x", expected_length=len(mat_a[0]))
    col_x = [[val] for val in vec_x]
    product = matrix_multiply(mat_a, col_x)
    return [row[0] for row in product]
