"""Core linear algebra algorithms implemented from scratch for ShadowScan."""

from algorithms.determinant import determinant
from algorithms.gaussian import gaussian_solve
from algorithms.inverse import matrix_inverse
from algorithms.matrix_operations import (
    augment_matrix,
    identity_matrix,
    matrix_multiply,
    matrix_vector_multiply,
    validate_matrix,
    validate_number,
    validate_tolerance,
    validate_vector,
)
from algorithms.rank import matrix_rank

__all__ = [
    "matrix_multiply",
    "matrix_vector_multiply",
    "gaussian_solve",
    "determinant",
    "matrix_inverse",
    "matrix_rank",
    "identity_matrix",
    "augment_matrix",
    "validate_number",
    "validate_tolerance",
    "validate_matrix",
    "validate_vector",
]
