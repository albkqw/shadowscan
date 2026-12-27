from __future__ import annotations

import copy
import math
import unittest

from algorithms import (
    determinant,
    gaussian_solve,
    identity_matrix,
    matrix_inverse,
    matrix_multiply,
    matrix_rank,
)


class TestLinearAlgebraAlgorithms(unittest.TestCase):
    """Tests cover all 5 algorithms"""

    def assertMatrixAlmostEqual(
        self,
        actual: list[list[float]],
        expected: list[list[float]],
        places: int = 8,
    ) -> None:
        self.assertEqual(len(actual), len(expected))
        for row_a, row_e in zip(actual, expected):
            self.assertEqual(len(row_a), len(row_e))
            for val_a, val_e in zip(row_a, row_e):
                self.assertAlmostEqual(val_a, val_e, places=places)

    def assertVectorAlmostEqual(
        self,
        actual: list[float],
        expected: list[float],
        places: int = 8,
    ) -> None:
        self.assertEqual(len(actual), len(expected))
        for val_a, val_e in zip(actual, expected):
            self.assertAlmostEqual(val_a, val_e, places=places)

    def test_T01_matrix_multiply_2x2(self) -> None:
        """T01: [[1,2],[3,4]] * [[5,6],[7,8]] == [[19,22],[43,50]]"""
        A = [[1, 2], [3, 4]]
        B = [[5, 6], [7, 8]]
        a_orig = copy.deepcopy(A)
        b_orig = copy.deepcopy(B)

        result = matrix_multiply(A, B)

        self.assertMatrixAlmostEqual(result, [[19.0, 22.0], [43.0, 50.0]])
        # Verify immutability
        self.assertEqual(A, a_orig)
        self.assertEqual(B, b_orig)

    def test_matrix_multiply_rectangular(self) -> None:
        """Multiply non-square compatible matrices (2x3) * (3x2) -> (2x2)"""
        A = [[1, 0, 2], [-1, 3, 1]]
        B = [[3, 1], [2, 1], [1, 0]]
        self.assertMatrixAlmostEqual(matrix_multiply(A, B), [[5.0, 1.0], [4.0, 2.0]])

    def test_T02_gaussian_solve_2x2_reference_system(self) -> None:
        """T02: 2x2 image square system (R1, R2, C1, D1), b=[5,4,7,3] -> [3,2,4,0]."""
        S = [
            [1, 1, 0, 0],
            [0, 0, 1, 1],
            [1, 0, 1, 0],
            [1, 0, 0, 1],
        ]
        b = [5, 4, 7, 3]
        s_orig = copy.deepcopy(S)
        b_orig = copy.deepcopy(b)

        x = gaussian_solve(S, b)

        self.assertVectorAlmostEqual(x, [3.0, 2.0, 4.0, 0.0])
        self.assertEqual(S, s_orig)
        self.assertEqual(b, b_orig)

    def test_T03_determinant_nonsingular_and_singular(self) -> None:
        """T03: det(S) == +2 and det([[1,2],[2,4]]) == 0"""
        S = [
            [1, 1, 0, 0],
            [0, 0, 1, 1],
            [1, 0, 1, 0],
            [1, 0, 0, 1],
        ]
        s_orig = copy.deepcopy(S)
        self.assertAlmostEqual(determinant(S), 2.0, places=8)
        self.assertEqual(S, s_orig)

        singular = [[1, 2], [2, 4]]
        self.assertAlmostEqual(determinant(singular), 0.0, places=10)

    def test_T04_matrix_inverse_and_identity_check(self) -> None:
        """T04: inv([[4,7],[2,6]]) == [[0.6,-0.7],[-0.2,0.4]] and A * A^-1 == I"""
        A = [[4, 7], [2, 6]]
        a_orig = copy.deepcopy(A)

        inv_a = matrix_inverse(A)
        self.assertMatrixAlmostEqual(inv_a, [[0.6, -0.7], [-0.2, 0.4]])
        self.assertEqual(A, a_orig)

        product = matrix_multiply(A, inv_a)
        self.assertMatrixAlmostEqual(product, identity_matrix(2))

    def test_T05_rank_and_zero_pivot_swap(self) -> None:
        """T05: Row-column rays rank=3, adding D1 rank=4; solve [[0,1],[1,1]]x=[2,5] -> [3,2]"""
        incomplete = [
            [1, 1, 0, 0],
            [0, 0, 1, 1],
            [1, 0, 1, 0],
            [0, 1, 0, 1],
        ]
        with_d1 = incomplete + [[1, 0, 0, 1]]

        self.assertEqual(matrix_rank(incomplete), 3)
        self.assertEqual(matrix_rank(with_d1), 4)

        # Zero on leading diagonal requires partial pivoting
        A_pivot = [[0, 1], [1, 1]]
        b_pivot = [2, 5]
        x = gaussian_solve(A_pivot, b_pivot)
        self.assertVectorAlmostEqual(x, [3.0, 2.0])

    def test_T10_invalid_inputs_algorithms(self) -> None:
        """T10 (math subset): incompatible multiplication shapes, singular inverse, bad inputs"""
        with self.assertRaises(ValueError):
            matrix_multiply([[1, 2, 3], [4, 5, 6]], [[1, 2], [3, 4]])

        with self.assertRaises(ValueError):
            matrix_inverse([[1, 2], [2, 4]])

        with self.assertRaises(ValueError):
            gaussian_solve([[1, 2], [2, 4]], [3, 6])

        with self.assertRaises(ValueError):
            determinant([[1, 2, 3], [4, 5, 6]])  # non-square

        with self.assertRaises(ValueError):
            matrix_rank([])

        with self.assertRaises(ValueError):
            matrix_rank([[1, 2], [3]])  # ragged

        with self.assertRaises(ValueError):
            matrix_multiply([[1, math.nan]], [[1], [2]])

        with self.assertRaises(ValueError):
            gaussian_solve([[True, 0], [0, 1]], [1, 1])  # booleans rejected

        with self.assertRaises(ValueError):
            matrix_multiply([[1e200]], [[1e200]])  # result overflows to infinity

        with self.assertRaises(ValueError):
            determinant([[10**400]])  # too large for a float

    def test_edge_cases_1x1_and_zero_matrix(self) -> None:
        """Edge cases: 1x1 matrix operations and zero-matrix rank"""
        self.assertAlmostEqual(determinant([[7]]), 7.0)
        self.assertMatrixAlmostEqual(matrix_inverse([[4]]), [[0.25]])
        self.assertVectorAlmostEqual(gaussian_solve([[5]], [15]), [3.0])
        self.assertEqual(matrix_rank([[0, 0, 0], [0, 0, 0]]), 0)


if __name__ == "__main__":
    unittest.main()
