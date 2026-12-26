"""System diagnostics, independent-row selection, and algebraic image reconstruction."""

from __future__ import annotations

import time
from typing import Sequence

from algorithms.determinant import determinant
from algorithms.gaussian import gaussian_solve
from algorithms.inverse import matrix_inverse
from algorithms.matrix_operations import (
    augment_matrix,
    matrix_multiply,
    matrix_vector_multiply,
    validate_matrix,
    validate_tolerance,
    validate_vector,
)
from algorithms.rank import matrix_rank
from imaging.scanner import PIXEL_MAX, PIXEL_MIN, unflatten_image

RESIDUAL_REL_TOL: float = 1e-8


def analyze_system(
    A: Sequence[Sequence[float]],
    b: Sequence[float],
    tol: float = 1e-10,
) -> dict[str, object]:
    """Classify the linear system ``A * x = b`` using rank analysis.

    Compares ``r = rank(A)`` and ``ra = rank([A | b])`` against the number of
    unknowns ``n``:
      * ``ra > r``  -> ``"inconsistent"``
      * ``ra == r < n`` -> ``"underdetermined"``
      * ``ra == r == n`` -> ``"unique"``

    Args:
        A: ``m x n`` scan/coefficient matrix.
        b: Measurement vector of length ``m``.
        tol: Numerical pivot tolerance.

    Returns:
        Dictionary with keys ``status``, ``rank_A``, ``rank_augmented``,
        ``equations``, and ``unknowns``.
    """
    tol_val = validate_tolerance(tol)
    mat_a = validate_matrix(A, name="A")
    vec_b = validate_vector(b, name="b", expected_length=len(mat_a))
    aug = augment_matrix(mat_a, vec_b)

    rank_a = matrix_rank(mat_a, tol=tol_val)
    rank_aug = matrix_rank(aug, tol=tol_val)
    equations = len(mat_a)
    unknowns = len(mat_a[0])

    if rank_aug > rank_a:
        status = "inconsistent"
    elif rank_a < unknowns:
        status = "underdetermined"
    else:
        status = "unique"

    return {
        "status": status,
        "rank_A": rank_a,
        "rank_augmented": rank_aug,
        "equations": equations,
        "unknowns": unknowns,
    }


def select_independent_rows(
    A: Sequence[Sequence[float]],
    b: Sequence[float],
    tol: float = 1e-10,
) -> tuple[list[int], list[list[float]], list[float]]:
    """Select linearly independent rows from ``A`` in order using rank increments.

    Iterates through rows of ``A`` and keeps a row only when appending it
    strictly increases the rank of the selected subset.

    Args:
        A: ``m x n`` matrix.
        b: Vector of length ``m``.
        tol: Numerical pivot tolerance.

    Returns:
        Tuple ``(selected_indices, S, c)`` where ``S`` consists of the chosen
        rows of ``A`` and ``c`` contains the corresponding entries of ``b``.
    """
    tol_val = validate_tolerance(tol)
    mat_a = validate_matrix(A, name="A")
    vec_b = validate_vector(b, name="b", expected_length=len(mat_a))
    unknowns = len(mat_a[0])

    selected_indices: list[int] = []
    selected_rows: list[list[float]] = []
    selected_b: list[float] = []

    for idx, (row, rhs) in enumerate(zip(mat_a, vec_b)):
        candidate = selected_rows + [row]
        if matrix_rank(candidate, tol=tol_val) > len(selected_rows):
            selected_indices.append(idx)
            selected_rows.append(list(row))
            selected_b.append(rhs)
            if len(selected_rows) == unknowns:
                break

    return selected_indices, selected_rows, selected_b


def compute_residual(
    A: Sequence[Sequence[float]],
    x: Sequence[float],
    b: Sequence[float],
) -> tuple[list[float], float]:
    """Compute the residual vector ``r = A * x - b`` and ``max(|r_i|)``."""
    mat_a = validate_matrix(A, name="A")
    vec_x = validate_vector(x, name="x", expected_length=len(mat_a[0]))
    vec_b = validate_vector(b, name="b", expected_length=len(mat_a))

    predicted = matrix_vector_multiply(mat_a, vec_x)
    residual = [pred - obs for pred, obs in zip(predicted, vec_b)]
    residual_max = max(abs(val) for val in residual)
    return residual, residual_max


def is_residual_acceptable(
    residual_max: float,
    b: Sequence[float],
    rel_tol: float = RESIDUAL_REL_TOL,
) -> bool:
    """Check whether ``residual_max <= rel_tol * max(1, max(|b_i|))``."""
    vec_b = validate_vector(b, name="b")
    scale = max(1.0, max(abs(val) for val in vec_b))
    return residual_max <= rel_tol * scale


def compute_mae(
    reconstructed: Sequence[object],
    reference: Sequence[object],
) -> float:
    """Compute mean absolute pixel error ``sum(|x_hat_j - x_j|) / n``.

    Accepts either two equal-length 1D vectors or two equal-shape 2D images.
    """
    if (
        isinstance(reconstructed, (list, tuple))
        and len(reconstructed) > 0
        and isinstance(reconstructed[0], (list, tuple))
    ):
        rec_mat = validate_matrix(reconstructed, name="reconstructed")
        ref_mat = validate_matrix(reference, name="reference")
        if len(rec_mat) != len(ref_mat) or len(rec_mat[0]) != len(ref_mat[0]):
            raise ValueError("Reconstructed and reference images must have the same shape.")
        rec_vec = [v for row in rec_mat for v in row]
        ref_vec = [v for row in ref_mat for v in row]
    else:
        rec_vec = validate_vector(reconstructed, name="reconstructed")
        ref_vec = validate_vector(reference, name="reference", expected_length=len(rec_vec))

    total_abs_error = sum(abs(a - b) for a, b in zip(rec_vec, ref_vec))
    return total_abs_error / len(rec_vec)


def reconstruct(
    A: Sequence[Sequence[float]],
    b: Sequence[float],
    size: int,
    method: str = "gauss",
    tol: float = 1e-10,
    pixel_min: float = PIXEL_MIN,
    pixel_max: float = PIXEL_MAX,
    ray_ids: Sequence[str] | None = None,
) -> dict[str, object]:
    """Reconstruct a ``size x size`` image solely from ``A`` and ``b``.

    Performs rank diagnostics, selects ``n = size^2`` independent equations when
    a unique solution exists, solves ``S * x = c`` via either Gaussian
    elimination (``method='gauss'``) or inverse multiplication
    (``method='inverse'``), validates residuals against all rows of ``A``, and
    checks pixel intensity bounds without clipping or hiding errors.

    Args:
        A: ``m x (size^2)`` scan matrix.
        b: Measurement vector of length ``m``.
        size: Grid dimension ``N`` (so ``N^2`` unknowns).
        method: ``"gauss"`` or ``"inverse"``.
        tol: Numerical pivot tolerance.
        pixel_min: Minimum valid pixel intensity (default 0.0).
        pixel_max: Maximum valid pixel intensity (default 9.0).
        ray_ids: Optional list of ray labels matching the rows of ``A``.

    Returns:
        Diagnostic result dictionary with keys:
        ``status``, ``method``, ``rank_A``, ``rank_augmented``, ``unknowns``,
        ``selected_ray_indices``, ``selected_ray_ids``, ``determinant``,
        ``solution``, ``image``, ``residual_vector``, ``residual_max``,
        ``residual_ok``, and ``elapsed_ms``.

    Raises:
        ValueError: If inputs have invalid shapes/types or ``method`` is unknown.
    """
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ValueError("size must be a positive integer.")
    if method not in ("gauss", "inverse"):
        raise ValueError(f"Unsupported solver method '{method}'. Use 'gauss' or 'inverse'.")

    tol_val = validate_tolerance(tol)
    mat_a = validate_matrix(A, name="A")
    vec_b = validate_vector(b, name="b", expected_length=len(mat_a))
    unknowns = len(mat_a[0])

    if unknowns != size * size:
        raise ValueError(
            f"Scan matrix has {unknowns} columns, expected {size * size} for a {size}x{size} image."
        )
    if ray_ids is not None and len(ray_ids) != len(mat_a):
        raise ValueError(
            f"ray_ids length ({len(ray_ids)}) must match row count of A ({len(mat_a)})."
        )

    analysis = analyze_system(mat_a, vec_b, tol=tol_val)
    rank_a = analysis["rank_A"]
    rank_aug = analysis["rank_augmented"]
    sys_status = analysis["status"]

    if sys_status != "unique":
        return {
            "status": sys_status,
            "method": method,
            "rank_A": rank_a,
            "rank_augmented": rank_aug,
            "unknowns": unknowns,
            "selected_ray_indices": [],
            "selected_ray_ids": [],
            "determinant": None,
            "solution": None,
            "image": None,
            "residual_vector": None,
            "residual_max": None,
            "residual_ok": False,
            "elapsed_ms": 0.0,
        }

    selected_indices, s_matrix, c_vector = select_independent_rows(mat_a, vec_b, tol=tol_val)
    selected_labels = [ray_ids[i] for i in selected_indices] if ray_ids is not None else []
    det_s = determinant(s_matrix, tol=tol_val)

    start_time = time.perf_counter()
    if method == "gauss":
        solution = gaussian_solve(s_matrix, c_vector, tol=tol_val)
    else:
        inv_s = matrix_inverse(s_matrix, tol=tol_val)
        c_col = [[val] for val in c_vector]
        x_col = matrix_multiply(inv_s, c_col)
        solution = [row[0] for row in x_col]
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    residual_vector, residual_max = compute_residual(mat_a, solution, vec_b)
    residual_ok = is_residual_acceptable(residual_max, vec_b)

    if not residual_ok:
        return {
            "status": "inconsistent",
            "method": method,
            "rank_A": rank_a,
            "rank_augmented": rank_aug,
            "unknowns": unknowns,
            "selected_ray_indices": selected_indices,
            "selected_ray_ids": selected_labels,
            "determinant": det_s,
            "solution": None,
            "image": None,
            "residual_vector": residual_vector,
            "residual_max": residual_max,
            "residual_ok": False,
            "elapsed_ms": elapsed_ms,
        }

    out_of_range = any(
        val < pixel_min - tol_val or val > pixel_max + tol_val
        for val in solution
    )
    if out_of_range:
        return {
            "status": "out_of_range",
            "method": method,
            "rank_A": rank_a,
            "rank_augmented": rank_aug,
            "unknowns": unknowns,
            "selected_ray_indices": selected_indices,
            "selected_ray_ids": selected_labels,
            "determinant": det_s,
            "solution": solution,
            "image": None,
            "residual_vector": residual_vector,
            "residual_max": residual_max,
            "residual_ok": True,
            "elapsed_ms": elapsed_ms,
        }

    image = unflatten_image(solution, size)
    return {
        "status": "unique",
        "method": method,
        "rank_A": rank_a,
        "rank_augmented": rank_aug,
        "unknowns": unknowns,
        "selected_ray_indices": selected_indices,
        "selected_ray_ids": selected_labels,
        "determinant": det_s,
        "solution": solution,
        "image": image,
        "residual_vector": residual_vector,
        "residual_max": residual_max,
        "residual_ok": True,
        "elapsed_ms": elapsed_ms,
    }


def compare_methods(
    A: Sequence[Sequence[float]],
    b: Sequence[float],
    size: int,
    tol: float = 1e-10,
    pixel_min: float = PIXEL_MIN,
    pixel_max: float = PIXEL_MAX,
    ray_ids: Sequence[str] | None = None,
) -> dict[str, object]:
    """Run both Gaussian elimination and inverse-matrix reconstruction on ``(A, b)``.

    Both solvers receive the exact same independent square subsystem selected
    from ``(A, b)``.
    """
    gauss_res = reconstruct(
        A, b, size, method="gauss", tol=tol, pixel_min=pixel_min, pixel_max=pixel_max, ray_ids=ray_ids
    )
    inv_res = reconstruct(
        A, b, size, method="inverse", tol=tol, pixel_min=pixel_min, pixel_max=pixel_max, ray_ids=ray_ids
    )

    max_diff: float | None = None
    agree = gauss_res["status"] == inv_res["status"]
    if gauss_res["solution"] is not None and inv_res["solution"] is not None:
        g_sol = gauss_res["solution"]
        i_sol = inv_res["solution"]
        assert isinstance(g_sol, list) and isinstance(i_sol, list)
        max_diff = max(abs(a - c) for a, c in zip(g_sol, i_sol))
        agree = agree and (max_diff <= RESIDUAL_REL_TOL)

    return {
        "gauss": gauss_res,
        "inverse": inv_res,
        "max_solution_diff": max_diff,
        "methods_agree": agree,
    }
