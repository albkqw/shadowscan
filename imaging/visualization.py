"""Console formatting, ASCII grayscale rendering, and optional HTML/SVG export."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Sequence

from imaging.reconstruction import compute_mae

# 10 brightness levels mapping intensities 0 (dark/empty) through 9 (bright/dense)
GRAYSCALE_RAMP = " .:-=+*#%@"


def format_number(value: float, tol: float = 1e-10, decimals: int = 4) -> str:
    """Format a floating-point number without hiding real fractional values.

    Tiny numerical deviations within ``tol`` of an integer are displayed cleanly
    as that integer; genuine fractional values (e.g., 0.5, -0.5, 2.5) retain
    their fractional representation.
    """
    if abs(value) <= tol:
        return "0"
    nearest_int = round(value)
    if abs(value - nearest_int) <= tol:
        return str(nearest_int)
    formatted = f"{value:.{decimals}f}".rstrip("0").rstrip(".")
    return "0" if formatted == "-0" else formatted


def format_vector(vector: Sequence[float], tol: float = 1e-10, decimals: int = 4) -> str:
    """format a 1D numeric vector as a bracketed list"""
    items = [format_number(v, tol=tol, decimals=decimals) for v in vector]
    return "[" + ", ".join(items) + "]"


def format_matrix(
    matrix: Sequence[Sequence[float]],
    tol: float = 1e-10,
    decimals: int = 4,
) -> str:
    """format a 2D numeric matrix with aligned columns"""
    str_rows = [
        [format_number(val, tol=tol, decimals=decimals) for val in row]
        for row in matrix
    ]
    col_count = len(str_rows[0])
    widths = [
        max(len(str_rows[r][c]) for r in range(len(str_rows)))
        for c in range(col_count)
    ]
    lines = []
    for row in str_rows:
        padded = "  ".join(val.rjust(widths[c]) for c, val in enumerate(row))
        lines.append(f"[ {padded} ]")
    return "\n".join(lines)


def _pixel_to_ascii(value: float) -> str:
    """map a pixel intensity in [0, 9] to a 2-character ASCII shade"""
    idx = int(round(value))
    idx = max(0, min(len(GRAYSCALE_RAMP) - 1, idx))
    ch = GRAYSCALE_RAMP[idx]
    return ch * 2


def format_image(
    image: Sequence[Sequence[float]],
    show_ascii: bool = True,
    tol: float = 1e-10,
) -> str:
    """format a grayscale image as a numeric grid and optional ASCII visual"""
    numeric_block = format_matrix(image, tol=tol)
    if not show_ascii:
        return numeric_block

    n_cols = len(image[0])
    border = "+" + "--" * n_cols + "+"
    ascii_lines = [border]
    for row in image:
        shaded = "".join(_pixel_to_ascii(val) for val in row)
        ascii_lines.append(f"|{shaded}|")
    ascii_lines.append(border)

    return (
        "Numeric intensities (0–9):\n"
        + numeric_block
        + "\nASCII grayscale view:\n"
        + "\n".join(ascii_lines)
    )


def format_diagnostics(
    result: dict[str, object],
    measurements: Sequence[float],
    ray_ids: Sequence[str] | None = None,
    reference_image: Sequence[Sequence[float]] | None = None,
    tol: float = 1e-10,
) -> str:
    """Build a complete console diagnostic report for a reconstruction result."""
    lines: list[str] = []
    status = str(result["status"])
    method = str(result["method"])
    method_label = (
        "Gaussian elimination" if method == "gauss" else "Inverse matrix (S^-1 * c)"
    )

    lines.append(f"Solver method       : {method_label}")
    lines.append(f"System status       : {status.upper()}")
    if ray_ids is not None:
        ray_summary = ", ".join(
            f"{rid}={format_number(val, tol=tol)}"
            for rid, val in zip(ray_ids, measurements)
        )
        lines.append(f"Measurements (b)    : {ray_summary}")
    else:
        lines.append(f"Measurements (b)    : {format_vector(measurements, tol=tol)}")

    lines.append(
        f"Rank diagnostics    : rank(A) = {result['rank_A']}, "
        f"rank([A | b]) = {result['rank_augmented']}, "
        f"unknowns = {result['unknowns']}"
    )

    selected_indices = result.get("selected_ray_indices") or []
    selected_ids = result.get("selected_ray_ids") or []
    if selected_indices:
        if selected_ids:
            chosen_str = ", ".join(
                f"{rid} (row {idx})" for idx, rid in zip(selected_indices, selected_ids)
            )
        else:
            chosen_str = ", ".join(f"row {idx}" for idx in selected_indices)
        lines.append(f"Selected equations  : {chosen_str}")

    det = result.get("determinant")
    if det is not None:
        assert isinstance(det, (int, float))
        lines.append(f"Determinant det(S)  : {format_number(det, tol=tol)}")

    elapsed_ms = result.get("elapsed_ms")
    if isinstance(elapsed_ms, (int, float)) and elapsed_ms > 0.0:
        lines.append(f"Solver runtime      : {elapsed_ms:.4f} ms")

    if status == "underdetermined":
        lines.append(
            "Explanation         : Insufficient independent measurements "
            "(rank(A) = rank([A | b]) < unknowns). Infinitely many real solutions "
            "match these measurements; no unique image can be claimed."
        )
    elif status == "inconsistent":
        lines.append(
            "Explanation         : Contradictory measurements "
            "(rank([A | b]) > rank(A) or residual check failed). "
            "No image satisfies all ray equations simultaneously."
        )
        if result.get("residual_max") is not None:
            res_max = result["residual_max"]
            assert isinstance(res_max, (int, float))
            lines.append(f"Max residual |Ax-b| : {res_max:.3e}")
    elif status == "out_of_range":
        sol = result["solution"]
        res_max = result["residual_max"]
        assert isinstance(sol, list) and isinstance(res_max, (int, float))
        lines.append(f"Raw algebraic x     : {format_vector(sol, tol=tol)}")
        lines.append(f"Max residual |Ax-b| : {res_max:.3e}")
        lines.append(
            "Explanation         : The linear system has a unique algebraic solution, "
            "but at least one entry falls outside the valid pixel range [0, 9]. "
            "Rejected as a valid grayscale image (values are not clipped)."
        )
    elif status == "unique":
        sol = result["solution"]
        img = result["image"]
        res_max = result["residual_max"]
        assert isinstance(sol, list) and isinstance(img, list) and isinstance(res_max, (int, float))
        lines.append(f"Recovered vector x  : {format_vector(sol, tol=tol)}")
        lines.append(f"Max residual |Ax-b| : {res_max:.3e} (within tolerance)")
        lines.append("\nReconstructed Image:")
        lines.append(format_image(img, show_ascii=True, tol=tol))

        if reference_image is not None:
            mae = compute_mae(img, reference_image)
            lines.append("\nGround-Truth Reference Image (Simulation Mode):")
            lines.append(format_image(reference_image, show_ascii=True, tol=tol))
            lines.append(f"Mean Absolute Pixel Error (MAE): {mae:.3e}")

    return "\n".join(lines)


def format_comparison(
    comparison: dict[str, object],
    measurements: Sequence[float],
    ray_ids: Sequence[str] | None = None,
    reference_image: Sequence[Sequence[float]] | None = None,
    tol: float = 1e-10,
) -> str:
    """Format a side-by-side diagnostic summary comparing Gaussian vs Inverse solvers."""
    gauss_res = comparison["gauss"]
    inv_res = comparison["inverse"]
    assert isinstance(gauss_res, dict) and isinstance(inv_res, dict)

    lines = [
        "=" * 64,
        "METHOD COMPARISON: GAUSSIAN ELIMINATION vs. INVERSE MATRIX",
        "=" * 64,
        f"System status       : {str(gauss_res['status']).upper()}",
        f"Rank diagnostics    : rank(A) = {gauss_res['rank_A']}, "
        f"rank([A | b]) = {gauss_res['rank_augmented']}, "
        f"unknowns = {gauss_res['unknowns']}",
    ]

    if ray_ids is not None:
        lines.append("Rays                : " + ", ".join(ray_ids))
    lines.append("Measurements (b)    : " + format_vector(measurements, tol=tol))

    if gauss_res["status"] not in ("unique", "out_of_range"):
        lines.append(
            "Result              : Both methods report a non-unique/inconsistent system; "
            "no solver comparison is possible."
        )
        return "\n".join(lines)

    det = gauss_res["determinant"]
    assert isinstance(det, (int, float))
    lines.append(f"Determinant det(S)  : {format_number(det, tol=tol)}")
    lines.append("")
    lines.append(
        f"  {'Metric':<24} | {'Gaussian Elimination':<22} | {'Inverse (S^-1 * c)':<22}"
    )
    lines.append("  " + "-" * 24 + "-+-" + "-" * 22 + "-+-" + "-" * 22)

    g_res = gauss_res["residual_max"]
    i_res = inv_res["residual_max"]
    g_ms = gauss_res["elapsed_ms"]
    i_ms = inv_res["elapsed_ms"]
    assert isinstance(g_res, (int, float)) and isinstance(i_res, (int, float))
    assert isinstance(g_ms, (int, float)) and isinstance(i_ms, (int, float))

    lines.append(f"  {'Status':<24} | {str(gauss_res['status']):<22} | {str(inv_res['status']):<22}")
    lines.append(f"  {'Max residual |Ax - b|':<24} | {g_res:<22.3e} | {i_res:<22.3e}")
    lines.append(f"  {'Runtime (ms)':<24} | {g_ms:<22.4f} | {i_ms:<22.4f}")

    if reference_image is not None and gauss_res["image"] is not None and inv_res["image"] is not None:
        g_mae = compute_mae(gauss_res["image"], reference_image)
        i_mae = compute_mae(inv_res["image"], reference_image)
        lines.append(f"  {'MAE vs. ground truth':<24} | {g_mae:<22.3e} | {i_mae:<22.3e}")

    max_diff = comparison["max_solution_diff"]
    if isinstance(max_diff, (int, float)):
        lines.append("")
        lines.append(f"Max |x_gauss - x_inv| : {max_diff:.3e}")
        lines.append(
            f"Methods agree         : {'YES' if comparison['methods_agree'] else 'NO'}"
        )

    if gauss_res["solution"] is not None:
        g_sol = gauss_res["solution"]
        assert isinstance(g_sol, list)
        lines.append(f"Solution vector x     : {format_vector(g_sol, tol=tol)}")

    if gauss_res["image"] is not None:
        g_img = gauss_res["image"]
        assert isinstance(g_img, list)
        lines.append("\nReconstructed Image:")
        lines.append(format_image(g_img, show_ascii=True, tol=tol))

    return "\n".join(lines)


def _image_to_svg(image: Sequence[Sequence[float]], title: str, cell_size: int = 72) -> str:
    """Render a small grayscale image as inline SVG (0 = dark, 9 = white)."""
    rows = len(image)
    cols = len(image[0])
    width = cols * cell_size
    height = rows * cell_size
    rects: list[str] = []
    for r, row in enumerate(image):
        for c, val in enumerate(row):
            shade = int(round(max(0.0, min(9.0, val)) / 9.0 * 240)) + 15
            text_color = "#111827" if shade > 140 else "#f9fafb"
            x = c * cell_size
            y = r * cell_size
            rects.append(
                f'<rect x="{x}" y="{y}" width="{cell_size}" height="{cell_size}" '
                f'fill="rgb({shade},{shade},{shade})" stroke="#475569" stroke-width="1.5"/>'
                f'<text x="{x + cell_size / 2}" y="{y + cell_size / 2 + 6}" '
                f'text-anchor="middle" font-family="monospace" font-size="18" '
                f'font-weight="700" fill="{text_color}">{escape(format_number(val))}</text>'
            )
    return (
        f'<div class="card"><h3>{escape(title)}</h3>'
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        + "".join(rects)
        + "</svg></div>"
    )


def export_html_report(
    result: dict[str, object],
    measurements: Sequence[float],
    ray_ids: Sequence[str] | None = None,
    reference_image: Sequence[Sequence[float]] | None = None,
    output_path: str | Path | None = None,
) -> str:
    """Generate a standalone HTML/SVG visualization report for a reconstruction."""
    svg_blocks: list[str] = []
    if result.get("image") is not None:
        img = result["image"]
        assert isinstance(img, list)
        svg_blocks.append(_image_to_svg(img, "Reconstructed Image"))
    if reference_image is not None:
        svg_blocks.append(_image_to_svg(reference_image, "Ground-Truth Reference"))

    diag_text = format_diagnostics(
        result, measurements, ray_ids=ray_ids, reference_image=reference_image
    )
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>ShadowScan Reconstruction Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         background: #0f172a; color: #e2e8f0; margin: 2rem; }}
  h1 {{ color: #38bdf8; margin-bottom: 0.25rem; }}
  .grid {{ display: flex; gap: 1.5rem; flex-wrap: wrap; margin: 1.5rem 0; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 1rem 1.25rem; }}
  .card h3 {{ margin-top: 0; color: #f8fafc; font-size: 1rem; }}
  pre {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px;
         padding: 1rem; overflow-x: auto; line-height: 1.45; }}
</style>
</head>
<body>
  <h1>ShadowScan &mdash; Algebraic Image Reconstruction</h1>
  <div class="grid">{''.join(svg_blocks)}</div>
  <pre>{escape(diag_text)}</pre>
</body>
</html>
"""
    if output_path is not None:
        Path(output_path).write_text(html, encoding="utf-8")
    return html
