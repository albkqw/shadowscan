"""Interactive console interface for ShadowScan — Educational Image Reconstruction Lab.

Contains user interaction, menu navigation, and input parsing only.
All numerical computation is delegated to ``algorithms/`` and ``imaging/``.
"""

from __future__ import annotations

import math
import unittest
from pathlib import Path

from algorithms import (
    determinant,
    gaussian_solve,
    matrix_inverse,
    matrix_multiply,
    matrix_rank,
)
from imaging import (
    PIXEL_MAX,
    PIXEL_MIN,
    RAY_DEFINITIONS,
    REFERENCE_IMAGES,
    build_scan_matrix,
    compare_methods,
    export_html_report,
    format_comparison,
    format_diagnostics,
    format_image,
    format_matrix,
    format_number,
    format_vector,
    get_preset_rays,
    reconstruct,
    scan,
    validate_image,
    validate_measurements,
)

PRESET_MENU = (
    ("1", "incomplete", "Incomplete (row + column rays only — rank deficient)"),
    ("2", "full", "Full square system (exact independent ray set)"),
    ("3", "full_with_validation", "Full + validation ray (overdetermined consistency check)"),
)


def _parse_float_list(raw: str) -> list[float]:
    """Parse a space- or comma-separated string into finite floats."""
    cleaned = raw.replace(",", " ").strip()
    if not cleaned:
        raise ValueError("Input cannot be empty.")
    values: list[float] = []
    for token in cleaned.split():
        try:
            num = float(token)
        except ValueError as exc:
            raise ValueError(f"'{token}' is not a valid number.") from exc
        if not math.isfinite(num):
            raise ValueError(f"'{token}' is not a finite number.")
        values.append(num)
    return values


def _prompt_choice(prompt: str, valid_choices: set[str]) -> str:
    """prompt until user enters one of valid_choices"""
    while True:
        choice = input(prompt).strip()
        if choice in valid_choices:
            return choice
        allowed = ", ".join(sorted(valid_choices))
        print(f"  [Invalid input] Please choose one of: {allowed}.")


def _prompt_positive_int(prompt: str, max_value: int = 20) -> int:
    """prompt for a positive integer within [1, max_value]"""
    while True:
        raw = input(prompt).strip()
        try:
            val = int(raw)
        except ValueError:
            print("  [Invalid input] Enter a whole integer")
            continue
        if 1 <= val <= max_value:
            return val
        print(f"  [Invalid input] Value must be between 1 and {max_value}")


def _prompt_matrix(name: str, rows: int, cols: int) -> list[list[float]]:
    """Prompt row-by-row for a numeric matrix of exact shape ``rows x cols``."""
    print(f"Enter matrix {name} ({rows}x{cols}), {cols} numbers per row (space-separated):")
    matrix: list[list[float]] = []
    for r in range(rows):
        while True:
            raw = input(f"  Row {r + 1}: ")
            try:
                values = _parse_float_list(raw)
            except ValueError as err:
                print(f"  [Invalid input] {err} Please try row {r + 1} again.")
                continue
            if len(values) != cols:
                print(
                    f"  [Invalid input] Expected {cols} numbers, got {len(values)}. "
                    f"Please try row {r + 1} again."
                )
                continue
            matrix.append(values)
            break
    return matrix


def _prompt_vector(name: str, length: int) -> list[float]:
    """Prompt for a numeric vector of exact length."""
    while True:
        raw = input(f"Enter vector {name} ({length} space-separated numbers): ")
        try:
            values = _parse_float_list(raw)
        except ValueError as err:
            print(f"  [Invalid input] {err} Please try again.")
            continue
        if len(values) != length:
            print(
                f"  [Invalid input] Expected {length} numbers, got {len(values)}. "
                "Please try again."
            )
            continue
        return values


def _prompt_size() -> int:
    """prompt the user to pick image size 2 or 3"""
    choice = _prompt_choice("Select image size (2 for 2x2, 3 for 3x3): ", {"2", "3"})
    return int(choice)


def _prompt_method() -> str:
    """Gaussian elimination or inverse-matrix solver"""
    print("Select reconstruction solver:")
    print("  1. Gaussian elimination (partial pivoting)")
    print("  2. Inverse-matrix method (x = S^-1 * c)")
    choice = _prompt_choice("Method [1-2]: ", {"1", "2"})
    return "gauss" if choice == "1" else "inverse"


def _prompt_preset(size: int) -> tuple[str, list[str]]:
    """prompt for one of the named ray presets and return (preset_name, ray_ids)"""
    print(f"Select ray preset for {size}x{size} scanner:")
    for key, preset_name, desc in PRESET_MENU:
        rays = get_preset_rays(size, preset_name)
        print(f"  {key}. {desc}")
        print(f"     Rays ({len(rays)}): {', '.join(rays)}")
    choice = _prompt_choice("Preset [1-3]: ", {"1", "2", "3"})
    for key, preset_name, desc in PRESET_MENU:
        if choice == key:
            return preset_name, get_preset_rays(size, preset_name)
    raise RuntimeError("Unreachable preset selection.")


def _prompt_image(size: int) -> list[list[float]]:
    """Prompt for either the reference image or a custom user-defined image."""
    ref = REFERENCE_IMAGES[size]
    print(f"\nImage source for {size}x{size} grid (pixel intensities {PIXEL_MIN:g}..{PIXEL_MAX:g}):")
    print(f"  1. Use built-in {size}x{size} reference image")
    print("  2. Enter custom pixel intensities")
    choice = _prompt_choice("Source [1-2]: ", {"1", "2"})
    if choice == "1":
        print("Loaded reference image:")
        print(format_image(ref, show_ascii=True))
        return [list(row) for row in ref]

    print(
        f"Enter {size} rows of {size} numbers in [{PIXEL_MIN:g}, {PIXEL_MAX:g}] "
        "(space-separated):"
    )
    while True:
        rows: list[list[float]] = []
        for r in range(size):
            while True:
                raw = input(f"  Row {r + 1}: ")
                try:
                    vals = _parse_float_list(raw)
                except ValueError as err:
                    print(f"  [Invalid input] {err} Please retry row {r + 1}.")
                    continue
                if len(vals) != size:
                    print(
                        f"  [Invalid input] Expected {size} pixels, got {len(vals)}. "
                        f"Please retry row {r + 1}."
                    )
                    continue
                if any(v < PIXEL_MIN or v > PIXEL_MAX for v in vals):
                    print(
                        f"  [Invalid input] Every pixel must be between "
                        f"{PIXEL_MIN:g} and {PIXEL_MAX:g}. Please retry row {r + 1}."
                    )
                    continue
                rows.append(vals)
                break
        try:
            return validate_image(rows, size=size)
        except ValueError as err:
            print(f"  [Invalid image] {err}")


def _prompt_manual_measurements(
    size: int,
    ray_ids: list[str],
    A: list[list[float]],
) -> list[float]:
    """Prompt for manually entered ray measurements with per-ray bound validation."""
    catalog = RAY_DEFINITIONS[size]
    print("\nRay order and feasible measurement bounds:")
    for idx, (rid, row) in enumerate(zip(ray_ids, A), start=1):
        crossed = int(sum(row))
        desc = catalog[rid]["description"]
        print(
            f"  {idx:>2}. {rid:<3} — {desc:<32} "
            f"[range 0..{int(PIXEL_MAX * crossed)}]"
        )

    while True:
        raw = input(
            f"\nEnter {len(ray_ids)} measurements in the order above (space-separated): "
        )
        try:
            values = _parse_float_list(raw)
            return validate_measurements(values, A)
        except ValueError as err:
            print(f"  [Invalid measurements] {err} Please try again.")


def _offer_html_export(
    result: dict[str, object],
    measurements: list[float],
    ray_ids: list[str],
    reference_image: list[list[float]] | None = None,
) -> None:
    """Optionally save an HTML/SVG preview of the reconstruction."""
    if result.get("image") is None:
        return
    answer = input("\nExport HTML/SVG grayscale preview to file? [y/N]: ").strip().lower()
    if answer != "y":
        return
    default_path = Path("shadowscan_report.html")
    raw_path = input(f"Output filename [{default_path}]: ").strip()
    target = Path(raw_path) if raw_path else default_path
    try:
        export_html_report(
            result,
            measurements,
            ray_ids=ray_ids,
            reference_image=reference_image,
            output_path=target,
        )
        print(f"Saved HTML report to {target.resolve()}")
    except OSError as err:
        print(f"  [File error] Could not save HTML report: {err}")


# ---------------------------------------------------------------------------
# Menu handlers
# ---------------------------------------------------------------------------


def run_individual_algorithms() -> None:
    """option 1: interactive runner for all 5 core linear algebra algorithms"""
    while True:
        print("\n" + "-" * 52)
        print("MATHEMATICAL ALGORITHMS (GENERIC MATRIX INPUT)")
        print("-" * 52)
        print(" 1. Matrix multiplication (A * B)")
        print(" 2. Gaussian elimination (solve A * x = b)")
        print(" 3. Matrix determinant (det(A))")
        print(" 4. Matrix inverse (A^-1)")
        print(" 5. Matrix rank (rank(A))")
        print(" 0. Back to main menu")

        choice = _prompt_choice("Choose algorithm [0-5]: ", {"0", "1", "2", "3", "4", "5"})
        if choice == "0":
            return

        try:
            if choice == "1":
                rows_a = _prompt_positive_int("Rows of A: ")
                cols_a = _prompt_positive_int("Columns of A: ")
                mat_a = _prompt_matrix("A", rows_a, cols_a)
                rows_b = _prompt_positive_int("Rows of B: ")
                cols_b = _prompt_positive_int("Columns of B: ")
                mat_b = _prompt_matrix("B", rows_b, cols_b)
                product = matrix_multiply(mat_a, mat_b)
                print("\nResult A * B:")
                print(format_matrix(product))

            elif choice == "2":
                n = _prompt_positive_int("Size n of square matrix A (n x n): ")
                mat_a = _prompt_matrix("A", n, n)
                vec_b = _prompt_vector("b", n)
                sol = gaussian_solve(mat_a, vec_b)
                print("\nUnique solution x:")
                print(format_vector(sol))

            elif choice == "3":
                n = _prompt_positive_int("Size n of square matrix A (n x n): ")
                mat_a = _prompt_matrix("A", n, n)
                det_val = determinant(mat_a)
                print(f"\ndet(A) = {format_number(det_val)}")

            elif choice == "4":
                n = _prompt_positive_int("Size n of square matrix A (n x n): ")
                mat_a = _prompt_matrix("A", n, n)
                inv_a = matrix_inverse(mat_a)
                print("\nInverse matrix A^-1:")
                print(format_matrix(inv_a))
                check = matrix_multiply(mat_a, inv_a)
                print("\nVerification A * A^-1:")
                print(format_matrix(check))

            elif choice == "5":
                rows = _prompt_positive_int("Rows of A: ")
                cols = _prompt_positive_int("Columns of A: ")
                mat_a = _prompt_matrix("A", rows, cols)
                rk = matrix_rank(mat_a)
                print(f"\nrank(A) = {rk} (for a {rows}x{cols} matrix)")

        except ValueError as err:
            print(f"\n[Mathematical/Input Error] {err}")


def run_scan_and_reconstruct() -> None:
    """option 2: simulate virtual scanning of a user/reference image and reconstruct"""
    print("\n" + "-" * 52)
    print("SCAN AND RECONSTRUCT A USER-DEFINED IMAGE")
    print("-" * 52)
    size = _prompt_size()
    image = _prompt_image(size)
    preset_name, ray_ids = _prompt_preset(size)
    method = _prompt_method()

    scan_matrix = build_scan_matrix(size, ray_ids)
    measurements = scan(image, scan_matrix)
    result = reconstruct(scan_matrix, measurements, size, method=method, ray_ids=ray_ids)

    print("\n" + "=" * 52)
    print("RECONSTRUCTION RESULTS (SIMULATION MODE)")
    print("=" * 52)
    print(
        format_diagnostics(
            result,
            measurements,
            ray_ids=ray_ids,
            reference_image=image,
        )
    )
    _offer_html_export(result, measurements, ray_ids, reference_image=image)


def run_manual_reconstruction() -> None:
    """Option 3: Reconstruct an unknown image from manually entered ray sums."""
    print("\n" + "-" * 52)
    print("RECONSTRUCT FROM MANUALLY ENTERED MEASUREMENTS")
    print("-" * 52)
    size = _prompt_size()
    _, ray_ids = _prompt_preset(size)
    scan_matrix = build_scan_matrix(size, ray_ids)
    measurements = _prompt_manual_measurements(size, ray_ids, scan_matrix)
    method = _prompt_method()

    result = reconstruct(scan_matrix, measurements, size, method=method, ray_ids=ray_ids)

    print("\n" + "=" * 52)
    print("RECONSTRUCTION RESULTS (MANUAL MEASUREMENTS)")
    print("=" * 52)
    print(
        format_diagnostics(
            result,
            measurements,
            ray_ids=ray_ids,
            reference_image=None,
        )
    )
    _offer_html_export(result, measurements, ray_ids, reference_image=None)


def run_missing_data_challenge() -> None:
    """Option 4: Demonstrate before-and-after effect of adding independent rays."""
    print("\n" + "-" * 52)
    print("MISSING-DATA CHALLENGE (BEFORE AND AFTER ADDING RAYS)")
    print("-" * 52)
    size = _prompt_size()
    image = _prompt_image(size)
    method = _prompt_method()

    incomplete_rays = get_preset_rays(size, "incomplete")
    full_rays = get_preset_rays(size, "full_with_validation")

    a_incomplete = build_scan_matrix(size, incomplete_rays)
    b_incomplete = scan(image, a_incomplete)
    res_before = reconstruct(
        a_incomplete, b_incomplete, size, method=method, ray_ids=incomplete_rays
    )

    print("\n" + "=" * 56)
    print("STAGE 1: BEFORE ADDING DIAGONAL RAYS (INCOMPLETE SCAN)")
    print("=" * 56)
    print(
        format_diagnostics(
            res_before,
            b_incomplete,
            ray_ids=incomplete_rays,
            reference_image=None,
        )
    )
    if size == 2 and image == REFERENCE_IMAGES[2]:
        print(
            "\nAmbiguity illustration: Both [[3, 2], [4, 0]] and [[4, 1], [3, 1]] "
            "produce the exact same row/column sums [5, 4, 7, 2]!"
        )

    added_rays = [r for r in full_rays if r not in incomplete_rays]
    a_full = build_scan_matrix(size, full_rays)
    b_full = scan(image, a_full)
    res_after = reconstruct(a_full, b_full, size, method=method, ray_ids=full_rays)

    print("\n" + "=" * 56)
    print(f"STAGE 2: AFTER ADDING RAY(S) {', '.join(added_rays)} (FULL SCAN)")
    print("=" * 56)
    print(
        format_diagnostics(
            res_after,
            b_full,
            ray_ids=full_rays,
            reference_image=image,
        )
    )


def run_method_comparison() -> None:
    """Option 5: Compare Gaussian elimination vs. inverse-matrix reconstruction."""
    print("\n" + "-" * 52)
    print("COMPARE GAUSSIAN ELIMINATION AND INVERSE-MATRIX METHODS")
    print("-" * 52)
    size = _prompt_size()
    print("Input mode:")
    print("  1. Simulate measurements from an image (reference or custom)")
    print("  2. Enter measurements manually")
    mode = _prompt_choice("Mode [1-2]: ", {"1", "2"})

    _, ray_ids = _prompt_preset(size)
    scan_matrix = build_scan_matrix(size, ray_ids)

    reference_image: list[list[float]] | None = None
    if mode == "1":
        reference_image = _prompt_image(size)
        measurements = scan(reference_image, scan_matrix)
    else:
        measurements = _prompt_manual_measurements(size, ray_ids, scan_matrix)

    comparison = compare_methods(scan_matrix, measurements, size, ray_ids=ray_ids)
    print()
    print(
        format_comparison(
            comparison,
            measurements,
            ray_ids=ray_ids,
            reference_image=reference_image,
        )
    )


def run_automated_tests() -> None:
    """Option 6: Run the project's unittest suite from inside the application."""
    print("\n" + "=" * 56)
    print("RUNNING AUTOMATED TEST SUITE (tests/)")
    print("=" * 56)
    tests_dir = Path(__file__).resolve().parent / "tests"
    suite = unittest.defaultTestLoader.discover(start_dir=str(tests_dir))
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    print(
        f"\nSummary: ran {result.testsRun} tests | "
        f"failures={len(result.failures)} | errors={len(result.errors)}"
    )


def main() -> None:
    """main console menu loop"""
    while True:
        print("\n" + "=" * 52)
        print("SHADOWSCAN – IMAGE RECONSTRUCTION LAB")
        print("=" * 52)
        print(" 1. Run mathematical algorithms individually")
        print(" 2. Scan and reconstruct a user-defined image")
        print(" 3. Reconstruct from manually entered measurements")
        print(" 4. Missing-data challenge (before and after adding rays)")
        print(" 5. Compare Gaussian and inverse-matrix methods")
        print(" 6. Run automated test suite")
        print(" 0. Exit")

        choice = _prompt_choice("\nSelect an option [0-6]: ", {"0", "1", "2", "3", "4", "5", "6"})
        if choice == "0":
            print("bye!")
            break
        elif choice == "1":
            run_individual_algorithms()
        elif choice == "2":
            run_scan_and_reconstruct()
        elif choice == "3":
            run_manual_reconstruction()
        elif choice == "4":
            run_missing_data_challenge()
        elif choice == "5":
            run_method_comparison()
        elif choice == "6":
            run_automated_tests()


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nSession terminated. Goodbye!")
