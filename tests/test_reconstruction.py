"""Unit tests for virtual scanning, rank classification, and reconstruction (T06–T11)."""

from __future__ import annotations

import unittest

from imaging import (
    REFERENCE_IMAGES,
    analyze_system,
    build_scan_matrix,
    compare_methods,
    compute_mae,
    export_html_report,
    format_diagnostics,
    format_image,
    get_preset_rays,
    reconstruct,
    scan,
    validate_image,
    validate_measurements,
)


class TestImageReconstruction(unittest.TestCase):
    """Acceptance tests covering T06–T11 and 2x2 / 3x3 scanning pipelines."""

    def assertVectorAlmostEqual(
        self,
        actual: list[float],
        expected: list[float],
        places: int = 8,
    ) -> None:
        self.assertEqual(len(actual), len(expected))
        for a, e in zip(actual, expected):
            self.assertAlmostEqual(a, e, places=places)

    def assertImageAlmostEqual(
        self,
        actual: list[list[float]],
        expected: list[list[float]],
        places: int = 8,
    ) -> None:
        self.assertEqual(len(actual), len(expected))
        for row_a, row_e in zip(actual, expected):
            self.assertVectorAlmostEqual(row_a, row_e, places=places)

    def test_T06_insufficient_data_underdetermined(self) -> None:
        """T06: 2x2 rays R1,R2,C1,C2 with [5,4,7,2] -> underdetermined; ranks=3,3; no image."""
        rays = get_preset_rays(2, "incomplete")
        A = build_scan_matrix(2, rays)
        b = [5, 4, 7, 2]

        # Confirm two distinct images give identical measurements
        img_a = [[3, 2], [4, 0]]
        img_b = [[4, 1], [3, 1]]
        self.assertEqual(scan(img_a, A), [5.0, 4.0, 7.0, 2.0])
        self.assertEqual(scan(img_b, A), [5.0, 4.0, 7.0, 2.0])

        res = reconstruct(A, b, size=2, method="gauss", ray_ids=rays)
        self.assertEqual(res["status"], "underdetermined")
        self.assertEqual(res["rank_A"], 3)
        self.assertEqual(res["rank_augmented"], 3)
        self.assertIsNone(res["solution"])
        self.assertIsNone(res["image"])
        self.assertIsNone(res["determinant"])

    def test_T07_inconsistent_data(self) -> None:
        """T07: 2x2 rays R1,R2,C1,C2 with b=[5,4,7,3] -> inconsistent; ranks=3,4; no image."""
        rays = get_preset_rays(2, "incomplete")
        A = build_scan_matrix(2, rays)
        b = [5, 4, 7, 3]

        analysis = analyze_system(A, b)
        self.assertEqual(analysis["status"], "inconsistent")
        self.assertEqual(analysis["rank_A"], 3)
        self.assertEqual(analysis["rank_augmented"], 4)

        res = reconstruct(A, b, size=2, method="inverse", ray_ids=rays)
        self.assertEqual(res["status"], "inconsistent")
        self.assertIsNone(res["solution"])
        self.assertIsNone(res["image"])

    def test_T08_overdetermined_2x2_recovery_both_methods(self) -> None:
        """T08: All five 2x2 rays with b=[5,4,7,2,3] -> unique [3,2,4,0], residual~0, both agree."""
        rays = get_preset_rays(2, "full_with_validation")
        A = build_scan_matrix(2, rays)
        b = [5, 4, 7, 2, 3]

        comp = compare_methods(A, b, size=2, ray_ids=rays)
        self.assertTrue(comp["methods_agree"])
        self.assertAlmostEqual(comp["max_solution_diff"], 0.0, places=9)

        for key in ("gauss", "inverse"):
            res = comp[key]
            self.assertEqual(res["status"], "unique")
            self.assertEqual(res["rank_A"], 4)
            self.assertEqual(res["rank_augmented"], 4)
            self.assertEqual(res["selected_ray_indices"], [0, 1, 2, 4])
            self.assertAlmostEqual(res["determinant"], 2.0, places=8)
            self.assertVectorAlmostEqual(res["solution"], [3.0, 2.0, 4.0, 0.0])
            self.assertImageAlmostEqual(res["image"], REFERENCE_IMAGES[2])
            self.assertLess(res["residual_max"], 1e-10)
            self.assertAlmostEqual(compute_mae(res["image"], REFERENCE_IMAGES[2]), 0.0, places=10)

    def test_T09_3x3_reference_cross_image(self) -> None:
        """T09: 3x3 nine-ray set -> det=-8, rank=9, cross image, residual~0, both agree."""
        rays = get_preset_rays(3, "full")
        A = build_scan_matrix(3, rays)
        b = scan(REFERENCE_IMAGES[3], A)
        self.assertVectorAlmostEqual(b, [9, 27, 9, 9, 27, 18, 18, 18, 9])

        comp = compare_methods(A, b, size=3, ray_ids=rays)
        self.assertTrue(comp["methods_agree"])
        self.assertAlmostEqual(comp["max_solution_diff"], 0.0, places=9)

        for key in ("gauss", "inverse"):
            res = comp[key]
            self.assertEqual(res["status"], "unique")
            self.assertEqual(res["rank_A"], 9)
            self.assertEqual(res["rank_augmented"], 9)
            self.assertAlmostEqual(res["determinant"], -8.0, places=8)
            self.assertVectorAlmostEqual(res["solution"], [0, 9, 0, 9, 9, 9, 0, 9, 0])
            self.assertImageAlmostEqual(res["image"], REFERENCE_IMAGES[3])
            self.assertLess(res["residual_max"], 1e-10)

    def test_3x3_overdetermined_with_C3_validation_and_incomplete_rank5(self) -> None:
        """Verify 3x3 incomplete preset has rank 5 and 10-ray preset validates C3=9."""
        inc_rays = get_preset_rays(3, "incomplete")
        A_inc = build_scan_matrix(3, inc_rays)
        b_inc = scan(REFERENCE_IMAGES[3], A_inc)
        res_inc = reconstruct(A_inc, b_inc, size=3, method="gauss", ray_ids=inc_rays)
        self.assertEqual(res_inc["status"], "underdetermined")
        self.assertEqual(res_inc["rank_A"], 5)
        self.assertEqual(res_inc["rank_augmented"], 5)

        val_rays = get_preset_rays(3, "full_with_validation")
        A_val = build_scan_matrix(3, val_rays)
        b_val = scan(REFERENCE_IMAGES[3], A_val)
        self.assertEqual(b_val[-1], 9.0)  # C3 expected sum = 9
        res_val = reconstruct(A_val, b_val, size=3, method="inverse", ray_ids=val_rays)
        self.assertEqual(res_val["status"], "unique")
        self.assertLess(res_val["residual_max"], 1e-10)

        # Perturbing C3 makes the 10-ray overdetermined system inconsistent
        b_bad = list(b_val)
        b_bad[-1] = 10.0
        res_bad = reconstruct(A_val, b_bad, size=3, method="gauss", ray_ids=val_rays)
        self.assertEqual(res_bad["status"], "inconsistent")

    def test_T10_invalid_inputs_scanner_and_reconstruction(self) -> None:
        """T10 (scanner subset): wrong measurement count, pixel > 9, out-of-range ray sum."""
        rays = get_preset_rays(2, "full")
        A = build_scan_matrix(2, rays)

        # Wrong measurement count
        with self.assertRaises(ValueError):
            validate_measurements([5, 4, 7], A)

        # Measurement exceeding 9 * L (L=2 -> max 18)
        with self.assertRaises(ValueError):
            validate_measurements([19, 4, 7, 3], A)

        # Pixel intensity > 9
        with self.assertRaises(ValueError):
            validate_image([[3, 10], [4, 0]], size=2)

        # Negative pixel intensity
        with self.assertRaises(ValueError):
            validate_image([[3, -1], [4, 0]], size=2)

        # Unsupported size
        with self.assertRaises(ValueError):
            build_scan_matrix(4, ["R1"])

        # Unknown solver method
        with self.assertRaises(ValueError):
            reconstruct(A, [5, 4, 7, 3], size=2, method="qr")

    def test_T11_out_of_range_algebraic_solution(self) -> None:
        """T11: 2x2 R1,R2,C1,D1 with b=[0,2,3,0] -> [0.5,-0.5,2.5,-0.5], rejected as image."""
        rays = get_preset_rays(2, "full")
        A = build_scan_matrix(2, rays)
        b = [0, 2, 3, 0]

        # Individual ray sums are all within [0, 18]
        validated = validate_measurements(b, A)
        self.assertEqual(validated, [0.0, 2.0, 3.0, 0.0])

        res = reconstruct(A, b, size=2, method="gauss", ray_ids=rays)
        self.assertEqual(res["status"], "out_of_range")
        self.assertVectorAlmostEqual(res["solution"], [0.5, -0.5, 2.5, -0.5])
        self.assertIsNone(res["image"])
        self.assertLess(res["residual_max"], 1e-10)

        # Diagnostics must display fractional raw solution without clipping
        report = format_diagnostics(res, b, ray_ids=rays, reference_image=None)
        self.assertIn("OUT_OF_RANGE", report)
        self.assertIn("0.5", report)
        self.assertIn("-0.5", report)
        self.assertNotIn("MAE", report)

    def test_visualization_and_html_export(self) -> None:
        """Verify text/ASCII image rendering and standalone HTML/SVG generation."""
        rays = get_preset_rays(2, "full")
        A = build_scan_matrix(2, rays)
        b = scan(REFERENCE_IMAGES[2], A)
        res = reconstruct(A, b, size=2, method="gauss", ray_ids=rays)

        rendered = format_image(res["image"], show_ascii=True)
        self.assertIn("ASCII grayscale view", rendered)

        html = export_html_report(res, b, ray_ids=rays, reference_image=REFERENCE_IMAGES[2])
        self.assertIn("<svg", html)
        self.assertIn("ShadowScan", html)


if __name__ == "__main__":
    unittest.main()
