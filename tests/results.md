# ShadowScan — Automated Test Results

**Command executed:**
```bash
python3 -m unittest discover -s tests -v
```

**Environment:** Python 3.12 (Standard Library only; no external numerical packages)  
**Overall Result:** 16/16 unit tests **PASSED** (`OK`, 0 failures, 0 errors).

## Acceptance Test Matrix (T01–T11)

| Test ID | Function / Scenario | Input | Expected Result | Actual Program Output | Status | Verification & Explanation |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **T01** | `matrix_multiply` | `[[1,2],[3,4]] × [[5,6],[7,8]]` | `[[19, 22], [43, 50]]` | `[[19.0, 22.0], [43.0, 50.0]]` | PASS | Exact match; verified inputs are not mutated. |
| **T02** | `gaussian_solve` | 2×2 square `S` (`R1,R2,C1,D1`), `b=[5,4,7,3]` | `[3, 2, 4, 0]` | `[3.0, 2.0, 4.0, 0.0]` | PASS | Exact recovery of reference vector `x` via partial pivoting + back substitution. |
| **T03** | `determinant` | Matrix `S` (`R1,R2,C1,D1`); singular `[[1,2],[2,4]]` | `+2`; `0` | `2.0`; `0.0` | PASS | Signed triangular diagonal product matches analytical determinant; singular matrix returns `0.0`. |
| **T04** | `matrix_inverse` | `A = [[4,7],[2,6]]` | `[[0.6,-0.7],[-0.2,0.4]]`, `A·A⁻¹ ≈ I` | `[[0.6, -0.7], [-0.2, 0.4]]`, `A·A⁻¹ = [[1.0, 0.0], [0.0, 1.0]]` | PASS | Gauss–Jordan elimination agrees within `1e-10` and `A·A⁻¹` reproduces `I₂`. |
| **T05** | `matrix_rank` & pivoting | `R1,R2,C1,C2` then `+D1`; solve `[[0,1],[1,1]]x=[2,5]` | `rank=3`, then `rank=4`; `x=[3,2]` | `rank=3`, `rank=4`; `[3.0, 2.0]` | PASS | Detects linear dependence `R1+R2=C1+C2` and handles zero leading pivot via row swap. |
| **T06** | Insufficient data | 2×2 `R1,R2,C1,C2`, `b=[5,4,7,2]` | `underdetermined`, ranks `3, 3`, `image=None` | `status='underdetermined'`, `rank_A=3`, `rank_aug=3`, `image=None` | PASS | Correctly refuses unique claim; both `[[3,2],[4,0]]` and `[[4,1],[3,1]]` yield `[5,4,7,2]`. |
| **T07** | Inconsistent data | 2×2 `R1,R2,C1,C2`, `b=[5,4,7,3]` | `inconsistent`, ranks `3, 4`, `image=None` | `status='inconsistent'`, `rank_A=3`, `rank_aug=4`, `image=None` | PASS | `R1+R2 = 9 ≠ 10 = C1+C2`, so `rank([A\|b]) > rank(A)` detects contradiction. |
| **T08** | Overdetermined 2×2 | All 5 rays `R1,R2,C1,C2,D1`, `b=[5,4,7,2,3]` | `unique`, `[3,2,4,0]`, residual `≈ 0`, methods agree | `status='unique'`, `[3.0,2.0,4.0,0.0]`, `residual_max=0.0`, `max_diff=0.0`, `agree=True` | PASS | Selects rows `[0,1,2,4]` (`det=+2`), verifies unused `C2` (`2+0=2`), both solvers identical. |
| **T09** | 3×3 reference cross | 9 rays (`R1..R3,C1,C2,D1..D4`), `b=[9,27,9,9,27,18,18,18,9]` | `det=-8`, `rank=9`, cross image, residual `≈ 0`, methods agree | `det=-8.0`, `rank=9`, `[0,9,0,9,9,9,0,9,0]`, `residual_max=0.0`, `max_diff=2.66e-15`, `agree=True` | PASS | Exact cross image recovered; tiny `2.66e-15` difference between solvers is standard IEEE 754 floating-point rounding. |
| **T10** | Invalid inputs | `(1×3)*(1×2)`, singular `matrix_inverse`, 3 measurements for 4 rays, pixel `10 > 9` | Meaningful `ValueError`, no unhandled crash | Raises descriptive `ValueError` for every case (shape mismatch, singular pivot, count mismatch, pixel out of `[0, 9]`) | PASS | All invalid inputs rejected cleanly with clear messages. |
| **T11** | Out-of-range solution | 2×2 `R1,R2,C1,D1`, `b=[0,2,3,0]` | `status='out_of_range'`, raw `[0.5,-0.5,2.5,-0.5]`, `image=None` | `status='out_of_range'`, `solution=[0.5, -0.5, 2.5, -0.5]`, `image=None`, `residual_max=0.0` | PASS | Algebraically unique with zero residual, but negative pixels violate `[0, 9]`; rejected without clipping or rounding. |

## Additional Automated Tests Covered

- **Rectangular matrix multiplication:** `(2×3) × (3×2) -> (2×2)` verified against exact product.
- **1×1 and zero-matrix edge cases:** `determinant([[7]]) == 7`, `matrix_inverse([[4]]) == [[0.25]]`, `matrix_rank(zero_2x3) == 0`.
- **Input validation edge cases:** Ragged matrices, empty matrices, `NaN`/`Inf`, and Python `bool` entries (`True`/`False`) are explicitly rejected.
- **3×3 incomplete & 10-ray validation preset:** Confirms 3×3 row+column preset has `rank = 5`, 10-ray preset checks extra `C3 = 9` ray, and perturbing `C3 = 10` triggers `inconsistent`.
- **Visualization & HTML/SVG export:** Verifies ASCII grayscale formatting and standalone HTML/SVG report output.
