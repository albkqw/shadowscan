# ShadowScan — Educational Algebraic Image Reconstruction Library

**Mathematical Topic:** Linear Algebra  

---

## 1. Project Overview

**ShadowScan** is a from-scratch Python linear algebra library and interactive console laboratory that models how a small hidden grayscale image (`2×2` or `3×3`, pixel intensities in `[0, 9]`) can be reconstructed from indirect virtual line-ray sum measurements.

Each virtual ray crosses a known subset of pixels and measures their sum. Flattening the `N × N` image `X` in row-major order into a vector `x` of length `n = N²` converts the scanning process into a linear system:

$$A x = b$$

Using **five core linear algebra algorithms built entirely from scratch**, ShadowScan diagnoses whether the measurements yield a unique solution, an underdetermined system (missing information), an inconsistent system (contradictory measurements), or an algebraically unique solution that falls outside the valid pixel range `[0, 9]`.

---

## 2. Mathematical Algorithms Implemented from Scratch

| Module | Function | Method & Contract |
| :--- | :--- | :--- |
| `algorithms/matrix_operations.py` | `matrix_multiply(A, B)` | Nested-loop product `C[i][j] = Σ A[i][t] B[t][j]` with strict shape/finite validation; returns a new matrix without mutating inputs. |
| `algorithms/gaussian.py` | `gaussian_solve(A, b, tol=1e-10)` | Augmented matrix `[A \| b]`, forward elimination with partial pivoting, back substitution; raises `ValueError` on singular systems. |
| `algorithms/determinant.py` | `determinant(A, tol=1e-10)` | Upper-triangular row elimination with partial pivoting tracking row swaps `(-1)^swaps · Π U[i][i]`; returns `0.0` for singular matrices. |
| `algorithms/inverse.py` | `matrix_inverse(A, tol=1e-10)` | Gauss–Jordan elimination on `[A \| I] → [I \| A⁻¹]` with partial pivoting; raises `ValueError` if singular. |
| `algorithms/rank.py` | `matrix_rank(A, tol=1e-10)` | Row-echelon elimination with partial pivoting for arbitrary rectangular `m × n` matrices; returns the count of nonzero pivots. |

### System Classification & Reconstruction Pipeline (`imaging/`)

1. **Rank Diagnostics (`analyze_system`):** Compares `r = rank(A)` and `r_a = rank([A | b])` against `n = N²`:
   - `r_a > r` → **`inconsistent`** (no solution satisfies all rays).
   - `r_a = r < n` → **`underdetermined`** (infinitely many solutions; missing information).
   - `r_a = r = n` → **`unique`** algebraic solution exists.
2. **Independent-Row Selection (`select_independent_rows`):** When `m > n`, incrementally selects `n` linearly independent rows (keeping a row only when it strictly increases the rank) to form the square system `S x = c`.
3. **Dual Solvers (`reconstruct`, `compare_methods`):** Solves `S x = c` via either Gaussian elimination (`method='gauss'`) or inverse multiplication `x = S⁻¹ c` using `matrix_inverse` + `matrix_multiply` (`method='inverse'`).
4. **Validation (`compute_residual`, `compute_mae`):** Checks the residual `r = A x̂ − b` across **all** original rays (including unused validation rays) against `max |r_i| ≤ 10⁻⁸ · max(1, max |b_i|)`, verifies pixel intensities lie in `[0, 9]` without clipping (`out_of_range` otherwise), and reports MAE only in simulation mode where ground truth is known.

---

## 3. Project Structure

```text
shadowscan/
├── main.py                      # Interactive console menu (UI only; no core math)
├── algorithms/
│   ├── __init__.py
│   ├── matrix_operations.py     # matrix_multiply + shared validation helpers
│   ├── gaussian.py              # gaussian_solve (partial pivoting + back sub)
│   ├── determinant.py           # determinant (signed triangular product)
│   ├── inverse.py               # matrix_inverse (Gauss–Jordan elimination)
│   └── rank.py                  # matrix_rank (rectangular row-echelon rank)
├── imaging/
│   ├── __init__.py
│   ├── scanner.py               # Ray presets (2x2 & 3x3), build_scan_matrix, scan
│   ├── reconstruction.py        # analyze_system, select_independent_rows, reconstruct
│   └── visualization.py         # Numeric & ASCII grayscale output
├── tests/
│   ├── __init__.py
│   ├── test_algorithms.py       # Unit tests for T01–T05, T10 (math), edge cases
│   ├── test_reconstruction.py   # Unit tests for T06–T11, 2x2 & 3x3 pipelines
│   └── results.md               # Recorded actual test outputs & explanations
├── README.md
├── ShadowScan_Colab.ipynb       # Ready-to-run Google Colab notebook
├── online_link.txt              # Public Google Colab link & run instructions
└── presentation.pdf             # 10-slide defense presentation
```

---

## 4. Running Locally

From the project root directory:

### Run the interactive application
```bash
python3 main.py
```
(On Windows use `python` instead of `python3`.)

The console menu provides:
1. **Run mathematical algorithms individually** (generic matrix/vector inputs for all 5 algorithms)
2. **Scan and reconstruct a user-defined image** (`2×2` or `3×3`, custom or reference image)
3. **Reconstruct from manually entered measurements** (with per-ray `[0, 9L]` bound checks and rank diagnostics)
4. **Missing-data challenge** (before and after adding independent diagonal rays)
5. **Compare Gaussian and inverse-matrix methods** (side-by-side residuals, agreement, and timings)
6. **Run automated test suite**

### Run the automated test suite
```bash
python3 -m unittest discover -s tests -v
```

### Example inputs to try

| Menu option | Choices | Measurements | Result |
| :--- | :--- | :--- | :--- |
| 3 | size 2, preset 2 | `5 4 7 3` | `UNIQUE`, image `[[3,2],[4,0]]` |
| 3 | size 2, preset 1 | `5 4 7 2` | `UNDERDETERMINED` |
| 3 | size 2, preset 1 | `5 4 7 3` | `INCONSISTENT` |
| 3 | size 2, preset 2 | `0 2 3 0` | `OUT_OF_RANGE` |

### Known limitation

The zero-pivot tolerance `tol = 1e-10` is absolute, so it suits matrices with ordinary-sized
numbers. For entries around `1e8` and larger, or `1e-10` and smaller, rounding can make the
singularity check wrong; pass a different `tol` in that case.

---

## 5. Online Execution (Google Colab)

ShadowScan uses only the Python Standard Library, so it runs immediately in Google Colab without installing any third-party packages.

**Direct Google Colab Link:**  
https://colab.research.google.com/github/albkqw/shadowscan/blob/main/ShadowScan_Colab.ipynb

### How to run
1. Open the Google Colab link above (also saved in [`online_link.txt`](online_link.txt)).
2. Run **Cell 1** to clone the repository into `/content/shadowscan`.
3. Run **Cell 2** to execute all 16 automated unit tests (`python3 -m unittest discover -s tests -v`).
4. Run **Cell 3** to launch the interactive console application (`main.main()`).

---

## 6. Test Cases & Recorded Results Summary

All **16 automated tests** pass (`python3 -m unittest discover -s tests -v`). Highlights of the 11 specification acceptance tests (full actual outputs and explanations in [`tests/results.md`](tests/results.md)):

| ID | Scenario | Expected | Actual | Result |
| :--- | :--- | :--- | :--- | :---: |
| **T01** | `matrix_multiply` | `[[19,22],[43,50]]` | `[[19.0, 22.0], [43.0, 50.0]]` | PASS |
| **T02** | `gaussian_solve` (2×2 square) | `[3, 2, 4, 0]` | `[3.0, 2.0, 4.0, 0.0]` | PASS |
| **T03** | `determinant` (regular & singular) | `+2`, `0` | `2.0`, `0.0` | PASS |
| **T04** | `matrix_inverse` & `A·A⁻¹` | `[[0.6,-0.7],[-0.2,0.4]]`, `I₂` | Exact within `1e-10` | PASS |
| **T05** | `matrix_rank` & zero-pivot swap | `rank=3 → 4`, `x=[3, 2]` | `3`, `4`, `[3.0, 2.0]` | PASS |
| **T06** | Insufficient data (`R1,R2,C1,C2`) | `underdetermined`, ranks `3, 3` | `underdetermined`, `3, 3`, `image=None` | PASS |
| **T07** | Inconsistent data (`b=[5,4,7,3]`) | `inconsistent`, ranks `3, 4` | `inconsistent`, `3, 4`, `image=None` | PASS |
| **T08** | Overdetermined 2×2 (all 5 rays) | `unique`, `[3,2,4,0]`, agree | `residual_max=0.0`, `agree=True` | PASS |
| **T09** | 3×3 reference cross (9 rays) | `det=-8`, `rank=9`, cross image | `det=-8.0`, `rank=9`, `max_diff=2.66e-15` | PASS |
| **T10** | Invalid inputs | Meaningful `ValueError` | Descriptive `ValueError`, no crashes | PASS |
| **T11** | Out-of-range algebraic solution | `[0.5,-0.5,2.5,-0.5]`, rejected | `status='out_of_range'`, `image=None` | PASS |

---

## 7. Team Responsibilities

| Member | Primary Programming Contributions | Defense Focus |
| :--- | :--- | :--- |
| **Alibek** | `matrix_multiply`, `determinant`, ray presets & virtual scanner (`imaging/scanner.py`); tests T01, T03 | Explain `A x = b`, ray geometry, determinant & singularity |
| **Batyr** | `gaussian_solve`, `matrix_rank`, independent-row selection & rank classification; tests T02, T05–T07 | Explain partial pivoting, rank diagnostics & missing-data ambiguity |
| **Batyrlan** | `matrix_inverse`, reconstruction pipeline, console menu (`main.py`), validation & visualization; tests T04, T08–T11 | Explain Gauss–Jordan inversion, residuals, method comparison & live demo |
