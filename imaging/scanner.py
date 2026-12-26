"""Virtual line-ray scanner, ray presets, and image/measurement validation."""

from __future__ import annotations

from typing import Sequence

from algorithms.matrix_operations import (
    matrix_vector_multiply,
    validate_matrix,
    validate_number,
    validate_vector,
)

SUPPORTED_SIZES: tuple[int] = (2, 3)
PIXEL_MIN: float = 0.0
PIXEL_MAX: float = 9.0

# 0-based row-major pixel indices for each supported grid size
RAY_DEFINITIONS: dict[int, dict[str, dict[str, object]]] = {
    2: {
        "R1": {"description": "Top row (0, 1)", "indices": (0, 1)},
        "R2": {"description": "Bottom row (2, 3)", "indices": (2, 3)},
        "C1": {"description": "Left column (0, 2)", "indices": (0, 2)},
        "C2": {"description": "Right column (1, 3)", "indices": (1, 3)},
        "D1": {"description": "Main diagonal (0, 3)", "indices": (0, 3)},
        "D2": {"description": "Anti-diagonal (1, 2)", "indices": (1, 2)},
    },
    3: {
        "R1": {"description": "Top row (0, 1, 2)", "indices": (0, 1, 2)},
        "R2": {"description": "Middle row (3, 4, 5)", "indices": (3, 4, 5)},
        "R3": {"description": "Bottom row (6, 7, 8)", "indices": (6, 7, 8)},
        "C1": {"description": "Left column (0, 3, 6)", "indices": (0, 3, 6)},
        "C2": {"description": "Middle column (1, 4, 7)", "indices": (1, 4, 7)},
        "C3": {"description": "Right column (2, 5, 8)", "indices": (2, 5, 8)},
        "D1": {"description": "Upper-left skew diagonal (1, 3)", "indices": (1, 3)},
        "D2": {"description": "Upper-right skew diagonal (1, 5)", "indices": (1, 5)},
        "D3": {"description": "Lower-left skew diagonal (3, 7)", "indices": (3, 7)},
        "D4": {"description": "Main diagonal (0, 4, 8)", "indices": (0, 4, 8)},
    },
}

RAY_PRESETS: dict[int, dict[str, tuple[str, ...]]] = {
    2: {
        "incomplete": ("R1", "R2", "C1", "C2"),
        "full": ("R1", "R2", "C1", "D1"),
        "full_with_validation": ("R1", "R2", "C1", "C2", "D1"),
    },
    3: {
        "incomplete": ("R1", "R2", "R3", "C1", "C2", "C3"),
        "full": ("R1", "R2", "R3", "C1", "C2", "D1", "D2", "D3", "D4"),
        "full_with_validation": (
            "R1",
            "R2",
            "R3",
            "C1",
            "C2",
            "D1",
            "D2",
            "D3",
            "D4",
            "C3",
        ),
    },
}

REFERENCE_IMAGES: dict[int, list[list[float]]] = {
    2: [
        [3.0, 2.0],
        [4.0, 0.0],
    ],
    3: [
        [0.0, 9.0, 0.0],
        [9.0, 9.0, 9.0],
        [0.0, 9.0, 0.0],
    ],
}


def validate_size(size: object) -> int:
    """Validate that an image grid size is supported (2 or 3)."""
    if isinstance(size, bool) or not isinstance(size, int):
        raise ValueError(f"Image size must be an integer (2 or 3), got {type(size).__name__}.")
    if size not in SUPPORTED_SIZES:
        raise ValueError(
            f"Unsupported image size {size}. Supported sizes are {SUPPORTED_SIZES}."
        )
    return size


def validate_image(
    image: Sequence[Sequence[float]],
    size: int | None = None,
    pixel_min: float = PIXEL_MIN,
    pixel_max: float = PIXEL_MAX,
) -> list[list[float]]:
    """Validate an N x N grayscale image with pixel intensities in [pixel_min, pixel_max].

    Args:
        image: 2D sequence of pixel intensities.
        size: Optional required dimension N (2 or 3). If omitted, inferred from ``image``.
        pixel_min: Minimum allowed pixel intensity (default 0.0).
        pixel_max: Maximum allowed pixel intensity (default 9.0).

    Returns:
        A deep ``list[list[float]]`` copy of the validated image.

    Raises:
        ValueError: If shape is unsupported, mismatched, non-square, or any pixel
            is non-finite or outside ``[pixel_min, pixel_max]``.
    """
    mat = validate_matrix(image, name="image", require_square=True)
    n = len(mat)
    if size is not None:
        expected = validate_size(size)
        if n != expected:
            raise ValueError(f"Expected a {expected}x{expected} image, got {n}x{n}.")
    else:
        validate_size(n)

    for r in range(n):
        for c in range(n):
            val = mat[r][c]
            if val < pixel_min or val > pixel_max:
                raise ValueError(
                    f"Pixel image[{r}][{c}] = {val} is out of allowed range "
                    f"[{pixel_min:g}, {pixel_max:g}]."
                )
    return mat


def flatten_image(image: Sequence[Sequence[float]], size: int | None = None) -> list[float]:
    """Flatten an N x N image in row-major order into a vector of length N^2."""
    validated = validate_image(image, size=size)
    return [pixel for row in validated for pixel in row]


def unflatten_image(vector: Sequence[float], size: int) -> list[list[float]]:
    """Reshape a row-major vector of length ``size * size`` into a ``size x size`` matrix."""
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ValueError("size must be a positive integer.")
    vec = validate_vector(vector, name="vector", expected_length=size * size)
    return [vec[r * size : (r + 1) * size] for r in range(size)]


def get_preset_rays(size: int, preset_name: str) -> list[str]:
    """Return a copy of the ray ID list for a named preset."""
    n = validate_size(size)
    presets = RAY_PRESETS[n]
    if preset_name not in presets:
        available = ", ".join(presets.keys())
        raise ValueError(
            f"Unknown preset '{preset_name}' for {n}x{n} images. Available: {available}."
        )
    return list(presets[preset_name])


def build_scan_matrix(size: int, ray_ids: Sequence[str]) -> list[list[float]]:
    """Build the binary measurement matrix ``A`` for the given grid size and rays.

    Each row corresponds to one ray in ``ray_ids`` and contains ``1.0`` at the
    row-major pixel indices crossed by that ray and ``0.0`` elsewhere.

    Args:
        size: Grid dimension (2 or 3).
        ray_ids: Nonempty sequence of ray identifiers defined for ``size``.

    Returns:
        ``m x (size^2)`` scan matrix ``A``.

    Raises:
        ValueError: If ``size`` is unsupported, ``ray_ids`` is empty, or any
            ray ID is unknown.
    """
    n = validate_size(size)
    if not isinstance(ray_ids, (list, tuple)) or len(ray_ids) == 0:
        raise ValueError("ray_ids must be a nonempty sequence of ray identifiers")

    catalog = RAY_DEFINITIONS[n]
    unknowns = n * n
    matrix: list[list[float]] = []

    for ray_id in ray_ids:
        if not isinstance(ray_id, str) or ray_id not in catalog:
            valid = ", ".join(catalog.keys())
            raise ValueError(
                f"Unknown ray ID '{ray_id}' for {n}x{n} scanner. Valid rays: {valid}."
            )
        row = [0.0] * unknowns
        indices = catalog[ray_id]["indices"]
        assert isinstance(indices, tuple)
        for idx in indices:
            row[idx] = 1.0
        matrix.append(row)

    return matrix


def scan(image: Sequence[Sequence[float]], A: Sequence[Sequence[float]]) -> list[float]:
    """Simulate virtual scanner measurements ``b = A * x`` from a hidden image.

    Args:
        image: Valid ``N x N`` image with intensities in ``[0, 9]``.
        A: Scan matrix with ``N^2`` columns.

    Returns:
        Measurement vector ``b`` of length ``len(A)``.

    Raises:
        ValueError: If ``image`` or ``A`` is invalid or dimensions do not match.
    """
    validated_image = validate_image(image)
    mat_a = validate_matrix(A, name="A")
    x = [pixel for row in validated_image for pixel in row]
    if len(mat_a[0]) != len(x):
        raise ValueError(
            f"Scan matrix column count ({len(mat_a[0])}) does not match "
            f"flattened image length ({len(x)})."
        )
    return matrix_vector_multiply(mat_a, x)


def validate_measurements(
    measurements: Sequence[float],
    A: Sequence[Sequence[float]],
    pixel_min: float = PIXEL_MIN,
    pixel_max: float = PIXEL_MAX,
) -> list[float]:
    """Validate manually entered ray measurements against scan matrix ``A``.

    Checks that there is exactly one finite measurement per row of ``A``, and
    that for each ray crossing ``L`` pixels the sum lies in ``[L*min, L*max]``.

    Args:
        measurements: Entered measurement vector ``b``.
        A: Scan matrix of shape ``m x n`` with non-negative weights.
        pixel_min: Minimum allowed pixel intensity (default 0.0).
        pixel_max: Maximum allowed pixel intensity (default 9.0).

    Returns:
        Fresh validated ``list[float]`` copy of ``measurements``.

    Raises:
        ValueError: If measurement count mismatches ``len(A)`` or any value is
            non-finite or outside the physically feasible ray-sum bounds.
    """
    mat_a = validate_matrix(A, name="A")
    vec_b = validate_vector(measurements, name="measurements", expected_length=len(mat_a))

    for idx, (row, value) in enumerate(zip(mat_a, vec_b)):
        ray_weight_sum = sum(row)
        low = validate_number(pixel_min * ray_weight_sum, name="low")
        high = validate_number(pixel_max * ray_weight_sum, name="high")
        if value < low or value > high:
            raise ValueError(
                f"Measurement #{idx + 1} ({value:g}) is outside the valid ray sum "
                f"range [{low:g}, {high:g}] for a ray crossing {ray_weight_sum:g} pixels."
            )
    return vec_b
