"""
PitchIQ Experimental Pitch Homography & Metric Geometry Utility (Work Package 7 Foundation)
Computes 2D projective homography from image pixels to real cricket pitch coordinates
(20.12m length x 3.05m width) using 4 pitch corner correspondences.

HONEST SCOPE BOUNDARY:
- Provides camera-to-pitch metric mapping geometry only.
- PitchIQ contains NO automated video ball-detector or broadcast OCR pipeline yet.
"""

import numpy as np
from typing import List, Tuple, Dict, Any

CANONICAL_PITCH_LENGTH_M = 20.12
CANONICAL_PITCH_WIDTH_M = 3.05
HALF_PITCH_WIDTH_M = CANONICAL_PITCH_WIDTH_M / 2.0  # 1.525 m

# Canonical metric rectangle corners: (x across pitch in meters, y down pitch in meters)
CANONICAL_PITCH_CORNERS = [
    (-HALF_PITCH_WIDTH_M, 0.0),                        # Bowler end left corner
    (HALF_PITCH_WIDTH_M, 0.0),                         # Bowler end right corner
    (HALF_PITCH_WIDTH_M, CANONICAL_PITCH_LENGTH_M),    # Batter end right corner
    (-HALF_PITCH_WIDTH_M, CANONICAL_PITCH_LENGTH_M),   # Batter end left corner
]


def compute_pitch_homography(
    image_corners: List[Tuple[float, float]],
    world_corners: List[Tuple[float, float]] = CANONICAL_PITCH_CORNERS,
) -> np.ndarray:
    """
    Computes 3x3 planar homography H via Direct Linear Transform (DLT)
    mapping pixel coordinates (u, v) to metric pitch plane (x, y) in meters.
    """
    if len(image_corners) != 4 or len(world_corners) != 4:
        raise ValueError("Exactly 4 corner correspondences are required for planar homography.")

    A = []
    for (u, v), (x, y) in zip(image_corners, world_corners):
        A.append([-u, -v, -1.0, 0.0, 0.0, 0.0, x * u, x * v, x])
        A.append([0.0, 0.0, 0.0, -u, -v, -1.0, y * u, y * v, y])

    A_mat = np.array(A, dtype=np.float64)
    _, _, vt = np.linalg.svd(A_mat)
    H = vt[-1].reshape(3, 3)
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H


def project_pixel_to_pitch(H: np.ndarray, pixel_u: float, pixel_v: float) -> Dict[str, Any]:
    """Projects a pixel point (u, v) to metric pitch coordinates (x_m, y_m) with classification."""
    vec = H @ np.array([pixel_u, pixel_v, 1.0], dtype=np.float64)
    if abs(vec[2]) < 1e-12:
        raise ValueError("Degenerate homography projection at infinity.")
    x_m = float(vec[0] / vec[2])
    y_m = float(vec[1] / vec[2])

    dist_from_stumps = CANONICAL_PITCH_LENGTH_M - y_m
    if dist_from_stumps <= 2.2:
        length_class = "Yorker"
    elif dist_from_stumps <= 4.2:
        length_class = "Full"
    elif dist_from_stumps <= 7.0:
        length_class = "Good Length"
    elif dist_from_stumps <= 9.5:
        length_class = "Back of Length"
    else:
        length_class = "Short"

    if x_m < -0.15:
        line_class = "Outside Off"
    elif x_m <= 0.15:
        line_class = "At Stumps"
    else:
        line_class = "Down Leg"

    return {
        "status": "EXPERIMENTAL_GEOMETRY_ONLY",
        "x_m": round(x_m, 3),
        "y_m": round(y_m, 3),
        "length_class": length_class,
        "line_class": line_class,
    }
