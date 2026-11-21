"""How much of the net the goalie's body covers, as seen from the puck."""

from typing import Final

import numpy as np
import numpy.typing as npt

from .core.config import Settings
from .events import GOAL_LINE_X_FT, NET_HALF_WIDTH_FT, NET_HEIGHT_FT
from .loader import JOINTS, JointName

_Array = npt.NDArray[np.float64]

# Body without equipment, rough adult sizes. Limbs and head are capsules: the segment
# between two joints thickened by a radius (ft); the same joint twice is a sphere.
CAPSULES: Final[tuple[tuple[JointName, JointName, float], ...]] = (
    ("LEFT_EAR", "RIGHT_EAR", 0.22),  # head
    ("LEFT_SHOULDER", "LEFT_ELBOW", 0.15),  # upper arms
    ("RIGHT_SHOULDER", "RIGHT_ELBOW", 0.15),
    ("LEFT_ELBOW", "LEFT_WRIST", 0.12),  # forearms
    ("RIGHT_ELBOW", "RIGHT_WRIST", 0.12),
    ("LEFT_WRIST", "LEFT_WRIST", 0.16),  # hands
    ("RIGHT_WRIST", "RIGHT_WRIST", 0.16),
    ("LEFT_HIP", "LEFT_KNEE", 0.28),  # thighs
    ("RIGHT_HIP", "RIGHT_KNEE", 0.28),
    ("LEFT_KNEE", "LEFT_ANKLE", 0.18),  # shins
    ("RIGHT_KNEE", "RIGHT_ANKLE", 0.18),
    ("LEFT_ANKLE", "LEFT_ANKLE", 0.20),  # feet
    ("RIGHT_ANKLE", "RIGHT_ANKLE", 0.20),
)
# Torso: one solid slab spanned by these corners, thickened by half a chest depth.
TORSO: Final[tuple[JointName, JointName, JointName, JointName]] = (
    "LEFT_SHOULDER",
    "RIGHT_SHOULDER",
    "RIGHT_HIP",
    "LEFT_HIP",
)
TORSO_RADIUS_FT: Final = 0.30

# 1 in cells over the net mouth, on the goal line.
CELL_FT: Final = 1 / 12
GRID_Y_FT: Final = np.arange(
    -NET_HALF_WIDTH_FT + CELL_FT / 2, NET_HALF_WIDTH_FT, CELL_FT
)
GRID_Z_FT: Final = np.arange(CELL_FT / 2, NET_HEIGHT_FT, CELL_FT)
_GRID_Y, _GRID_Z = np.meshgrid(GRID_Y_FT, GRID_Z_FT)
_CELLS = np.column_stack([
    np.full(_GRID_Y.size, GOAL_LINE_X_FT),
    _GRID_Y.ravel(),
    _GRID_Z.ravel(),
])


def open_mask(puck: _Array, joints: _Array, settings: Settings) -> _Array:
    """Probability that each net cell is open, as seen from the puck.

    A cell is covered when the line from the puck to its centre passes through the
    body. Edges are blurred by the joint tracking error: P(covered) = normal CDF of
    depth / sigma, where depth is how far inside the body the line passes (negative
    outside).

    Args:
        puck: Puck position (x, y, z) in feet.
        joints: Goalie joints in feet, shape (joints, 3), ordered as `JOINTS`. NaN
            joints are left out of the body.
        settings: Application settings; uses the tracking error.

    Returns:
        P(open) per cell, shape (len(GRID_Z_FT), len(GRID_Y_FT)): rows go up from
        the ice, columns run from y = -3 to +3 ft.

    Raises:
        ValueError: If the puck position is not finite.
    """
    if not np.isfinite(puck).all():
        raise ValueError(f"puck position must be finite, got {puck}")
    centres, radii = _spheres(joints)
    c = centres - puck  # spheres relative to the puck
    d = _CELLS - puck  # lines from the puck to each cell
    dd = (d * d).sum(axis=1)
    cd = c @ d.T  # (spheres, cells)
    t = np.clip(cd / dd, 0, 1)  # closest point along each line
    # Squared sphere-to-line distance from (spheres, cells) tables, no 3D arrays.
    dist2 = (c * c).sum(axis=1)[:, None] - 2 * t * cd + t**2 * dd
    depth = (radii[:, None] - np.sqrt(np.maximum(dist2, 0))).max(
        axis=0, initial=-np.inf
    )
    covered = _normal_cdf(depth / settings.coverage_sigma_ft)
    return (1 - covered).reshape(_GRID_Y.shape)


def pct_covered(puck: _Array, joints: _Array, settings: Settings) -> float:
    """Percentage of the net the goalie covers, as the shooter sees it from the puck.

    Each cell counts by its solid angle from the puck, so parts of the net that are
    far away or seen at a slant count less.

    Args:
        puck: Puck position (x, y, z) in feet.
        joints: Goalie joints in feet, shape (joints, 3), ordered as `JOINTS`.
        settings: Application settings; uses the tracking error.

    Returns:
        Covered share of the net, 0 to 100.

    Raises:
        ValueError: If the puck position is not finite.
    """
    covered = 1 - open_mask(puck, joints, settings).ravel()
    d = _CELLS - puck
    weight = np.abs(d[:, 0]) / np.linalg.norm(d, axis=1) ** 3
    return float(100 * (weight * covered).sum() / weight.sum())


def _spheres(joints: _Array) -> tuple[_Array, _Array]:
    """Spheres filling the body: chains along each capsule, a sheet across the torso.

    Spheres sit half a radius apart, close enough that their union matches the
    capsule to within a tenth of its radius. Spheres at NaN joints are dropped.
    """
    centres: list[_Array] = []
    radii: list[_Array] = []
    for a, b, r in CAPSULES:
        pa, pb = joints[JOINTS.index(a)], joints[JOINTS.index(b)]
        t = np.linspace(0, 1, _steps(pb - pa, r))[:, None]
        centres.append(pa + t * (pb - pa))
        radii.append(np.full(len(t), r))

    ls, rs, rh, lh = (joints[JOINTS.index(j)] for j in TORSO)
    across = np.linspace(0, 1, _steps(rs - ls, TORSO_RADIUS_FT))
    down = np.linspace(0, 1, _steps(lh - ls, TORSO_RADIUS_FT))
    u, v = (g.ravel()[:, None] for g in np.meshgrid(across, down))
    top, bottom = ls + u * (rs - ls), lh + u * (rh - lh)
    centres.append(top + v * (bottom - top))
    radii.append(np.full(len(u), TORSO_RADIUS_FT))

    all_centres, all_radii = np.vstack(centres), np.concatenate(radii)
    keep = np.isfinite(all_centres).all(axis=1)
    return all_centres[keep], all_radii[keep]


def _steps(span: _Array, radius: float) -> int:
    """Spheres needed along a span, half a radius apart (1 if the span is NaN)."""
    length = float(np.nan_to_num(np.linalg.norm(span)))
    return int(np.ceil(length / (radius / 2))) + 1


def _normal_cdf(z: _Array) -> _Array:
    """Standard normal CDF, vectorised (tanh approximation, error < 0.001)."""
    return 0.5 * (1 + np.tanh(0.7978845608 * (z + 0.044715 * z**3)))
