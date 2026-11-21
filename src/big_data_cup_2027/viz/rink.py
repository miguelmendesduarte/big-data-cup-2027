"""Rink geometry of the attacking zone, in rink coordinates (feet, NHL rulebook)."""

import numpy as np
import numpy.typing as npt

BLUE_LINE_X = 25.0
GOAL_LINE_X = 89.0
END_BOARDS_X = 100.0
HALF_WIDTH = 42.5
CORNER_RADIUS = 28.0

NET_HALF_WIDTH = 3.0
NET_HEIGHT = 4.0
NET_BASE_DEPTH = 40 / 12
NET_TOP_DEPTH = 22 / 12
NET_MESH_SPACING = 0.5  # drawn netting grid, not the real mesh size

CREASE_RADIUS = 6.0
CREASE_HALF_WIDTH = 4.0

CREASE_NOTCH_X = 4.0  # distance from the goal line
CREASE_NOTCH_LENGTH = 5 / 12

TRAPEZOID_HALF_WIDTH_GOAL_LINE = 11.0
TRAPEZOID_HALF_WIDTH_BOARDS = 14.0

FACEOFF_X = 69.0
FACEOFF_Y = 22.0
FACEOFF_RADIUS = 15.0
FACEOFF_SPOT_RADIUS = 1.0
HASH_MARK_LENGTH = 2.0
HASH_MARK_HALF_GAP = 67 / 24  # marks 5 ft 7 in apart
L_MARK_X = (2.0, 6.0)  # along the boards, from the spot centre
L_MARK_Y = (0.75, 3.75)  # across the rink, from the spot centre

_ARC_POINTS = 48


def boards() -> npt.NDArray[np.float64]:
    """Return the boards of the attacking zone, from blue line to blue line.

    Returns:
        Points (x, y) in feet, shape (points, 2).
    """
    corner_x = END_BOARDS_X - CORNER_RADIUS
    corner_y = HALF_WIDTH - CORNER_RADIUS
    bottom = _arc(corner_x, -corner_y, CORNER_RADIUS, -np.pi / 2, 0.0)
    top = _arc(corner_x, corner_y, CORNER_RADIUS, 0.0, np.pi / 2)
    return np.vstack([
        [BLUE_LINE_X, -HALF_WIDTH],
        bottom,
        top,
        [BLUE_LINE_X, HALF_WIDTH],
    ])


def goal_line_half_length() -> float:
    """Return how far the goal line runs either side of centre, to the boards.

    Returns:
        Half-length in feet.
    """
    corner_x = END_BOARDS_X - CORNER_RADIUS
    corner_y = HALF_WIDTH - CORNER_RADIUS
    return corner_y + float(np.sqrt(CORNER_RADIUS**2 - (GOAL_LINE_X - corner_x) ** 2))


def crease() -> npt.NDArray[np.float64]:
    """Return the goal crease outline, closed on the goal line.

    Returns:
        Points (x, y) in feet, shape (points, 2).
    """
    half_angle = float(np.arcsin(CREASE_HALF_WIDTH / CREASE_RADIUS))
    arc = _arc(GOAL_LINE_X, 0.0, CREASE_RADIUS, np.pi + half_angle, np.pi - half_angle)
    return np.vstack([
        [GOAL_LINE_X, -CREASE_HALF_WIDTH],
        arc,
        [GOAL_LINE_X, CREASE_HALF_WIDTH],
    ])


def red_markings() -> npt.NDArray[np.float64]:
    """Return the thin red lines of the zone, separated by NaN rows.

    Goal line, trapezoid, crease notches, and both faceoff circles with their
    hash marks and L marks.

    Returns:
        Points (x, y) in feet, shape (points, 2).
    """
    half = goal_line_half_length()
    lines = [np.array([[GOAL_LINE_X, -half], [GOAL_LINE_X, half]])]
    for side in (-1, 1):
        lines.append(
            np.array([
                [GOAL_LINE_X, side * TRAPEZOID_HALF_WIDTH_GOAL_LINE],
                [END_BOARDS_X, side * TRAPEZOID_HALF_WIDTH_BOARDS],
            ])
        )
        notch_x = GOAL_LINE_X - CREASE_NOTCH_X
        lines.append(
            np.array([
                [notch_x, side * CREASE_HALF_WIDTH],
                [notch_x, side * (CREASE_HALF_WIDTH - CREASE_NOTCH_LENGTH)],
            ])
        )
    for cy in (-FACEOFF_Y, FACEOFF_Y):
        lines.append(_arc(FACEOFF_X, cy, FACEOFF_RADIUS, 0.0, 2 * np.pi))
        lines.extend(_hash_marks(cy))
        lines.extend(_l_marks(cy))
    return _join(lines)


def faceoff_spots() -> npt.NDArray[np.float64]:
    """Return both end-zone faceoff spots as outlines, separated by NaN rows.

    Returns:
        Points (x, y) in feet, shape (points, 2).
    """
    return _join([
        _arc(FACEOFF_X, cy, FACEOFF_SPOT_RADIUS, 0.0, 2 * np.pi)
        for cy in (-FACEOFF_Y, FACEOFF_Y)
    ])


def net_frame() -> npt.NDArray[np.float64]:
    """Return the posts and crossbar.

    Returns:
        Points (x, y, z) in feet, shape (points, 3).
    """
    return np.array([
        [GOAL_LINE_X, -NET_HALF_WIDTH, 0.0],
        [GOAL_LINE_X, -NET_HALF_WIDTH, NET_HEIGHT],
        [GOAL_LINE_X, NET_HALF_WIDTH, NET_HEIGHT],
        [GOAL_LINE_X, NET_HALF_WIDTH, 0.0],
    ])


def net_base() -> npt.NDArray[np.float64]:
    """Return the net's base on the ice, curving back from post to post.

    Returns:
        Points (x, y) in feet, shape (points, 2).
    """
    return _net_curve(NET_BASE_DEPTH, 0.0)[:, :2]


def net_shell() -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """Return the netting as a triangle mesh: the curved wall and the top.

    Returns:
        Vertices (x, y, z) in feet, shape (vertices, 3), and triangles as
        vertex indices, shape (triangles, 3).
    """
    base = _net_curve(NET_BASE_DEPTH, 0.0)
    top = _net_curve(NET_TOP_DEPTH, NET_HEIGHT)
    n = len(base)
    k = np.arange(n - 1)
    # Wall: a strip of quads between base and top. Top: a fan from one post.
    wall = np.vstack([
        np.column_stack([k, k + 1, n + k]),
        np.column_stack([k + 1, n + k + 1, n + k]),
    ])
    j = np.arange(1, n - 1)
    roof = np.column_stack([np.full_like(j, n), n + j, n + j + 1])
    return np.vstack([base, top]), np.vstack([wall, roof])


def net_mesh() -> npt.NDArray[np.float64]:
    """Return the netting's grid lines, separated by NaN rows.

    Returns:
        Points (x, y, z) in feet, shape (points, 3).
    """
    step = NET_MESH_SPACING
    lines: list[npt.NDArray[np.float64]] = []

    # Wall: horizontal rings, then vertical strands from base to top.
    for z in np.arange(step, NET_HEIGHT, step):
        depth = NET_BASE_DEPTH + (NET_TOP_DEPTH - NET_BASE_DEPTH) * z / NET_HEIGHT
        lines.append(_net_curve(depth, z))
    base = _net_curve(NET_BASE_DEPTH, 0.0)
    wall_length = float(np.sum(np.linalg.norm(np.diff(base, axis=0), axis=1)))
    strands = max(int(wall_length / step), 1)
    for phi in np.linspace(-np.pi / 2, np.pi / 2, strands + 1)[1:-1]:
        lines.append(
            np.array([
                _net_point(NET_BASE_DEPTH, 0.0, phi),
                _net_point(NET_TOP_DEPTH, NET_HEIGHT, phi),
            ])
        )

    # Top: strands back from the crossbar, then across.
    for y in np.arange(-NET_HALF_WIDTH + step, NET_HALF_WIDTH, step):
        back = NET_TOP_DEPTH * np.sqrt(1 - (y / NET_HALF_WIDTH) ** 2)
        lines.append(
            np.array([
                [GOAL_LINE_X, y, NET_HEIGHT],
                [GOAL_LINE_X + back, y, NET_HEIGHT],
            ])
        )
    for dx in np.arange(step, NET_TOP_DEPTH, step):
        half = NET_HALF_WIDTH * np.sqrt(1 - (dx / NET_TOP_DEPTH) ** 2)
        lines.append(
            np.array([
                [GOAL_LINE_X + dx, -half, NET_HEIGHT],
                [GOAL_LINE_X + dx, half, NET_HEIGHT],
            ])
        )

    return _join(lines)


def _net_curve(depth: float, z: float) -> npt.NDArray[np.float64]:
    """Half-ellipse from post to post, `depth` behind the goal line at centre."""
    phi = np.linspace(-np.pi / 2, np.pi / 2, _ARC_POINTS)
    return np.array([_net_point(depth, z, p) for p in phi])


def _net_point(depth: float, z: float, phi: float) -> list[float]:
    """Point on the half-ellipse at angle phi, from -pi/2 (one post) to pi/2."""
    return [
        GOAL_LINE_X + depth * float(np.cos(phi)),
        NET_HALF_WIDTH * float(np.sin(phi)),
        z,
    ]


def _arc(
    cx: float, cy: float, radius: float, start: float, end: float
) -> npt.NDArray[np.float64]:
    """Points along a circular arc, angles in radians from +x."""
    theta = np.linspace(start, end, _ARC_POINTS)
    return np.column_stack([cx + radius * np.cos(theta), cy + radius * np.sin(theta)])


def _hash_marks(cy: float) -> list[npt.NDArray[np.float64]]:
    """Pairs of marks running outward from the top and bottom of a circle."""
    marks = []
    for side in (-1, 1):
        for dx in (-HASH_MARK_HALF_GAP, HASH_MARK_HALF_GAP):
            y0 = cy + side * np.sqrt(FACEOFF_RADIUS**2 - dx**2)
            marks.append(
                np.array([
                    [FACEOFF_X + dx, y0],
                    [FACEOFF_X + dx, y0 + side * HASH_MARK_LENGTH],
                ])
            )
    return marks


def _l_marks(cy: float) -> list[npt.NDArray[np.float64]]:
    """Four L shapes around a faceoff spot, one per quadrant."""
    (x_in, x_out), (y_in, y_out) = L_MARK_X, L_MARK_Y
    return [
        np.array([
            [FACEOFF_X + sx * x_out, cy + sy * y_in],
            [FACEOFF_X + sx * x_in, cy + sy * y_in],
            [FACEOFF_X + sx * x_in, cy + sy * y_out],
        ])
        for sx in (-1, 1)
        for sy in (-1, 1)
    ]


def _join(lines: list[npt.NDArray[np.float64]]) -> npt.NDArray[np.float64]:
    """Stack polylines into one, with a NaN row after each."""
    breaks = np.full((1, lines[0].shape[1]), np.nan)
    return np.vstack([np.vstack([line, breaks]) for line in lines])
