"""Static figures for the report, drawn in the play viewer's style."""

from typing import Any, Final

import numpy as np
import numpy.typing as npt
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, to_rgb
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath

from ..analysis import _open_at
from ..cleaning import CleanShot, clean_shots
from ..core.config import Settings
from ..coverage import CELL_FT, GRID_Y_FT, GRID_Z_FT, open_mask, pct_covered
from ..loader import JOINTS
from ..net_given_away import NetGivenAway, ShotScore, score_shots
from ..reliability import _CLEAR_SCORE_PTS
from . import rink
from .animation import (
    _BLUE_LINE,
    _BOARDS,
    _BONES,
    _CREASE,
    _GOALIE,
    _ICE,
    _INK,
    _INK_SECONDARY,
    _NET_MESH,
    _RED,
    _TORSO,
    _bone_segments,
    _densify,
)

_Array = npt.NDArray[np.float64]

_FONT: Final = ["Ubuntu", "DejaVu Sans"]
_BOLD: Final = FontProperties(family=_FONT, weight="bold")
_DPI: Final = 200
_OPEN: Final = "#f28e2b"  # open net, and the puck's path to it
_OPEN_TEXT: Final = "#c96a10"  # darker, so it reads on white
_COVERED: Final = "#fdeedd"
_FRAME: Final = "#c4cad1"
_OPEN_SCALE: Final = ["#fff3e0", "#fdd3a0", "#f79a45", "#dd650f", "#9c3a04"]
_STANDS: Final = "#e6e9ec"  # behind the boards
_KICK_PLATE: Final = "#e3c14b"
_BOARDS_HEIGHT_FT: Final = 3.5
_BONE_FT: Final = 0.24  # drawn limb thickness and head size, not measured
_HEAD_FT: Final = 0.8
_NEAR_FT: Final = 1.0  # nothing closer to the camera than this is drawn


class _Scene:
    """Axes showing the rink in perspective, from `eye` looking at `target`."""

    def __init__(
        self,
        ax: Axes,
        eye: _Array,
        target: _Array,
        half_width: float,
        centre: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        self.ax = ax
        self._eye = eye
        self._forward = (target - eye) / np.linalg.norm(target - eye)
        right = np.cross(self._forward, [0.0, 0.0, 1.0])
        self._right = right / np.linalg.norm(right)
        self._up = np.cross(self._right, self._forward)

        fig_w, fig_h = ax.get_figure(root=True).get_size_inches()  # type: ignore[union-attr]
        box = ax.get_position()
        half_height = half_width * (box.height * fig_h) / (box.width * fig_w)
        ax.set_xlim(centre[0] - half_width, centre[0] + half_width)
        ax.set_ylim(centre[1] - half_height, centre[1] + half_height)
        self._points_per_unit = box.width * fig_w * 72 / (2 * half_width)

    def depth(self, points: _Array) -> _Array:
        """Distance in front of the camera, in ft."""
        depth: _Array = (points - self._eye) @ self._forward
        return depth

    def project(self, points: _Array) -> _Array:
        """Image position of rink points, shape (points, 2); NaN if too close."""
        depth = self.depth(points)
        depth = np.where(depth > _NEAR_FT, depth, np.nan)
        offset = points - self._eye
        return np.column_stack([
            offset @ self._right / depth,
            offset @ self._up / depth,
        ])

    def width(self, feet: float, at: _Array) -> float:
        """Line width, in points, of something `feet` thick around `at`."""
        return float(feet / np.nanmean(self.depth(at)) * self._points_per_unit)

    def line(self, points: _Array, **style: Any) -> None:
        """Draw a line through rink points, broken at NaN rows."""
        x, y = self.project(points).T
        self.ax.plot(x, y, solid_capstyle="round", solid_joinstyle="round", **style)

    def fill(self, polygon: _Array, **style: Any) -> None:
        """Fill a polygon of rink points, cut where it passes the camera."""
        depth = self.depth(polygon) - 1.01 * _NEAR_FT
        kept = []
        for i, j in enumerate(np.roll(np.arange(len(polygon)), -1)):
            if depth[i] > 0:
                kept.append(polygon[i])
            if (depth[i] > 0) != (depth[j] > 0):
                share = depth[i] / (depth[i] - depth[j])
                kept.append(polygon[i] + share * (polygon[j] - polygon[i]))
        x, y = self.project(np.array(kept)).T
        self.ax.fill(x, y, **style)


def play_figure(clean: CleanShot) -> Figure:
    """Draw one play at release, from behind the puck and from above.

    The goalie is drawn as in the play viewer: tracked joints connected by lines.
    The puck is drawn larger than life so it can be seen.

    Args:
        clean: Cleaned shot with its events.

    Returns:
        The figure.
    """
    puck, joints = _at_release(clean)

    fig = Figure(figsize=(11, 5.6), dpi=_DPI, facecolor="white")
    _titles(
        fig,
        "One shooter, one goalie",
        f"Shot {_number(clean)} at release, seen from behind the puck and from above",
    )
    _play_view(fig.add_axes((0.02, 0.03, 0.60, 0.80)), puck, joints)
    _overhead_view(fig.add_axes((0.635, 0.03, 0.345, 0.80)), puck, joints)
    return fig


def setups_figure(first: CleanShot, second: CleanShot, settings: Settings) -> Figure:
    """Draw the net as the puck sees it at release, for two shots side by side.

    Each net cell is coloured by its probability of being open, the same values the
    score uses. Both nets are drawn at the same height, whatever the distance.

    Args:
        first: Cleaned shot for the left panel.
        second: Cleaned shot for the right panel.
        settings: Application settings; uses the coverage tracking error.

    Returns:
        The figure.
    """
    fig = Figure(figsize=(11, 6), dpi=_DPI, facecolor="white")
    _titles(
        fig,
        "Nearly the same spot, two different setups",
        "The net as the puck sees it at release. Orange is open net",
    )
    for clean, left in ((first, 0.02), (second, 0.515)):
        puck, joints = _at_release(clean)
        ax = fig.add_axes((left, 0.03, 0.465, 0.795))
        _net_view(ax, puck, joints, settings)
        label: dict[str, Any] = {
            "transform": ax.transAxes,
            "family": _FONT,
            "weight": "bold",
            "va": "top",
        }
        open_pct = 100 - pct_covered(puck, joints, settings)
        ax.text(
            0.035,
            0.955,
            f"{open_pct:.0f}% open",
            fontsize=19,
            color=_OPEN_TEXT,
            **label,
        )
        ax.text(
            0.965,
            0.945,
            f"Shot {_number(clean)}",
            fontsize=13,
            color=_INK,
            ha="right",
            **label,
        )
    return fig


def spots_figure(cleaned: list[CleanShot], scored: NetGivenAway) -> Figure:
    """Map every scored shot's release point, coloured by its open net.

    The net is at the top, so left and right are as the shooter sees them.

    Args:
        cleaned: Cleaned shots with their events; must include every scored shot.
        scored: Scores from `score_shots`.

    Returns:
        The figure.
    """
    release = {c.shot.metadata.shot_number: c.events.release_xyz for c in cleaned}
    spots = {
        s.shot_number: (-release[s.shot_number][1], release[s.shot_number][0])
        for s in scored.shots
    }
    open_pct = {s.shot_number: s.open_pct for s in scored.shots}

    fig = Figure(figsize=(11, 6.6), dpi=_DPI, facecolor="white")
    _titles(
        fig,
        "The farther out, the more net is open",
        "One dot per shot, placed where it was released. Darker means more open net",
    )
    ax = fig.add_axes((0.02, 0.03, 0.80, 0.80))
    _bare(ax, "white")
    ax.fill(*_net_on_top(rink.boards()), fc=_ICE, ec=_BOARDS, lw=1.6)
    ax.plot(*_net_on_top(rink.red_markings()), color=_RED, lw=0.9, alpha=0.35)
    ax.fill(*_net_on_top(rink.crease()), fc=_CREASE, ec=_RED, lw=0.9)
    ax.fill(*_net_on_top(rink.net_base()), fc="white", ec=_RED, lw=1.6, zorder=2)

    levels = np.arange(30, 66, 5)
    scale = LinearSegmentedColormap.from_list("open", _OPEN_SCALE)
    norm = BoundaryNorm(levels, scale.N)
    order = sorted(spots, key=lambda n: spots[n][1])
    ax.scatter(
        [spots[n][0] for n in order],
        [spots[n][1] for n in order],
        c=[open_pct[n] for n in order],
        cmap=scale,
        norm=norm,
        s=170,
        ec=_INK,
        lw=0.9,
        zorder=3,
    )
    labels = {"S0012": (28.0, 80.3), "S0015": (22.5, 85.6), "S0041": (23.0, 52.5)}
    for name, (across, up) in labels.items():
        ax.annotate(
            "",
            spots[name],
            (across - 0.6, up),
            arrowprops={"arrowstyle": "-", "color": _INK, "shrinkA": 0, "shrinkB": 6.5},
            zorder=4,
        )
        label: dict[str, Any] = {
            "va": "center",
            "family": _FONT,
            "bbox": {"fc": _ICE, "ec": "none", "pad": 1.0},
            "zorder": 5,
        }
        ax.text(across, up, f"Shot {int(name[1:])}", fontsize=11, color=_INK, **label)
        ax.text(
            across + 6.3,
            up,
            f"{open_pct[name]:.0f}%",
            fontsize=14,
            weight="bold",
            color=_OPEN_TEXT,
            **label,
        )
    ax.set_aspect("equal")
    ax.set_xlim(-rink.HALF_WIDTH - 1, rink.HALF_WIDTH + 1)
    ax.set_ylim(47, rink.END_BOARDS_X + 1)

    key = fig.add_axes((0.86, 0.16, 0.018, 0.52))
    bar = fig.colorbar(ScalarMappable(norm, scale), cax=key)
    bar.outline.set_visible(False)
    bar.set_ticks([30, 40, 50, 60, 65], labels=["30%", "40%", "50%", "60%", "65%"])
    bar.minorticks_off()
    key.tick_params(length=0, labelsize=10, labelcolor=_INK_SECONDARY)
    for tick in key.get_yticklabels():
        tick.set_fontfamily(_FONT)
    fig.text(
        0.86, 0.71, "Open net", family=_FONT, fontsize=11, weight="bold", color=_INK
    )
    return fig


def session_figure(
    cleaned: list[CleanShot], scored: NetGivenAway, settings: Settings
) -> Figure:
    """Draw every scored setup from the puck, grouped by label.

    The setups that stand out are drawn large with their scores, furthest from usual
    first; the typical ones are drawn small, most open for their spot first.

    Args:
        cleaned: Cleaned shots with their events; must include every scored shot.
        scored: Scores from `score_shots`.
        settings: Application settings; uses the coverage tracking error.

    Returns:
        The figure.
    """
    shots = {c.shot.metadata.shot_number: c for c in cleaned}
    ranked = sorted(scored.shots, key=lambda s: -s.score_pts)
    gave = [s for s in ranked if s.score_pts >= _CLEAR_SCORE_PTS]
    tight = [s for s in ranked if s.score_pts <= -_CLEAR_SCORE_PTS][::-1]
    typical = [s for s in ranked if abs(s.score_pts) < _CLEAR_SCORE_PTS]

    # Laid out in inches from the top left.
    width, height, margin = 11.0, 8.1, 0.22
    inner = width - 2 * margin
    fig = Figure(figsize=(width, height), dpi=_DPI, facecolor="white")

    def write(x: float, y: float, text: str, size: float, **style: Any) -> None:
        fig.text(x / width, 1 - y / height, text, family=_FONT, fontsize=size, **style)

    def group(
        top: float, members: list[ShotScore], name: str, note: str, per_row: int
    ) -> None:
        large = members is not typical
        line = fig.add_axes((margin / width, 1 - top / height, inner / width, 0))
        line.set_axis_off()
        line.axhline(0, color=_FRAME, lw=0.8, clip_on=False)
        heading = f"{len(members)} {name}"
        write(margin, top + 0.24, heading, 13, weight="bold", color=_INK)
        # The note follows the heading, whose width depends on the font.
        end = TextPath((0, 0), heading, size=13, prop=_BOLD).get_extents().x1 / 72
        write(margin + end + 0.15, top + 0.24, note, 10.5, color=_INK_SECONDARY)

        gap = 0.1 if large else 0.05
        side = (inner - (per_row - 1) * gap) / per_row
        for i, member in enumerate(members):
            row, column = divmod(i, per_row)
            x = margin + column * (side + gap)
            y = top + 0.36 + row * (side + gap)
            box = (
                x / width,
                1 - (y + side) / height,
                side / width,
                side / height,
            )
            puck, joints = _at_release(shots[member.shot_number])
            ax = fig.add_axes(box)
            _net_view(ax, puck, joints, settings, frame_lw=2.4 if large else 1.0)
            if not large:
                ax.spines[:].set_visible(False)
                continue
            score = f"{member.score_pts:+.1f}".replace("-", "\N{MINUS SIGN}")
            color = _OPEN_TEXT if member.score_pts > 0 else _GOALIE
            write(x, y + side + 0.22, score, 13, weight="bold", color=color)
            number = f"Shot {_number(shots[member.shot_number])}"
            write(x + 0.54, y + side + 0.22, number, 10, color=_INK_SECONDARY)

    write(
        margin,
        0.45,
        f"One session, {len(ranked)} setups",
        18,
        weight="bold",
        color=_INK,
    )
    write(
        margin,
        0.77,
        "Every net as the puck saw it at release. Orange is open net, and the score "
        "compares it with the usual from that spot",
        12,
        color=_INK_SECONDARY,
    )
    pts = f"{_CLEAR_SCORE_PTS:.0f} points"
    group(1.06, gave, "gave away net", f"at least {pts} more open than usual", 7)
    group(3.31, typical, "typical", f"within {pts} of usual", 18)
    group(5.76, tight, "tight", f"at least {pts} less open than usual", 7)
    return fig


def response_figure(clean: CleanShot, settings: Settings) -> Figure:
    """Plot how the goalie closed the net between release and the puck's arrival.

    One line is the whole net, the other the spot the shot was heading for. Both are
    seen from the release point, one value per tracked frame.

    Args:
        clean: Cleaned shot with its events; the shot must be on net.
        settings: Application settings; uses the coverage tracking error.

    Returns:
        The figure.
    """
    time_s = clean.shot.time_s
    first, last = np.searchsorted(
        time_s, [clean.events.release_s, clean.events.arrival_s]
    )
    frames = time_s[first : last + 1]
    after = frames - frames[0]
    net, spot = np.array([_open_at(clean, t, settings) for t in frames]).T
    end, half = after[-1], len(after) // 2

    fig = Figure(figsize=(11, 5.8), dpi=_DPI, facecolor="white")
    _titles(
        fig,
        "The reaction closed the gap just in time",
        f"Shot {_number(clean)}, from release until the puck reached the goalie. "
        "How much was still open, seen from the release point",
    )
    ax = fig.add_axes((0.075, 0.125, 0.70, 0.68))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(_FRAME)
    ax.grid(axis="y", color=_STANDS, lw=0.8)
    ax.set_axisbelow(True)

    lines: list[tuple[str, _Array, str, str, float, list[int]]] = [
        ("The whole net", net, _GOALIE, _GOALIE, 2.4, [0, -1]),
        ("Where the shot was going", spot, _OPEN, _OPEN_TEXT, 3.6, [0, half, -1]),
    ]
    for name, values, color, text_color, lw, dots in lines:
        ax.plot(after, values, color=color, lw=lw, clip_on=False, zorder=3)
        ax.scatter(
            after[dots],
            values[dots],
            s=70,
            color=color,
            ec="white",
            lw=1.5,
            clip_on=False,
            zorder=4,
        )
        label: dict[str, Any] = {
            "textcoords": "offset points",
            "family": _FONT,
            "fontsize": 12,
            "va": "center",
            "annotation_clip": False,
        }
        tip = (end, values[-1])
        ax.annotate(name, tip, (16, 9), weight="bold", color=text_color, **label)
        change = f"{values[0]:.0f}% → {values[-1]:.0f}%"
        ax.annotate(change, tip, (16, -9), color=_INK_SECONDARY, **label)
    ax.annotate(
        f"Halfway through the flight,\nthe spot was still {spot[half]:.0f}% open",
        (after[half], spot[half]),
        (18, -5),
        textcoords="offset points",
        family=_FONT,
        fontsize=11.5,
        linespacing=1.4,
        color=_INK,
    )

    ax.set_xlim(0, end)
    ax.set_ylim(0, 104)
    ax.set_yticks(range(0, 101, 25), [f"{p}%" for p in range(0, 101, 25)])
    # No tick right beside the arrival label.
    between = np.arange(0.05, end - 0.02, 0.05)
    ax.set_xticks(
        [0, *between, end],
        ["Release", *(f"{t:.2f} s" for t in between), f"Puck arrives\n{end:.2f} s"],
    )
    ax.tick_params(length=0, labelsize=10.5, labelcolor=_INK_SECONDARY, pad=7)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontfamily(_FONT)
    return fig


def save_figures(settings: Settings) -> None:
    """Draw every report figure and save it as a PNG in `assets/figures/`.

    Args:
        settings: Application settings; uses the paths and the event, cleaning and
            coverage settings.
    """
    cleaned = clean_shots(settings)
    shots = {c.shot.metadata.shot_number: c for c in cleaned}
    folder = settings.base_path / "assets" / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    scored = score_shots(cleaned, settings)
    figures = {
        "fig1_play": play_figure(shots["S0012"]),
        "fig2_setups": setups_figure(shots["S0061"], shots["S0079"], settings),
        "fig3_spots": spots_figure(cleaned, scored),
        "fig4_session": session_figure(cleaned, scored, settings),
        "fig5_response": response_figure(shots["S0012"], settings),
    }
    for name, fig in figures.items():
        fig.savefig(folder / f"{name}.png")
        logger.info(f"Saved {name}.png")


def _play_view(ax: Axes, puck: _Array, joints: _Array) -> None:
    """The goalie, the net and the puck, from behind and to the side of the puck."""
    _bare(ax, _STANDS)
    away = puck[:2] - [rink.GOAL_LINE_X, 0.0]
    away /= np.linalg.norm(away)
    across = np.array([-away[1], away[0]])
    eye = np.append(puck[:2] + 13.0 * away - 4.5 * across, 6.8)
    target = np.append(puck[:2] - 9.5 * away, 0.0)
    scene = _Scene(ax, eye, target, half_width=0.33, centre=(-0.02, 0.022))

    boards = _densify(rink.boards(), 0.5)
    scene.fill(_at_height(rink.boards()), color=_ICE, zorder=1)
    foot = scene.project(_at_height(boards))
    top = scene.project(_at_height(boards, _BOARDS_HEIGHT_FT))
    ax.fill_between(foot[:, 0], foot[:, 1], top[:, 1], color="white", lw=0, zorder=1.1)
    scene.line(_at_height(boards, _BOARDS_HEIGHT_FT), color=_BOARDS, lw=1.6, zorder=1.2)
    scene.line(_at_height(boards), color=_KICK_PLATE, lw=2.2, zorder=1.2)

    markings = _at_height(_densify(rink.red_markings()))
    scene.line(markings, color=_RED, lw=1.3, alpha=0.75, zorder=2)
    crease = _at_height(rink.crease())
    scene.fill(crease, color=_CREASE, alpha=0.85, zorder=2)
    scene.line(crease, color=_RED, lw=1.3, zorder=2.1)
    scene.fill(_at_height(_path_to_net(puck)), color=_OPEN, alpha=0.16, lw=0, zorder=3)
    scene.line(rink.net_mesh(), color=_NET_MESH, lw=0.6, zorder=4)
    scene.line(_at_height(rink.net_base()), color=_RED, lw=1.6, zorder=4)
    scene.line(rink.net_frame(), color=_RED, lw=3.4, zorder=4.1)

    _draw_goalie(scene, joints)
    spot = scene.project(puck[None])[0]
    ax.scatter(spot[0], spot[1], s=110, color=_INK, lw=0, zorder=6)

    label: dict[str, Any] = {
        "textcoords": "offset points",
        "family": _FONT,
        "fontsize": 11,
        "weight": "bold",
    }
    ax.annotate(
        "Puck at release", tuple(spot), (16, -3), color=_INK, va="center", **label
    )
    elbow = scene.project(joints[[JOINTS.index("RIGHT_ELBOW")]])[0]
    ax.annotate("Goalie", tuple(elbow), (-14, 6), color=_GOALIE, ha="right", **label)


def _net_view(
    ax: Axes,
    puck: _Array,
    joints: _Array,
    settings: Settings,
    frame_lw: float | None = None,
) -> None:
    """The net and the goalie from the puck, with the open net coloured in.

    With `frame_lw`, for small square axes: the net frame gets that line width and
    the view is centred on the net and goalie.
    """
    _bare(ax, "white")
    ax.spines[:].set(visible=True, color=_FRAME, linewidth=1.2)
    distance = float(np.hypot(rink.GOAL_LINE_X - puck[0], puck[1]))
    # Level camera, so the posts stay upright; zoomed so every net is as tall.
    target = np.array([rink.GOAL_LINE_X, 0.0, puck[2]])
    scene = _Scene(
        ax,
        puck,
        target,
        half_width=4.0 / distance,
        # Room on the side the goalie leans to: the shooter's side of the net.
        centre=(float(np.copysign(0.35, puck[1])) / distance, 2.75 / distance),
    )
    if frame_lw is not None:
        across, up = scene.project(np.vstack([joints, rink.net_frame()])).T
        half = 3.6 / distance
        low = min((-0.7 - puck[2]) / distance, np.nanmin(up) - 0.35 / distance)
        middle = (np.nanmin(across) + np.nanmax(across)) / 2
        scene = _Scene(ax, puck, target, half, (float(middle), float(low + half)))
    ax.axhspan(-1, 0, color=_ICE, zorder=0)

    y, z = np.meshgrid(
        np.append(GRID_Y_FT - CELL_FT / 2, rink.NET_HALF_WIDTH),
        np.append(GRID_Z_FT - CELL_FT / 2, rink.NET_HEIGHT),
    )
    corners = np.column_stack([
        np.full(y.size, rink.GOAL_LINE_X),
        y.ravel(),
        z.ravel(),
    ])
    across, up = scene.project(corners).T
    is_open = open_mask(puck, joints, settings)[..., None]
    colours = is_open * to_rgb(_OPEN) + (1 - is_open) * to_rgb(_COVERED)
    ax.pcolormesh(across.reshape(y.shape), up.reshape(y.shape), colours, zorder=2)

    x, half, height = rink.GOAL_LINE_X, rink.NET_HALF_WIDTH, rink.NET_HEIGHT
    step = rink.NET_MESH_SPACING
    mesh = [[[x, k, 0], [x, k, height]] for k in np.arange(-half + step, half, step)]
    mesh += [[[x, -half, k], [x, half, k]] for k in np.arange(step, height, step)]
    for strand in mesh:
        lw = 0.12 * (frame_lw or 5)
        scene.line(np.array(strand), color="white", lw=lw, alpha=0.45, zorder=2.5)
    scene.line(rink.net_frame(), color=_RED, lw=frame_lw or 5, zorder=3)
    _draw_goalie(scene, joints)


def _draw_goalie(scene: _Scene, joints: _Array) -> None:
    """Joints connected by lines, a filled torso and a round head."""
    torso = joints[[JOINTS.index(j) for j in _TORSO]]
    scene.fill(torso, color=_GOALIE, lw=0, zorder=5)
    for a, b in _BONES:
        if "EYE" in a or "EYE" in b:  # inside the head
            continue
        bone = joints[[JOINTS.index(a), JOINTS.index(b)]]
        scene.line(bone, color=_GOALIE, lw=scene.width(_BONE_FT, bone), zorder=5)
    ears = joints[[JOINTS.index("LEFT_EAR"), JOINTS.index("RIGHT_EAR")]]
    head = ears.mean(axis=0, keepdims=True)
    spot = scene.project(head)[0]
    scene.ax.scatter(
        spot[0],
        spot[1],
        s=scene.width(_HEAD_FT, head) ** 2,
        color=_GOALIE,
        lw=0,
        zorder=5,
    )


def _overhead_view(ax: Axes, puck: _Array, joints: _Array) -> None:
    """The same moment from above, across the attacking zone."""
    _bare(ax, "white")
    ax.fill(*rink.boards().T, fc=_ICE, ec=_BOARDS, lw=1.6)
    ax.plot(
        [rink.BLUE_LINE_X] * 2,
        [-rink.HALF_WIDTH, rink.HALF_WIDTH],
        color=_BLUE_LINE,
        lw=4,
        solid_capstyle="butt",
    )
    ax.plot(*rink.red_markings().T, color=_RED, lw=0.9, alpha=0.75)
    ax.fill(*rink.faceoff_spots().T, color=_RED, lw=0)
    ax.fill(*rink.crease().T, fc=_CREASE, ec=_RED, lw=0.9)
    ax.fill(*_path_to_net(puck).T, color=_OPEN, alpha=0.22, lw=0, zorder=2)
    ax.fill(*rink.net_base().T, fc="white", ec=_RED, lw=1.4, zorder=3)
    bones = _bone_segments(joints[None])[0]
    ax.plot(
        bones[:, 0], bones[:, 1], color=_GOALIE, lw=3, solid_capstyle="round", zorder=4
    )
    ax.scatter(puck[0], puck[1], s=42, color=_INK, lw=0, zorder=5)
    ax.set_aspect("equal")
    ax.set_xlim(rink.BLUE_LINE_X - 1, rink.END_BOARDS_X + 1)
    ax.set_ylim(-rink.HALF_WIDTH - 1, rink.HALF_WIDTH + 1)


def _at_release(clean: CleanShot) -> tuple[_Array, _Array]:
    """The release point and the goalie's joints at release."""
    release = int(np.searchsorted(clean.shot.time_s, clean.events.release_s))
    return np.array(clean.events.release_xyz), clean.shot.joints[release]


def _number(clean: CleanShot) -> int:
    """Shot number without its prefix: S0012 is 12."""
    return int(clean.shot.metadata.shot_number.lstrip("S"))


def _path_to_net(puck: _Array) -> _Array:
    """Triangle on the ice from the puck to the two posts, shape (3, 2)."""
    return np.array([
        puck[:2],
        [rink.GOAL_LINE_X, -rink.NET_HALF_WIDTH],
        [rink.GOAL_LINE_X, rink.NET_HALF_WIDTH],
    ])


def _net_on_top(points: _Array) -> _Array:
    """Overhead points turned so the net is at the top, as (across, up)."""
    return np.array([-points[:, 1], points[:, 0]])


def _at_height(points: _Array, height_ft: float = 0.0) -> _Array:
    """Overhead points (x, y) placed at a height above the ice."""
    return np.column_stack([points, np.full(len(points), height_ft)])


def _titles(fig: Figure, title: str, subtitle: str) -> None:
    """Bold title over a grey subtitle, top left."""
    fig.text(0.02, 0.932, title, family=_FONT, fontsize=18, weight="bold", color=_INK)
    fig.text(0.02, 0.874, subtitle, family=_FONT, fontsize=12, color=_INK_SECONDARY)


def _bare(ax: Axes, background: str) -> None:
    """Axes with a background colour and no ticks or frame."""
    ax.set_facecolor(background)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
