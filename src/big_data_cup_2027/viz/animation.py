"""Interactive animation of one shot: a 3D close-up beside an overhead view."""

from itertools import pairwise
from typing import Any

import numpy as np
import numpy.typing as npt
import plotly.graph_objects as go
from plotly.basedatatypes import BaseTraceType  # stubs lack Scatter3d and Mesh3d
from plotly.subplots import make_subplots

from ..core.config import Settings
from ..loader import JOINTS, JointName, Shot
from . import rink

_MPH_PER_FT_S = 3600 / 5280

_SURFACE = "#fcfcfb"
_INK = "#0b0b0b"
_INK_SECONDARY = "#52514e"
_ICE = "#f2f6f9"
_BOARDS = "#9aa5b1"
_RED = "#c8102e"
_BLUE_LINE = "#1d4f91"
_CREASE = "#a9cdee"
_NET_FILL = "#e3e8ed"
_NET_MESH = "#aab4bf"
_GOALIE = "#23395b"
_HAIRLINE = "#e1e0d9"
_CARD = "#f0f1ef"  # panel background, one step darker than the page
_CONTROLS_X = 0.01  # left edge of the play/pause buttons and the slider
_SLIDER_INSET_PX = 104  # pushes the slider right of the buttons at any width
_FONT = "system-ui, -apple-system, Segoe UI, sans-serif"
_MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"  # steady digits

# 3D close-up box around the net, in feet.
_VIEW_X = (72.0, rink.END_BOARDS_X)
_VIEW_Y = (-14.0, 14.0)
_VIEW_Z = (0.0, 7.0)
_ICE_Z = 0.02  # lifts markings just above the ice plane

# Camera eye, in plotly's scene units around the close-up's centre.
_EYE_DISTANCE = 1.25
_EYE_HEIGHT = 0.3
_DEFAULT_EYE = {"x": -1.1, "y": -0.55, "z": _EYE_HEIGHT}  # from the high slot

_TRAIL_FRAMES = 18  # about 0.3 s at 60 Hz
_TRAIL_SCALE = [[0.0, _ICE], [1.0, _INK]]
# Last tracked position while the puck is hidden or out of camera view.
_GHOST_MARKER: dict[str, Any] = {
    "symbol": "circle-open",
    "color": _INK_SECONDARY,
    "opacity": 0.6,
}

_BONES: list[tuple[JointName, JointName]] = [
    ("LEFT_EAR", "LEFT_EYE"),
    ("LEFT_EYE", "NOSE"),
    ("NOSE", "RIGHT_EYE"),
    ("RIGHT_EYE", "RIGHT_EAR"),
    ("NOSE", "NECK"),
    ("NECK", "LEFT_SHOULDER"),
    ("NECK", "RIGHT_SHOULDER"),
    ("LEFT_SHOULDER", "LEFT_ELBOW"),
    ("RIGHT_SHOULDER", "RIGHT_ELBOW"),
    ("LEFT_ELBOW", "LEFT_WRIST"),
    ("RIGHT_ELBOW", "RIGHT_WRIST"),
    ("NECK", "MID_HIP"),
    ("LEFT_SHOULDER", "LEFT_HIP"),
    ("RIGHT_SHOULDER", "RIGHT_HIP"),
    ("LEFT_HIP", "RIGHT_HIP"),
    ("LEFT_HIP", "LEFT_KNEE"),
    ("RIGHT_HIP", "RIGHT_KNEE"),
    ("LEFT_KNEE", "LEFT_ANKLE"),
    ("RIGHT_KNEE", "RIGHT_ANKLE"),
]


# Filled torso panel, in winding order around its edge.
_TORSO: list[JointName] = ["LEFT_SHOULDER", "RIGHT_SHOULDER", "RIGHT_HIP", "LEFT_HIP"]


def animate_shot(shot: Shot, settings: Settings) -> go.Figure:
    """Build an interactive animation of one shot.

    Left: a 3D close-up of the goalie and net, with the puck's recent trail
    and a drop line showing its height. Right: the same
    moment from above, across the whole attacking zone. Play, pause and a time
    slider drive both views together.

    Args:
        shot: Shot to draw.
        settings: Application settings; uses the playback step.

    Returns:
        The figure; show it with `fig.show()` or save it with `fig.write_html()`.
    """
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.6, 0.4],
        horizontal_spacing=0.02,
        specs=[[{"type": "scene"}, {"type": "xy"}]],
    )
    panels = [
        ("Close-up", fig.layout.scene.domain.x),
        ("Overhead", fig.layout.xaxis.domain),
    ]
    for trace in _rink_3d():
        fig.add_trace(trace, row=1, col=1)
    for trace in _rink_2d():
        fig.add_trace(trace, row=1, col=2)
    skeleton = _bone_segments(shot.joints)
    head = (shot.joint("LEFT_EAR") + shot.joint("RIGHT_EAR")) / 2
    trail = _trail(shot.puck)
    speed_mph = np.linalg.norm(shot.puck_velocity, axis=1) * _MPH_PER_FT_S
    tracked = ~np.isnan(shot.puck).any(axis=1)
    ghost = _last_seen(shot.puck, tracked)
    torso = shot.joints[:, [JOINTS.index(j) for j in _TORSO]]

    def coords(i: int) -> list[dict[str, Any]]:
        """Coordinates of every moving trace at frame i, in trace order."""
        puck = shot.puck[i : i + 1]
        drop = np.vstack([puck, puck * [1, 1, 0]])
        return [
            _xyz(skeleton[i]),
            _xyz(head[i : i + 1]),
            _xyz(trail[i]),
            _xyz(drop),
            _xyz(puck),
            _xyz(ghost[i : i + 1]),
            _xyz(torso[i]),
            _xy(skeleton[i]),
            _xy(puck),
            _xy(ghost[i : i + 1]),
            _xy(torso[i]),
        ]

    first = coords(0)
    moving_3d = [
        go.Scatter3d(
            **first[0],
            mode="lines+markers",
            line={"color": _GOALIE, "width": 10},
            marker={"color": _GOALIE, "size": 3},
        ),
        go.Scatter3d(**first[1], mode="markers", marker={"color": _GOALIE, "size": 12}),
        go.Scatter3d(
            **first[2],
            mode="lines",
            line={
                "color": np.linspace(0.0, 1.0, _TRAIL_FRAMES),
                "colorscale": _TRAIL_SCALE,
                "width": 6,
            },
        ),
        go.Scatter3d(
            **first[3],
            mode="lines",
            line={"color": _INK_SECONDARY, "width": 2, "dash": "dot"},
        ),
        go.Scatter3d(**first[4], mode="markers", marker={"color": _INK, "size": 6}),
        go.Scatter3d(**first[5], mode="markers", marker=_GHOST_MARKER | {"size": 6}),
        go.Mesh3d(
            **first[6],
            i=[0, 0],
            j=[1, 2],
            k=[2, 3],
            color=_GOALIE,
            opacity=0.85,
            lighting={"ambient": 1.0, "diffuse": 0.0, "specular": 0.0},
        ),
    ]
    moving_2d = [
        go.Scatter(**first[7], mode="lines", line={"color": _GOALIE, "width": 2.5}),
        go.Scatter(**first[8], mode="markers", marker={"color": _INK, "size": 8}),
        go.Scatter(**first[9], mode="markers", marker=_GHOST_MARKER | {"size": 9}),
        go.Scatter(
            **first[10],
            mode="lines",
            fill="toself",
            fillcolor=_GOALIE,
            line={"color": _GOALIE, "width": 1},
        ),
    ]
    moving_ids = list(range(len(fig.data), len(fig.data) + len(first)))
    for trace in moving_3d:
        fig.add_trace(trace, row=1, col=1)
    for trace in moving_2d:
        fig.add_trace(trace, row=1, col=2)

    # Fewer frames, each held longer: the browser can't redraw 3D at 60 Hz.
    step = settings.viz_playback_step
    shown = range(0, len(shot.time_s), step)
    # Frames replace every annotation, so the fixed ones ride along in each frame.
    notes = _time_bounds(shot.time_s[0], shot.time_s[-1]) + [
        _caption(label, domain[0]) for label, domain in panels
    ]
    fig.frames = [
        go.Frame(
            name=str(i),
            traces=moving_ids,
            data=[
                type(trace)(**c)
                for trace, c in zip(moving_3d + moving_2d, coords(i), strict=True)
            ],
            layout={
                "annotations": _readout(shot.time_s[i], speed_mph[i], tracked[i])
                + notes
            },
        )
        for i in shown
    ]

    meta = shot.metadata
    frame_ms = step * 1000 / meta.goalie_sampling_rate_hz
    fig.update_traces(hoverinfo="skip", showlegend=False)
    fig.update_layout(
        height=640,
        title={
            "text": f"<b>Shot {meta.shot_number}</b>",
            "subtitle": {
                "text": f"Goalie {meta.participant_id}  ·  "
                f"{meta.session_date.day} {meta.session_date:%b %Y}",
                "font": {"size": 13, "color": _INK_SECONDARY},
            },
            "x": 0.01,
            "xanchor": "left",
            "font": {"size": 20},
        },
        font={"family": _FONT, "color": _INK},
        paper_bgcolor=_SURFACE,
        plot_bgcolor=_CARD,
        margin={"l": 8, "r": 8, "t": 80, "b": 72},
        annotations=_readout(shot.time_s[0], speed_mph[0], tracked[0]) + notes,
        shapes=[_card(domain) for _, domain in panels],
        scene={
            "bgcolor": _CARD,
            "xaxis": {"range": _VIEW_X, "visible": False},
            "yaxis": {"range": _VIEW_Y, "visible": False},
            "zaxis": {"range": _VIEW_Z, "visible": False},
            "aspectmode": "manual",
            "aspectratio": {
                "x": 1.0,
                "y": (_VIEW_Y[1] - _VIEW_Y[0]) / (_VIEW_X[1] - _VIEW_X[0]),
                "z": (_VIEW_Z[1] - _VIEW_Z[0]) / (_VIEW_X[1] - _VIEW_X[0]),
            },
            "camera": {"eye": _shooter_eye(shot.puck, speed_mph)},
        },
        xaxis={
            "range": (rink.BLUE_LINE_X - 1, rink.END_BOARDS_X + 1),
            "visible": False,
        },
        yaxis={
            "range": (-rink.HALF_WIDTH - 1, rink.HALF_WIDTH + 1),
            "visible": False,
            "scaleanchor": "x",
        },
        updatemenus=[
            {
                "type": "buttons",
                "showactive": False,
                "direction": "left",
                "x": _CONTROLS_X,
                "y": 0.0,
                "xanchor": "left",
                "yanchor": "top",
                "pad": {"t": 14, "r": 4},
                "bgcolor": _SURFACE,
                "bordercolor": _HAIRLINE,
                "borderwidth": 1,
                "font": {"size": 13, "color": _GOALIE},
                "buttons": [
                    {
                        "label": "▶",
                        "method": "animate",
                        "args": [None, _animate_args(frame_ms, fromcurrent=True)],
                    },
                    {
                        "label": "❚❚",
                        "method": "animate",
                        "args": [[None], _animate_args(0)],
                    },
                ],
            }
        ],
        sliders=[
            {
                "active": 0,
                "x": _CONTROLS_X,
                "len": 0.99 - _CONTROLS_X,
                "y": 0.0,
                "yanchor": "top",
                "pad": {"t": 8, "l": _SLIDER_INSET_PX},
                "currentvalue": {"visible": False},
                # Plotly paints rail and handle alike; the handle turns navy while dragged.
                "bgcolor": _HAIRLINE,
                "activebgcolor": _GOALIE,
                "bordercolor": _BOARDS,
                "borderwidth": 1,
                # One step per frame: hide per-step ticks and labels.
                "ticklen": 0,
                "minorticklen": 0,
                "font": {"color": "rgba(0,0,0,0)"},
                "steps": [
                    {
                        "label": str(i),
                        "method": "animate",
                        "args": [[str(i)], _animate_args(0)],
                    }
                    for i in shown
                ],
            }
        ],
    )
    return fig


def _rink_3d() -> list[BaseTraceType]:
    """Ice, crease, goal line and net for the 3D close-up."""
    (x0, x1), (y0, y1) = _VIEW_X, _VIEW_Y
    crease = _lift(rink.crease())
    netting, triangles = rink.net_shell()
    flat = {"ambient": 1.0, "diffuse": 0.0, "specular": 0.0}
    return [
        go.Mesh3d(
            x=[x0, x1, x1, x0],
            y=[y0, y0, y1, y1],
            z=[0, 0, 0, 0],
            i=[0, 0],
            j=[1, 2],
            k=[2, 3],
            color=_ICE,
            lighting=flat,
        ),
        go.Mesh3d(
            **_xyz(crease),
            **_fan(len(crease)),
            color=_CREASE,
            opacity=0.8,
            lighting=flat,
        ),
        _line3d(crease, _RED, 3),
        _line3d(_lift(_clip_to_view(rink.red_markings())), _RED, 3),
        go.Mesh3d(
            **_xyz(netting),
            i=triangles[:, 0],
            j=triangles[:, 1],
            k=triangles[:, 2],
            color="#ffffff",
            opacity=0.25,
            lighting=flat,
        ),
        _line3d(rink.net_mesh(), _NET_MESH, 1.5),
        _line3d(_lift(rink.net_base()), _BOARDS, 3),
        _line3d(rink.net_frame(), _RED, 9),
    ]


def _rink_2d() -> list[go.Scatter]:
    """Attacking zone from above: boards, lines, faceoff circles, crease, net."""
    return [
        go.Scatter(
            **_xy(rink.boards()),
            fill="toself",
            fillcolor=_ICE,
            mode="lines",
            line={"color": _BOARDS, "width": 2},
        ),
        _line2d(
            np.array([
                [rink.BLUE_LINE_X, -rink.HALF_WIDTH],
                [rink.BLUE_LINE_X, rink.HALF_WIDTH],
            ]),
            _BLUE_LINE,
            6,
        ),
        _line2d(rink.red_markings(), _RED, 1.5),
        # Where the 3D close-up is.
        go.Scatter(
            x=[_VIEW_X[0], _VIEW_X[1], _VIEW_X[1], _VIEW_X[0], _VIEW_X[0]],
            y=[_VIEW_Y[0], _VIEW_Y[0], _VIEW_Y[1], _VIEW_Y[1], _VIEW_Y[0]],
            mode="lines",
            line={"color": _INK_SECONDARY, "width": 1, "dash": "dash"},
        ),
        go.Scatter(
            **_xy(rink.faceoff_spots()),
            fill="toself",
            fillcolor=_RED,
            mode="lines",
            line={"color": _RED, "width": 1},
        ),
        go.Scatter(
            **_xy(rink.crease()),
            fill="toself",
            fillcolor=_CREASE,
            mode="lines",
            line={"color": _RED, "width": 1.5},
        ),
        go.Scatter(
            **_xy(rink.net_base()),
            fill="toself",
            fillcolor=_NET_FILL,
            mode="lines",
            line={"color": _RED, "width": 2},
        ),
    ]


def _bone_segments(joints: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Each bone's two ends then a NaN break, shape (frames, bones * 3, 3)."""
    idx = np.array([[JOINTS.index(a), JOINTS.index(b)] for a, b in _BONES])
    ends = joints[:, idx]
    breaks = np.full((*ends.shape[:2], 1, 3), np.nan)
    return np.concatenate([ends, breaks], axis=2).reshape(len(joints), -1, 3)


def _trail(puck: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Puck positions over the last few frames, oldest first, NaN before frame 0.

    Shape (frames, trail, 3).
    """
    padded = np.vstack([np.full((_TRAIL_FRAMES - 1, 3), np.nan), puck])
    windows = np.lib.stride_tricks.sliding_window_view(padded, (_TRAIL_FRAMES, 3))
    return windows[:, 0]


def _last_seen(
    puck: npt.NDArray[np.float64], tracked: npt.NDArray[np.bool_]
) -> npt.NDArray[np.float64]:
    """Last tracked puck position while it is untracked; NaN while tracked.

    Also NaN before the puck is first seen. Shape (frames, 3).
    """
    frames = np.arange(len(puck))
    last = np.maximum.accumulate(np.where(tracked, frames, -1))
    show = ~tracked & (last >= 0)
    return np.where(show[:, None], puck[np.maximum(last, 0)], np.nan)


def _readout(time_s: float, speed_mph: float, tracked: bool) -> list[dict[str, Any]]:
    """Time over puck speed, top right; says so when the puck is not tracked."""
    if not tracked:
        speed = "puck not tracked"
    elif np.isfinite(speed_mph):
        speed = f"{speed_mph:.0f} mph"
    else:
        speed = "speed not tracked"
    corner = {
        "x": 0.99,
        "y": 1.0,
        "xref": "paper",
        "yref": "paper",
        "xanchor": "right",
        "yanchor": "bottom",
        "showarrow": False,
    }
    return [
        corner
        | {
            "text": f"<b>{time_s:.2f} s</b>",
            "yshift": 22,
            "font": {"family": _MONO, "size": 22, "color": _INK},
        },
        corner
        | {
            "text": speed,
            "yshift": 2,
            "font": {"family": _MONO, "size": 13, "color": _INK_SECONDARY},
        },
    ]


def _shooter_eye(
    puck: npt.NDArray[np.float64], speed_mph: npt.NDArray[np.float64]
) -> dict[str, float]:
    """Camera eye on the shooter's side of the net.

    The shot origin is taken as the puck's position at its top speed in front
    of the goal line: our own proxy for the release point, not a data event.
    Falls back to `_DEFAULT_EYE` when no such speed is tracked.
    """
    in_front = np.where(puck[:, 0] < rink.GOAL_LINE_X, speed_mph, np.nan)
    if np.isnan(in_front).all():
        return _DEFAULT_EYE
    origin = puck[np.nanargmax(in_front), :2]
    centre = np.array([sum(_VIEW_X) / 2, sum(_VIEW_Y) / 2])
    ux, uy = (origin - centre) / np.linalg.norm(origin - centre)
    return {"x": _EYE_DISTANCE * ux, "y": _EYE_DISTANCE * uy, "z": _EYE_HEIGHT}


def _card(domain: tuple[float, float]) -> dict[str, Any]:
    """Tinted background behind one panel."""
    return {
        "type": "rect",
        "xref": "paper",
        "yref": "paper",
        "x0": domain[0],
        "x1": domain[1],
        "y0": 0.0,
        "y1": 1.0,
        "fillcolor": _CARD,
        "line": {"width": 0},
        "layer": "below",
    }


def _caption(label: str, x: float) -> dict[str, Any]:
    """Small panel label in the panel's top-left corner."""
    return {
        "text": label,
        "x": x,
        "y": 1.0,
        "xref": "paper",
        "yref": "paper",
        "xanchor": "left",
        "yanchor": "top",
        "xshift": 10,
        "yshift": -8,
        "showarrow": False,
        "font": {"size": 12, "color": _INK_SECONDARY},
    }


def _time_bounds(start_s: float, end_s: float) -> list[dict[str, Any]]:
    """Start and end times under the ends of the slider."""
    return [
        {
            "text": f"{t:.2f} s",
            "x": x,
            "y": 0.0,
            "xref": "paper",
            "yref": "paper",
            "xanchor": anchor,
            "yanchor": "top",
            "xshift": shift,
            "yshift": -40,
            "showarrow": False,
            "font": {"family": _MONO, "size": 11, "color": _INK_SECONDARY},
        }
        for t, x, shift, anchor in (
            (start_s, _CONTROLS_X, _SLIDER_INSET_PX, "left"),
            (end_s, 0.99, 0, "right"),
        )
    ]


def _line3d(points: npt.NDArray[np.float64], color: str, width: float) -> BaseTraceType:
    trace: BaseTraceType = go.Scatter3d(  # untyped in the stubs; pin the type here
        **_xyz(points), mode="lines", line={"color": color, "width": width}
    )
    return trace


def _line2d(points: npt.NDArray[np.float64], color: str, width: float) -> go.Scatter:
    return go.Scatter(
        **_xy(points), mode="lines", line={"color": color, "width": width}
    )


def _clip_to_view(points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Blank (points, 2) outside the 3D close-up so lines stop at its edge."""
    points = _densify(points)
    x, y = points[:, 0], points[:, 1]
    outside = (x < _VIEW_X[0]) | (x > _VIEW_X[1]) | (y < _VIEW_Y[0]) | (y > _VIEW_Y[1])
    return np.where(outside[:, None], np.nan, points)


def _densify(
    points: npt.NDArray[np.float64], step: float = 0.25
) -> npt.NDArray[np.float64]:
    """Add points every `step` feet along each segment, keeping NaN breaks."""
    out = [points[:1]]
    for a, b in pairwise(points):
        if np.isfinite(a).all() and np.isfinite(b).all():
            n = max(int(np.linalg.norm(b - a) / step), 1)
            out.append(a + (b - a) * np.linspace(0.0, 1.0, n + 1)[1:, None])
        else:
            out.append(b[None])
    return np.vstack(out)


def _lift(points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Place (points, 2) on the ice, just above the ice plane."""
    return np.column_stack([points, np.full(len(points), _ICE_Z)])


def _fan(n: int) -> dict[str, npt.NDArray[np.int64]]:
    """Triangle fan from vertex 0, filling a convex outline of n points."""
    k = np.arange(1, n - 1)
    return {"i": np.zeros_like(k), "j": k, "k": k + 1}


# Keyword-argument bundles for plotly traces, hence the `Any` values.
def _xyz(points: npt.NDArray[np.float64]) -> dict[str, Any]:
    return {"x": points[:, 0], "y": points[:, 1], "z": points[:, 2]}


def _xy(points: npt.NDArray[np.float64]) -> dict[str, Any]:
    return {"x": points[:, 0], "y": points[:, 1]}


def _animate_args(frame_ms: float, fromcurrent: bool = False) -> dict[str, Any]:
    """Animation options; 3D scenes need a full redraw on every frame."""
    return {
        "mode": "immediate",
        "fromcurrent": fromcurrent,
        "frame": {"duration": frame_ms, "redraw": True},
        "transition": {"duration": 0},
    }
