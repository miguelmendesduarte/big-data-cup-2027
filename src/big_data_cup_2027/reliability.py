"""How far Net Given Away can be trusted: noise, fit stability, drift."""

from typing import Final

import numpy as np
import numpy.typing as npt
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field

from .analysis import _rank, shots_into_holes
from .cleaning import CleanShot
from .core.config import Settings
from .coverage import pct_covered
from .events import ReleaseKind
from .loader import JointName
from .net_given_away import _position, fit_usual, score_shots

_Array = npt.NDArray[np.float64]

# Scores at least this far from 0 are called "gave away net" or "tight" in the report.
_CLEAR_SCORE_PTS: Final = 4.0

# Bones checked for tracking drift: their real length can't change over a session.
_BONES: Final[dict[str, tuple[JointName, JointName]]] = {
    "left thigh": ("LEFT_HIP", "LEFT_KNEE"),
    "right thigh": ("RIGHT_HIP", "RIGHT_KNEE"),
    "left shin": ("LEFT_KNEE", "LEFT_ANKLE"),
    "right shin": ("RIGHT_KNEE", "RIGHT_ANKLE"),
    "left upper arm": ("LEFT_SHOULDER", "LEFT_ELBOW"),
    "right upper arm": ("RIGHT_SHOULDER", "RIGHT_ELBOW"),
    "left forearm": ("LEFT_ELBOW", "LEFT_WRIST"),
    "right forearm": ("RIGHT_ELBOW", "RIGHT_WRIST"),
}


class NoiseCheck(BaseModel):
    """How much scores move when the joint tracking is slightly different."""

    model_config = ConfigDict(frozen=True)

    noise_sd_pts: float = Field(
        description="Typical change in a shot's score from tracking error, in points."
    )
    reliability: float = Field(
        description="Share of the spread in scores that is not tracking noise, 0 to 1."
    )
    sign_kept_pct: float = Field(
        description="For scores of ±4 points or more, how often a replay keeps "
        "the sign, 0 to 100."
    )


class FitComparison(BaseModel):
    """How far the same shots' scores agree under two different fits of "usual"."""

    model_config = ConfigDict(frozen=True)

    shots: int = Field(description="Number of shots compared.")
    r: float = Field(
        description="Correlation of the two sets of scores; 1 is identical."
    )
    max_change_pts: float = Field(
        description="Largest change in one shot's score between the fits, in points."
    )


class FatigueCheck(BaseModel):
    """Trends over the session, in the score and in its alternative explanations.

    Trends are Spearman correlations with shot number: positive means the value
    rises as the session goes on.
    """

    model_config = ConfigDict(frozen=True)

    shots: int = Field(description="Number of usable shots.")
    score_trend: float = Field(description="Trend in Net Given Away.")
    first_half_median_pts: float = Field(
        description="Median Net Given Away over the first half of the usable shots."
    )
    second_half_median_pts: float = Field(
        description="Median Net Given Away over the second half."
    )
    distance_trend: float = Field(description="Shot mix: trend in shooter distance.")
    angle_trend: float = Field(description="Shot mix: trend in shooter angle.")
    speed_trend: float = Field(
        description="Shot mix: trend in puck speed between release and arrival "
        "(shots with no tracked flight left out)."
    )
    bone_trends: dict[str, float] = Field(
        description="Tracking drift: trend in each bone's length at release."
    )


class ReleaseGroup(BaseModel):
    """Where the shots of one release kind came from."""

    model_config = ConfigDict(frozen=True)

    release: ReleaseKind = Field(description="How the release was found.")
    shots: int = Field(description="Number of shots of this kind.")
    distance_median_ft: float = Field(
        description="Median release point distance from the net centre."
    )
    angle_median_deg: float = Field(
        description="Median release point angle: 0 straight on, 90 along the goal line."
    )


class Interval(BaseModel):
    """A result and the middle 95% of its bootstrap values."""

    model_config = ConfigDict(frozen=True)

    estimate: float = Field(description="The result on the real shots.")
    low: float = Field(description="2.5th percentile of the resampled results.")
    high: float = Field(description="97.5th percentile of the resampled results.")


class Bootstrap(BaseModel):
    """Ranges on the headline numbers, from resampling the shots."""

    model_config = ConfigDict(frozen=True)

    r_squared: Interval = Field(description="Share of open net explained by position.")
    spot_minus_net_pts: Interval = Field(
        description="Mean, over on-net shots, of how much more open the crossing "
        "spot was than that shot's whole net, in points."
    )
    more_open_pct: Interval = Field(
        description="Share of on-net shots whose spot was more open than the "
        "whole net, 0 to 100."
    )


def tracking_noise(
    cleaned: list[CleanShot],
    settings: Settings,
    replays: int = 50,
    sigma_ft: float = 0.15,
    seed: int = 0,
) -> NoiseCheck:
    """Rescore every usable shot with random joint error added, many times.

    Each replay moves every joint at release by independent normal error of
    `sigma_ft` per axis (the size measured from bone-length variation), keeps it
    above the ice, recomputes open net from the release point, refits "usual" and
    rescores. Reliability is 1 - (mean noise variance per shot / mean variance of
    the noisy scores across shots): the share of the spread a noisy measurement
    would show that is real. Errors shared by all joints (the whole body tracked
    off) are not covered.

    Args:
        cleaned: Cleaned shots with their events, from `clean_shots`.
        settings: Application settings; uses the coverage tracking error.
        replays: Number of noisy rescorings.
        sigma_ft: Joint tracking error per axis, in ft.
        seed: Random seed, so the result is reproducible.

    Returns:
        Noise per shot, reliability, and how often clear scores keep their sign.
    """
    usable = [c for c in cleaned if c.events.release != "unreliable"]
    pucks = [np.array(c.events.release_xyz) for c in usable]
    poses = [
        c.shot.joints[int(np.searchsorted(c.shot.time_s, c.events.release_s))]
        for c in usable
    ]
    distance, angle = np.array([_position(c.events.release_xyz) for c in usable]).T

    def scores(noise: list[_Array]) -> _Array:
        open_pct = np.array([
            100 - pct_covered(p, _above_ice(j + n), settings)
            for p, j, n in zip(pucks, poses, noise, strict=True)
        ])
        _, usual, _ = fit_usual(distance, angle, open_pct)
        return open_pct - usual

    rng = np.random.default_rng(seed)
    real = scores([np.zeros_like(j) for j in poses])
    noisy = np.array([
        scores([rng.normal(0.0, sigma_ft, j.shape) for j in poses])
        for _ in range(replays)
    ])

    noise_var = noisy.var(axis=0).mean()
    clear = np.abs(real) >= _CLEAR_SCORE_PTS
    kept = np.sign(noisy[:, clear]) == np.sign(real[clear])
    check = NoiseCheck(
        noise_sd_pts=float(np.sqrt(noise_var)),
        reliability=float(1 - noise_var / noisy.var(axis=1).mean()),
        sign_kept_pct=float(100 * kept.mean()),
    )
    logger.info(
        f"Tracking noise {sigma_ft} ft, {replays} replays on {len(usable)} shots: "
        f"±{check.noise_sd_pts:.1f} pts, reliability {check.reliability:.2f}, "
        f"{check.sign_kept_pct:.0f}% of {clear.sum()} clear scores keep their sign"
    )
    return check


def observed_only(cleaned: list[CleanShot], settings: Settings) -> FitComparison:
    """Do the estimated releases bend "usual"? Score observed shots under two fits.

    The shots whose release was seen are scored once with "usual" fitted on all
    usable shots, and once with it fitted on the observed shots alone.

    Args:
        cleaned: Cleaned shots with their events, from `clean_shots`.
        settings: Application settings; uses the coverage tracking error.

    Returns:
        Agreement between the two sets of scores for the observed shots.
    """
    distance, angle, open_pct, observed = _usable_open(cleaned, settings)
    _, usual_all, _ = fit_usual(distance, angle, open_pct)
    _, usual_obs, _ = fit_usual(distance[observed], angle[observed], open_pct[observed])
    with_all = (open_pct - usual_all)[observed]
    obs_only = open_pct[observed] - usual_obs

    result = FitComparison(
        shots=int(observed.sum()),
        r=float(np.corrcoef(with_all, obs_only)[0, 1]),
        max_change_pts=float(np.abs(with_all - obs_only).max()),
    )
    logger.info(
        f"Observed only ({result.shots} shots): r = {result.r:.3f} against the fit "
        f"on all {len(open_pct)}, largest change {result.max_change_pts:.1f} pts"
    )
    return result


def leave_one_out(cleaned: list[CleanShot], settings: Settings) -> FitComparison:
    """Does a shot's score depend on that shot being in the fit?

    Each usable shot is scored with "usual" fitted on all the others, and compared
    with its normal score. Shots at the edge of the data pull the fit toward
    themselves the most, so they change the most.

    Args:
        cleaned: Cleaned shots with their events, from `clean_shots`.
        settings: Application settings; uses the coverage tracking error.

    Returns:
        Agreement between normal and left-out scores over all usable shots.
    """
    distance, angle, open_pct, _ = _usable_open(cleaned, settings)
    _, usual, _ = fit_usual(distance, angle, open_pct)
    normal = open_pct - usual
    left_out = np.empty_like(normal)
    for i in range(len(open_pct)):
        rest = np.arange(len(open_pct)) != i
        a, b, c, d = fit_usual(distance[rest], angle[rest], open_pct[rest])[0]
        left_out[i] = open_pct[i] - (
            a + b * distance[i] + c * angle[i] + d * angle[i] ** 2
        )

    change = np.abs(left_out - normal)
    names = [
        c.shot.metadata.shot_number for c in cleaned if c.events.release != "unreliable"
    ]
    worst = int(change.argmax())
    result = FitComparison(
        shots=len(open_pct),
        r=float(np.corrcoef(normal, left_out)[0, 1]),
        max_change_pts=float(change.max()),
    )
    logger.info(
        f"Leave one out ({result.shots} shots): r = {result.r:.3f}, largest change "
        f"{result.max_change_pts:.1f} pts at {names[worst]} "
        f"({normal[worst]:+.1f} -> {left_out[worst]:+.1f})"
    )
    return result


def fatigue(cleaned: list[CleanShot], settings: Settings) -> FatigueCheck:
    """Does the setup change over the session, and could anything else explain it?

    The score's trend with shot number is set beside the brief's alternative
    explanations: shot mix (distance, angle, puck speed) and tracking drift (bone
    lengths, which can't really change). Adaptation can't be told apart from
    fatigue in one session. Shot number comes from the file name; the time between
    shots is unknown.

    Args:
        cleaned: Cleaned shots with their events, from `clean_shots`.
        settings: Application settings; uses the readiness window and the coverage
            tracking error.

    Returns:
        Trends in the score, the shot mix and the bone lengths.
    """
    scores = score_shots(cleaned, settings).shots
    by_number = {c.shot.metadata.shot_number: c for c in cleaned}
    usable = [by_number[s.shot_number] for s in scores]
    number = np.array([int(s.shot_number.lstrip("S")) for s in scores], dtype=float)
    score = np.array([s.score_pts for s in scores])

    speed = []
    for c in usable:
        flight = (c.shot.time_s >= c.events.release_s) & (
            c.shot.time_s <= c.events.arrival_s
        )
        tracked = np.linalg.norm(c.shot.puck_velocity[flight], axis=1)
        tracked = tracked[np.isfinite(tracked)]
        speed.append(float(np.median(tracked)) if len(tracked) else np.nan)

    bones = {}
    for name, (a, b) in _BONES.items():
        lengths = []
        for c in usable:
            frame = int(np.searchsorted(c.shot.time_s, c.events.release_s))
            lengths.append(
                np.linalg.norm(c.shot.joint(a)[frame] - c.shot.joint(b)[frame])
            )
        bones[name] = _trend(number, np.array(lengths))

    half = len(score) // 2
    result = FatigueCheck(
        shots=len(score),
        score_trend=_trend(number, score),
        first_half_median_pts=float(np.median(score[:half])),
        second_half_median_pts=float(np.median(score[half:])),
        distance_trend=_trend(number, np.array([s.distance_ft for s in scores])),
        angle_trend=_trend(number, np.array([s.angle_deg for s in scores])),
        speed_trend=_trend(number, np.array(speed)),
        bone_trends=bones,
    )
    logger.info(
        f"Fatigue ({result.shots} shots): score trend {result.score_trend:+.2f}, "
        f"halves {result.first_half_median_pts:+.1f} / "
        f"{result.second_half_median_pts:+.1f} pts; shot mix: distance "
        f"{result.distance_trend:+.2f}, angle {result.angle_trend:+.2f}, speed "
        f"{result.speed_trend:+.2f}; bones "
        + ", ".join(f"{k} {v:+.2f}" for k, v in bones.items())
    )
    return result


def release_groups(cleaned: list[CleanShot]) -> list[ReleaseGroup]:
    """Do the estimated and excluded releases come from different spots?

    Compares shooter position across release kinds. For unreliable releases the
    release point is only rough (often where the puck first reappeared), so their
    positions are indicative.

    Args:
        cleaned: Cleaned shots with their events, from `clean_shots`.

    Returns:
        One group per release kind present, observed first.
    """
    result = []
    for kind in ("observed", "estimated", "unreliable"):
        group = [c for c in cleaned if c.events.release == kind]
        if not group:
            continue
        distance, angle = np.array([_position(c.events.release_xyz) for c in group]).T
        result.append(
            ReleaseGroup(
                release=kind,
                shots=len(group),
                distance_median_ft=float(np.median(distance)),
                angle_median_deg=float(np.median(angle)),
            )
        )
        logger.info(
            f"{kind}: {len(group)} shots, median {np.median(distance):.1f} ft at "
            f"{np.median(angle):.0f}°"
        )
    return result


def bootstrap(
    cleaned: list[CleanShot], settings: Settings, draws: int = 1000, seed: int = 0
) -> Bootstrap:
    """Ranges on the headline numbers: resample the shots with replacement.

    Open net is computed once; each draw only resamples shots and recomputes the
    statistics. The fit's R² uses the usable shots; the hole numbers use the
    on-net shots from `shots_into_holes`. Spot against net is a paired mean (each
    shot's spot minus its own whole net), not a comparison of medians: spot values
    split into mostly open and mostly covered, so their median is unstable.

    Args:
        cleaned: Cleaned shots with their events, from `clean_shots`.
        settings: Application settings; uses the readiness window and the coverage
            tracking error.
        draws: Number of resamples.
        seed: Random seed, so the result is reproducible.

    Returns:
        Each headline number with its 95% range.
    """
    distance, angle, open_pct, _ = _usable_open(cleaned, settings)
    holes = shots_into_holes(cleaned, settings)
    spot = np.array([h.spot_open_pct for h in holes])
    net = np.array([h.net_open_pct for h in holes])

    def holes_stats(i: npt.NDArray[np.intp]) -> tuple[float, float]:
        s, n = spot[i], net[i]
        return float((s - n).mean()), float(100 * (s > n).mean())

    rng = np.random.default_rng(seed)
    r2 = []
    hole_draws = []
    for _ in range(draws):
        i = rng.integers(0, len(open_pct), len(open_pct))
        r2.append(fit_usual(distance[i], angle[i], open_pct[i])[2])
        hole_draws.append(holes_stats(rng.integers(0, len(spot), len(spot))))
    gap_d, more_d = np.array(hole_draws).T
    gap_est, more_est = holes_stats(np.arange(len(spot)))

    result = Bootstrap(
        r_squared=_interval(fit_usual(distance, angle, open_pct)[2], np.array(r2)),
        spot_minus_net_pts=_interval(gap_est, gap_d),
        more_open_pct=_interval(more_est, more_d),
    )
    logger.info(
        f"Bootstrap ({draws} draws): "
        + ", ".join(
            f"{name} {v.estimate:.2f} [{v.low:.2f}, {v.high:.2f}]" for name, v in result
        )
    )
    return result


def _interval(estimate: float, draws: _Array) -> Interval:
    """The estimate with the 2.5th and 97.5th percentiles of its draws."""
    low, high = np.percentile(draws, [2.5, 97.5])
    return Interval(estimate=estimate, low=float(low), high=float(high))


def _trend(number: _Array, values: _Array) -> float:
    """Spearman correlation of values with shot number, ignoring NaN values."""
    keep = np.isfinite(values)
    return float(np.corrcoef(_rank(number[keep]), _rank(values[keep]))[0, 1])


def _usable_open(
    cleaned: list[CleanShot], settings: Settings
) -> tuple[_Array, _Array, _Array, npt.NDArray[np.bool_]]:
    """Distance, angle, open net and "release observed" for every usable shot."""
    usable = [c for c in cleaned if c.events.release != "unreliable"]
    distance, angle = np.array([_position(c.events.release_xyz) for c in usable]).T
    open_pct = np.array([
        100
        - pct_covered(
            np.array(c.events.release_xyz),
            c.shot.joints[int(np.searchsorted(c.shot.time_s, c.events.release_s))],
            settings,
        )
        for c in usable
    ])
    observed = np.array([c.events.release == "observed" for c in usable])
    return distance, angle, open_pct, observed


def _above_ice(joints: _Array) -> _Array:
    """Joints with heights below the ice raised to it, as cleaning does."""
    out = joints.copy()
    out[:, 2] = np.maximum(out[:, 2], 0.0)
    return out
