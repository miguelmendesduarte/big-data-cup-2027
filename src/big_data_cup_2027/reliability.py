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
    labels_kept_pct: float = Field(
        description="For shots labelled gave away net or tight, how often a replay "
        "gives the same label, 0 to 100."
    )
    typical_kept_pct: float = Field(
        description="For typical shots, how often a replay keeps them typical, 0 to 100."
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


class LeaveOneOut(FitComparison):
    """Normal against left-out scores, plus how well "usual" predicts unseen shots."""

    r_squared: float = Field(
        description="Share of open net explained by position, each shot predicted "
        "by a fit that never saw it (the in-sample R² is in `NetGivenAway`)."
    )


class PoseShift(BaseModel):
    """How far scores move when the pose is taken a few frames before release."""

    model_config = ConfigDict(frozen=True)

    frames: int = Field(description="Frames before release the pose was taken.")
    r: float = Field(description="Correlation with the normal scores; 1 is identical.")
    median_change_pts: float = Field(description="Median change in a shot's score.")
    max_change_pts: float = Field(description="Largest change in a shot's score.")
    labelled: int = Field(
        description="Shots labelled gave away net or tight with the normal pose."
    )
    labels_kept: int = Field(description="How many of those keep their label.")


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
    release_sigma_ft: float = 0.0,
    seed: int = 0,
) -> NoiseCheck:
    """Rescore every usable shot with random tracking error added, many times.

    Each replay moves every joint at release by independent normal error of
    `sigma_ft` per axis (the size measured from bone-length variation) and keeps it
    above the ice. Estimated release points also move on the ice, by
    `release_sigma_ft` per axis; observed ones stay. Open net, "usual" and the
    scores are then recomputed. Reliability is 1 - (mean noise variance per shot /
    variance of the real scores): the real scores already contain tracking error,
    so this is the share of their spread that isn't noise. Errors shared by all
    joints (the whole body tracked off) are not covered.

    Args:
        cleaned: Cleaned shots with their events, from `clean_shots`.
        settings: Application settings; uses the coverage tracking error.
        replays: Number of noisy rescorings.
        sigma_ft: Joint tracking error per axis, in ft.
        release_sigma_ft: Error of estimated release points along x and y, in ft.
        seed: Random seed, so the result is reproducible.

    Returns:
        Noise per shot, reliability, and how often labels survive the noise.
    """
    usable = [c for c in cleaned if c.events.release != "unreliable"]
    estimated = np.array([c.events.release == "estimated" for c in usable])
    pucks = np.array([c.events.release_xyz for c in usable])
    poses = [
        c.shot.joints[int(np.searchsorted(c.shot.time_s, c.events.release_s))]
        for c in usable
    ]

    def scores(joint_noise: list[_Array], release_noise: _Array) -> _Array:
        moved = pucks + release_noise
        distance, angle = np.array([_position((x, y, z)) for x, y, z in moved]).T
        open_pct = np.array([
            100 - pct_covered(p, _above_ice(j + n), settings)
            for p, j, n in zip(moved, poses, joint_noise, strict=True)
        ])
        _, usual, _ = fit_usual(distance, angle, open_pct)
        return open_pct - usual

    # Separate streams: the joint noise is the same whatever the release error.
    joint_rng = np.random.default_rng(seed)
    release_rng = np.random.default_rng([seed, 1])

    def replay() -> _Array:
        release_noise = np.zeros_like(pucks)
        size = (int(estimated.sum()), 2)
        release_noise[estimated, :2] = release_rng.normal(0.0, release_sigma_ft, size)
        joint_noise = [joint_rng.normal(0.0, sigma_ft, j.shape) for j in poses]
        return scores(joint_noise, release_noise)

    real = scores([np.zeros_like(j) for j in poses], np.zeros_like(pucks))
    noisy = np.array([replay() for _ in range(replays)])

    noise_var = noisy.var(axis=0).mean()
    labelled = _label(real) != 0
    same = _label(noisy) == _label(real)
    check = NoiseCheck(
        noise_sd_pts=float(np.sqrt(noise_var)),
        reliability=float(1 - noise_var / real.var()),
        labels_kept_pct=float(100 * same[:, labelled].mean()),
        typical_kept_pct=float(100 * same[:, ~labelled].mean()),
    )
    logger.info(
        f"Tracking noise {sigma_ft} ft (estimated releases {release_sigma_ft} ft), "
        f"{replays} replays on {len(usable)} shots: "
        f"±{check.noise_sd_pts:.1f} pts, reliability {check.reliability:.2f}; "
        f"{labelled.sum()} labelled shots keep their label {check.labels_kept_pct:.0f}% "
        f"of replays, typical shots stay typical {check.typical_kept_pct:.0f}%"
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


def leave_one_out(cleaned: list[CleanShot], settings: Settings) -> LeaveOneOut:
    """Does a shot's score depend on that shot being in the fit?

    Each usable shot is scored with "usual" fitted on all the others, and compared
    with its normal score. Shots at the edge of the data pull the fit toward
    themselves the most, so they change the most.

    Args:
        cleaned: Cleaned shots with their events, from `clean_shots`.
        settings: Application settings; uses the coverage tracking error.

    Returns:
        Agreement between normal and left-out scores over all usable shots, and
        the leave-one-out R² of "usual".
    """
    distance, angle, open_pct, _ = _usable_open(cleaned, settings)
    _, usual, _ = fit_usual(distance, angle, open_pct)
    normal = open_pct - usual
    left_out = np.empty_like(normal)
    for i in range(len(open_pct)):
        rest = np.arange(len(open_pct)) != i
        a, b, c = fit_usual(distance[rest], angle[rest], open_pct[rest])[0]
        left_out[i] = open_pct[i] - (a + b * np.log(distance[i]) + c * angle[i])

    change = np.abs(left_out - normal)
    names = [
        c.shot.metadata.shot_number for c in cleaned if c.events.release != "unreliable"
    ]
    worst = int(change.argmax())
    spread = ((open_pct - open_pct.mean()) ** 2).sum()
    result = LeaveOneOut(
        shots=len(open_pct),
        r=float(np.corrcoef(normal, left_out)[0, 1]),
        max_change_pts=float(change.max()),
        r_squared=float(1 - (left_out**2).sum() / spread),
    )
    logger.info(
        f"Leave one out ({result.shots} shots): r = {result.r:.3f}, largest change "
        f"{result.max_change_pts:.1f} pts at {names[worst]} "
        f"({normal[worst]:+.1f} -> {left_out[worst]:+.1f}); R² {result.r_squared:.2f}"
    )
    return result


def pose_offset(
    cleaned: list[CleanShot], settings: Settings, frames: int = 5
) -> PoseShift:
    """Does the joints' pre-smoothing leak the post-release pose into the score?

    The organisers smooth the joints over 11 frames; if that window is centred,
    the release pose blends in up to 5 frames (0.08 s) after release. Scoring the
    pose `frames` before release, where the window ends at release, bounds that
    effect. It's an upper bound: the real pose also changes over those frames.

    Args:
        cleaned: Cleaned shots with their events, from `clean_shots`.
        settings: Application settings; uses the coverage tracking error.
        frames: How many frames before release to take the pose.

    Returns:
        Agreement between the normal and the earlier-pose scores.
    """
    distance, angle, open_pct, _ = _usable_open(cleaned, settings)
    _, _, early_pct, _ = _usable_open(cleaned, settings, frames_before=frames)
    normal = open_pct - fit_usual(distance, angle, open_pct)[1]
    early = early_pct - fit_usual(distance, angle, early_pct)[1]

    change = np.abs(early - normal)
    labelled = _label(normal) != 0
    result = PoseShift(
        frames=frames,
        r=float(np.corrcoef(normal, early)[0, 1]),
        median_change_pts=float(np.median(change)),
        max_change_pts=float(change.max()),
        labelled=int(labelled.sum()),
        labels_kept=int((_label(early) == _label(normal))[labelled].sum()),
    )
    logger.info(
        f"Pose {frames} frames before release: r = {result.r:.3f}, median change "
        f"{result.median_change_pts:.1f} pts, largest {result.max_change_pts:.1f}; "
        f"{result.labels_kept} of {result.labelled} labelled shots keep their label"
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


def _label(scores: _Array) -> npt.NDArray[np.int_]:
    """+1 gave away net, -1 tight, 0 typical."""
    return np.where(
        scores >= _CLEAR_SCORE_PTS, 1, np.where(scores <= -_CLEAR_SCORE_PTS, -1, 0)
    )


def _usable_open(
    cleaned: list[CleanShot], settings: Settings, frames_before: int = 0
) -> tuple[_Array, _Array, _Array, npt.NDArray[np.bool_]]:
    """Distance, angle, open net and "release observed" for every usable shot.

    Open net uses the pose `frames_before` frames before release (0: at release).
    """
    usable = [c for c in cleaned if c.events.release != "unreliable"]
    distance, angle = np.array([_position(c.events.release_xyz) for c in usable]).T
    open_pct = np.array([
        100
        - pct_covered(
            np.array(c.events.release_xyz),
            c.shot.joints[
                int(np.searchsorted(c.shot.time_s, c.events.release_s)) - frames_before
            ],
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
