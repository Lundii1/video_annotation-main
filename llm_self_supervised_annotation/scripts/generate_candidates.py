#!/usr/bin/env python3
"""Detect actionness peaks from track features and produce candidate windows.

Reads per-frame track features from parquet sidecars, computes a composite
actionness score, finds peaks, generates time-windows around them, and
writes candidate JSON files ready for the LLM labeling pipeline.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

PROJECT_ROOT = Path(__file__).resolve().parent.parent

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Actionness computation
# ---------------------------------------------------------------------------

def _min_max_normalize(arr: np.ndarray) -> np.ndarray:
    """Normalize *arr* to [0, 1] via min-max scaling.

    Returns zeros when min == max (constant signal).
    """
    arr = np.nan_to_num(arr.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = np.nanmin(arr), np.nanmax(arr)
    if hi - lo < 1e-12:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - lo) / (hi - lo)


def compute_actionness(df: pd.DataFrame) -> np.ndarray:
    """Return a per-frame actionness score in [0, 1].

    Components (weight):
        acceleration sum  (0.25)
        direction change   (0.15)
        closing speed      (0.20)
        iou                (0.20)
        area delta sum     (0.10)
        near contact       (0.10)

    Each component is min-max normalized over the full video before the
    weighted sum is computed.
    """
    accel = (df["p0_acceleration"].values + df["p1_acceleration"].values)
    dir_chg = (
        df["p0_direction_change_deg"].values
        + df["p1_direction_change_deg"].values
    )
    closing = np.clip(df["closing_speed"].values, 0, None)
    iou = df["iou"].values
    area_d = (
        np.abs(df["p0_area_delta"].values)
        + np.abs(df["p1_area_delta"].values)
    )
    contact = df["near_contact"].astype(float).values

    score = (
        _min_max_normalize(accel) * 0.25
        + _min_max_normalize(dir_chg) * 0.15
        + _min_max_normalize(closing) * 0.20
        + _min_max_normalize(iou) * 0.20
        + _min_max_normalize(area_d) * 0.10
        + _min_max_normalize(contact) * 0.10
    )
    return np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _point(frame_df: pd.DataFrame, name: str, *, min_conf: float = 0.15) -> tuple[float, float] | None:
    rows = frame_df[frame_df["keypoint_name"] == name]
    if rows.empty:
        return None
    row = rows.iloc[0]
    if not bool(row.get("detected")) or float(row.get("confidence", 0.0)) < min_conf:
        return None
    x = row.get("x")
    y = row.get("y")
    if not _finite(x) or not _finite(y):
        return None
    return float(x), float(y)


def _bbox_dims(frame_df: pd.DataFrame) -> tuple[float, float, float, float, float, float] | None:
    if frame_df.empty:
        return None
    row = frame_df.iloc[0]
    values = [row.get(f"bbox_{suffix}") for suffix in ("x1", "y1", "x2", "y2")]
    if not all(_finite(v) for v in values):
        return None
    x1, y1, x2, y2 = [float(v) for v in values]
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2, x2 - x1, y2 - y1


def _distance_norm(
    a: tuple[float, float],
    b: tuple[float, float],
    normalizer: float,
) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1]) / max(normalizer, 1.0)


def _line_angle(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))


def _angle_delta(a: float | None, b: float | None) -> float:
    if a is None or b is None:
        return 0.0
    return min(abs(((a - b + 90.0) % 180.0) - 90.0), 90.0)


def _pose_frame_score(
    pose_df: pd.DataFrame,
    *,
    frame: int,
    previous: dict[int, dict[str, Any]],
    keypoint_confidence: float = 0.15,
) -> float:
    frame_scores: list[float] = []
    people = {
        person: pose_df[(pose_df["frame"] == frame) & (pose_df["person"] == person)]
        for person in (0, 1)
    }
    for person in (0, 1):
        sub = people[person]
        opp = people[1 - person]
        dims = _bbox_dims(sub)
        if dims is None:
            continue
        _x1, _y1, _x2, _y2, _bw, bh = dims
        left_shoulder = _point(sub, "left_shoulder", min_conf=keypoint_confidence)
        right_shoulder = _point(sub, "right_shoulder", min_conf=keypoint_confidence)
        left_wrist = _point(sub, "left_wrist", min_conf=keypoint_confidence)
        right_wrist = _point(sub, "right_wrist", min_conf=keypoint_confidence)

        wrist_extensions = []
        if left_wrist and left_shoulder:
            wrist_extensions.append(_distance_norm(left_wrist, left_shoulder, bh))
        if right_wrist and right_shoulder:
            wrist_extensions.append(_distance_norm(right_wrist, right_shoulder, bh))
        extension = max(wrist_extensions, default=0.0)

        wrist_motion = 0.0
        prev = previous.get(person, {})
        for key, wrist in (("left_wrist", left_wrist), ("right_wrist", right_wrist)):
            prev_wrist = prev.get(key)
            if wrist and prev_wrist:
                wrist_motion = max(wrist_motion, _distance_norm(wrist, prev_wrist, bh))

        shoulder_angle = None
        if left_shoulder and right_shoulder:
            shoulder_angle = _line_angle(left_shoulder, right_shoulder)
        shoulder_change = _angle_delta(shoulder_angle, prev.get("shoulder_angle")) / 45.0

        opp_dims = _bbox_dims(opp)
        opp_targets = []
        for name in ("nose", "left_eye", "right_eye", "left_shoulder", "right_shoulder", "left_hip", "right_hip"):
            target = _point(opp, name, min_conf=keypoint_confidence)
            if target:
                opp_targets.append(target)
        wrist_points = [point for point in (left_wrist, right_wrist) if point]
        proximity = 0.0
        if opp_dims and opp_targets and wrist_points:
            normalizer = opp_dims[5]
            min_distance = min(
                _distance_norm(wrist, target, normalizer)
                for wrist in wrist_points
                for target in opp_targets
            )
            proximity = max(0.0, (0.35 - min_distance) / 0.35)

        previous[person] = {
            "left_wrist": left_wrist,
            "right_wrist": right_wrist,
            "shoulder_angle": shoulder_angle,
        }
        score = (
            min(extension, 1.2) * 0.30
            + min(wrist_motion, 1.0) * 0.30
            + min(shoulder_change, 1.0) * 0.20
            + min(proximity, 1.0) * 0.20
        )
        frame_scores.append(score)
    return max(frame_scores, default=0.0)


def compute_pose_punchness(
    pose_path: Path,
    *,
    total_frames: int,
    keypoint_confidence: float = 0.15,
) -> np.ndarray:
    if not pose_path.exists():
        logger.info("Pose keypoint sidecar not found; using bbox motion only for candidates.")
        return np.zeros(total_frames, dtype=np.float64)
    pose_df = pd.read_parquet(pose_path)
    if pose_df.empty or "frame" not in pose_df:
        return np.zeros(total_frames, dtype=np.float64)

    frame_scores: dict[int, float] = {}
    previous: dict[int, dict[str, Any]] = {}
    for frame in sorted(int(value) for value in pose_df["frame"].dropna().unique()):
        if 0 <= frame < total_frames:
            frame_scores[frame] = _pose_frame_score(
                pose_df,
                frame=frame,
                previous=previous,
                keypoint_confidence=keypoint_confidence,
            )
    if not frame_scores:
        return np.zeros(total_frames, dtype=np.float64)

    known_frames = np.array(sorted(frame_scores), dtype=np.float64)
    known_scores = np.array([frame_scores[int(frame)] for frame in known_frames], dtype=np.float64)
    dense = np.interp(
        np.arange(total_frames, dtype=np.float64),
        known_frames,
        known_scores,
        left=0.0,
        right=0.0,
    )
    return _min_max_normalize(gaussian_filter1d(dense, sigma=2))


# ---------------------------------------------------------------------------
# Window helpers
# ---------------------------------------------------------------------------

def _merge_windows(
    windows: list[tuple[int, int]],
    gap: int,
) -> list[tuple[int, int]]:
    """Merge windows that are closer than *gap* frames apart.

    Windows must be sorted by start frame on entry.
    """
    if not windows:
        return []
    merged: list[tuple[int, int]] = [windows[0]]
    for start, end in windows[1:]:
        prev_start, prev_end = merged[-1]
        if start - prev_end <= gap:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _clamp_duration(
    start: int,
    end: int,
    min_len: int,
    max_len: int,
    peak: int,
    total_frames: int,
) -> tuple[int, int]:
    """Adjust window length to satisfy *min_len* <= duration <= *max_len*.

    If too short, expand symmetrically around the midpoint.
    If too long, shrink to *max_len* centered on *peak*.
    Final result is clamped to [0, total_frames - 1].
    """
    duration = end - start + 1
    if duration < min_len:
        deficit = min_len - duration
        expand_left = deficit // 2
        expand_right = deficit - expand_left
        start -= expand_left
        end += expand_right
    elif duration > max_len:
        half = max_len // 2
        start = peak - half
        end = start + max_len - 1
    # Clamp to valid range
    start = max(0, start)
    end = min(total_frames - 1, end)
    return start, end


# ---------------------------------------------------------------------------
# Candidate generation
# ---------------------------------------------------------------------------

def _context_window(
    *,
    peak: int,
    fps: float,
    total_frames: int,
) -> tuple[int, int]:
    half_context = max(1, int(round(fps * 2.5)))
    return max(0, peak - half_context), min(total_frames - 1, peak + half_context)


def _temporal_iou(a: dict[str, Any], b: dict[str, Any]) -> float:
    inter_start = max(int(a["start_frame"]), int(b["start_frame"]))
    inter_end = min(int(a["end_frame"]), int(b["end_frame"]))
    intersection = max(0, inter_end - inter_start + 1)
    len_a = int(a["end_frame"]) - int(a["start_frame"]) + 1
    len_b = int(b["end_frame"]) - int(b["start_frame"]) + 1
    union = len_a + len_b - intersection
    return intersection / union if union > 0 else 0.0


def _dedupe_candidates(candidates: list[dict[str, Any]], iou_threshold: float) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for candidate in sorted(candidates, key=lambda c: c["peak_actionness"], reverse=True):
        if all(_temporal_iou(candidate, existing) <= iou_threshold for existing in kept):
            kept.append(candidate)
    return kept


def generate_action_candidates(
    punchness: np.ndarray,
    context_actionness: np.ndarray,
    fps: float,
    total_frames: int,
    max_action: int,
) -> list[dict[str, Any]]:
    """Find short punch-focused proposals from bbox motion and dense pose."""
    punchness = np.nan_to_num(punchness, nan=0.0, posinf=0.0, neginf=0.0)
    peak_distance = max(1, int(round(fps * 0.35)))
    nonzero = punchness[punchness > 0]
    height = 0.12 if nonzero.size == 0 else max(0.12, float(np.quantile(nonzero, 0.55)))
    prominence = max(0.02, float(np.std(punchness) * 0.20))
    peaks, _properties = find_peaks(
        punchness,
        distance=peak_distance,
        height=height,
        prominence=prominence,
    )

    if len(peaks) == 0:
        ranked = np.argsort(punchness)[::-1]
        selected: list[int] = []
        for idx in ranked:
            if len(selected) >= max_action:
                break
            if punchness[idx] <= 0:
                break
            if all(abs(int(idx) - p) >= peak_distance for p in selected):
                selected.append(int(idx))
        peaks = np.array(sorted(selected), dtype=np.int64)

    if len(peaks) == 0:
        logger.warning("No punch proposals found.")
        return []

    pre_frames = max(1, int(round(fps * 0.35)))
    post_frames = max(1, int(round(fps * 0.65)))
    min_len = max(1, int(round(fps * 0.8)))
    max_len = max(min_len, int(round(fps * 1.2)))

    candidates: list[dict[str, Any]] = []
    for peak in peaks:
        peak = int(peak)
        start = max(0, peak - pre_frames)
        end = min(total_frames - 1, peak + post_frames)
        final_start, final_end = _clamp_duration(start, end, min_len, max_len, peak, total_frames)
        context_start, context_end = _context_window(
            peak=peak,
            fps=fps,
            total_frames=total_frames,
        )
        candidates.append({
            "start_frame": final_start,
            "end_frame": final_end,
            "context_start_frame": context_start,
            "context_end_frame": context_end,
            "peak_frame": peak,
            "peak_actionness": float(punchness[peak]),
            "peak_context_actionness": float(context_actionness[peak]) if peak < len(context_actionness) else 0.0,
            "is_background": False,
            "proposal_type": "punch",
        })

    candidates = _dedupe_candidates(candidates, iou_threshold=0.65)
    candidates.sort(key=lambda c: c["peak_actionness"], reverse=True)
    selected = candidates[:max_action]
    selected.sort(key=lambda c: (c["start_frame"], c["end_frame"]))
    return selected


def generate_background_candidates(
    actionness: np.ndarray,
    fps: float,
    total_frames: int,
    max_background: int,
    action_candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Sample low-actionness regions as background candidates."""
    if max_background <= 0:
        return []
    win_len = max(1, int(fps * 2.5))

    # Create mask of frames covered by action candidates
    action_mask = np.zeros(total_frames, dtype=bool)
    for c in action_candidates:
        action_mask[c["start_frame"]: c["end_frame"] + 1] = True

    possible_bg_windows = []
    # Use non-overlapping steps
    step = win_len
    for s in range(0, total_frames - win_len + 1, step):
        e = s + win_len - 1
        # Check if overlaps with any action candidate
        if action_mask[s:e+1].any():
            continue
        # Average actionness of this window
        avg_act = float(np.mean(actionness[s:e+1]))
        possible_bg_windows.append((s, e, avg_act))

    if not possible_bg_windows:
        logger.warning("No non-overlapping background windows found.")
        return []

    # Sort by average actionness ascending (lowest actionness first)
    possible_bg_windows.sort(key=lambda x: x[2])

    candidates = []
    for s, e, avg_act in possible_bg_windows[:max_background]:
        mid = (s + e) // 2
        candidates.append({
            "start_frame": s,
            "end_frame": e,
            "context_start_frame": s,
            "context_end_frame": e,
            "peak_frame": mid,
            "peak_actionness": float(actionness[mid]),
            "is_background": True,
            "proposal_type": "background",
        })

    logger.debug("Found %d background candidates with lowest average actionness", len(candidates))
    return candidates




# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def process_video(
    video_cfg: dict[str, Any],
    sidecars_dir: Path,
    max_action: int,
    max_background: int,
) -> list[dict[str, Any]]:
    """Generate candidates for a single video and save to JSON."""
    video_name: str = video_cfg["video_name"]
    fps: float = float(video_cfg["fps"])
    total_frames: int = int(video_cfg["total_frames"])

    tracks_path = sidecars_dir / f"{video_name}_tracks.parquet"
    if not tracks_path.exists():
        logger.error("Track file not found: %s", tracks_path)
        return []

    df = pd.read_parquet(tracks_path)
    logger.info(
        "Loaded %d rows from %s (fps=%.1f, total_frames=%d)",
        len(df), tracks_path.name, fps, total_frames,
    )

    # Actionness
    raw_actionness = compute_actionness(df)
    actionness = gaussian_filter1d(raw_actionness, sigma=5)
    actionness = np.nan_to_num(actionness, nan=0.0, posinf=0.0, neginf=0.0)

    # Normalize smoothed actionness to [0, 1]
    a_min, a_max = actionness.min(), actionness.max()
    if a_max - a_min > 1e-12:
        actionness = (actionness - a_min) / (a_max - a_min)
    else:
        actionness = np.zeros_like(actionness)

    pose_path = sidecars_dir / f"{video_name}_pose_keypoints.parquet"
    pose_punchness = compute_pose_punchness(pose_path, total_frames=total_frames)
    combined_punchness = _min_max_normalize(actionness) * 0.35 + pose_punchness * 0.65
    combined_punchness = _min_max_normalize(gaussian_filter1d(combined_punchness, sigma=2))

    # Punch-focused action candidates
    action_cands = generate_action_candidates(
        combined_punchness, actionness, fps, total_frames, max_action
    )
    # Background candidates
    bg_cands = generate_background_candidates(
        actionness, fps, total_frames, max_background, action_cands
    )

    # Combine and assign IDs
    all_cands = action_cands + bg_cands
    short_id = video_name[:5]
    for idx, cand in enumerate(all_cands, start=1):
        cand["candidate_id"] = f"{short_id}_c{idx:03d}"
        cand["video_name"] = video_name
        cand["start_sec"] = round(cand["start_frame"] / fps, 2)
        cand["end_sec"] = round(cand["end_frame"] / fps, 2)
        cand["peak_actionness"] = round(cand["peak_actionness"], 4)

    # Reorder keys to match schema and cast to native Python types
    ordered: list[dict[str, Any]] = []
    for c in all_cands:
        ordered.append({
            "candidate_id": str(c["candidate_id"]),
            "video_name": str(c["video_name"]),
            "start_frame": int(c["start_frame"]),
            "end_frame": int(c["end_frame"]),
            "start_sec": float(c["start_sec"]),
            "end_sec": float(c["end_sec"]),
            "context_start_frame": int(c.get("context_start_frame", c["start_frame"])),
            "context_end_frame": int(c.get("context_end_frame", c["end_frame"])),
            "peak_frame": int(c["peak_frame"]),
            "peak_actionness": float(np.nan_to_num(c["peak_actionness"], nan=0.0)),
            "peak_context_actionness": float(np.nan_to_num(c.get("peak_context_actionness", 0.0), nan=0.0)),
            "is_background": bool(c["is_background"]),
            "proposal_type": str(c.get("proposal_type", "punch")),
        })

    # Save
    out_path = sidecars_dir / f"{video_name}_candidates.json"
    out_path.write_text(json.dumps(ordered, indent=2, allow_nan=False), encoding="utf-8")
    logger.info(
        "Saved %d candidates (%d action, %d bg) → %s",
        len(ordered), len(action_cands), len(bg_cands), out_path.name,
    )
    return ordered


def main() -> None:
    """Entry point: parse args, load config, process each video."""
    parser = argparse.ArgumentParser(
        description="Generate action/background candidate windows from track features.",
    )
    parser.add_argument(
        "--videos-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "pilot_videos.json",
        help="Path to the video manifest JSON.",
    )
    parser.add_argument(
        "--max-action",
        type=int,
        default=48,
        help="Maximum number of punch candidates per video (default: 48).",
    )
    parser.add_argument(
        "--max-background",
        type=int,
        default=0,
        help="Maximum number of background candidates per video (default: 0).",
    )
    parser.add_argument(
        "--video-name",
        type=str,
        default=None,
        help="Process only the video with this slug name (optional filter).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    config_path = args.videos_config
    if not config_path.exists():
        logger.error("Config not found: %s", config_path)
        return

    videos: list[dict[str, Any]] = json.loads(
        config_path.read_text(encoding="utf-8")
    )
    if not videos:
        logger.warning("pilot_videos.json is empty — nothing to process.")
        return

    if args.video_name:
        videos = [v for v in videos if v["video_name"] == args.video_name]
        if not videos:
            logger.error("No video with video_name=%r found.", args.video_name)
            return

    sidecars_dir = PROJECT_ROOT / "data" / "sidecars"
    sidecars_dir.mkdir(parents=True, exist_ok=True)

    total_candidates = 0
    for vcfg in videos:
        cands = process_video(
            vcfg, sidecars_dir, args.max_action, args.max_background
        )
        total_candidates += len(cands)

    logger.info(
        "Done — generated %d total candidates across %d video(s).",
        total_candidates, len(videos),
    )


if __name__ == "__main__":
    main()
