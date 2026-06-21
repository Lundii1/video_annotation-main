#!/usr/bin/env python3
"""Build rich evidence packets from track data for each candidate window.

For every candidate produced by ``generate_candidates.py``, this script
slices the tracks parquet, extracts per-person and interaction feature
arrays, computes summary statistics, and writes batched JSON files ready
for the LLM labeling prompt.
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent

logger = logging.getLogger(__name__)

# Amount of context frames to add on each side of the candidate window
_CONTEXT_PAD = 5


# ---------------------------------------------------------------------------
# Numpy / pandas → native Python helpers
# ---------------------------------------------------------------------------

def _to_native(obj: Any) -> Any:
    """Recursively convert numpy/pandas types to JSON-safe Python types."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        value = float(obj)
        return round(value, 2) if math.isfinite(value) else None
    if isinstance(obj, float):
        return round(obj, 2) if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_to_native(v) for v in obj]
    if isinstance(obj, (pd.Timestamp,)):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_native(v) for v in obj]
    return obj


def _round_list(values: list[Any], ndigits: int = 2) -> list[Any]:
    """Round every numeric value in *values* to *ndigits* decimal places."""
    out: list[Any] = []
    for v in values:
        if isinstance(v, float):
            out.append(round(v, ndigits) if math.isfinite(v) else None)
        elif isinstance(v, (np.floating,)):
            value = float(v)
            out.append(round(value, ndigits) if math.isfinite(value) else None)
        else:
            out.append(v)
    return out


# ---------------------------------------------------------------------------
# Area-trend classification
# ---------------------------------------------------------------------------

def _area_trend(area_series: np.ndarray) -> str:
    """Classify net area change as ``'growing'``, ``'shrinking'``, or ``'stable'``.

    Thresholds are based on the absolute magnitude of the net change
    relative to the mean area.
    """
    clean = np.asarray(area_series, dtype=float)
    clean = clean[np.isfinite(clean)]
    if len(clean) < 2:
        return "stable"
    net_change = float(clean[-1] - clean[0])
    mean_area = float(np.mean(clean))
    if mean_area < 1e-6:
        return "stable"
    ratio = abs(net_change) / mean_area
    if ratio < 0.05:
        return "stable"
    return "growing" if net_change > 0 else "shrinking"


def _safe_nanmax(values: np.ndarray) -> float | None:
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]
    if clean.size == 0:
        return None
    return round(float(np.max(clean)), 2)


def _safe_nanmean(values: np.ndarray) -> float | None:
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]
    if clean.size == 0:
        return None
    return round(float(np.mean(clean)), 2)


def _safe_nanmin(values: np.ndarray) -> float | None:
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]
    if clean.size == 0:
        return None
    return round(float(np.min(clean)), 2)


# ---------------------------------------------------------------------------
# Build a single evidence packet
# ---------------------------------------------------------------------------

def build_evidence_packet(
    candidate: dict[str, Any],
    df: pd.DataFrame,
    total_frames: int,
    pose_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the evidence dict for one candidate window.

    Parameters
    ----------
    candidate:
        A candidate dict (from ``_candidates.json``).
    df:
        Full tracks DataFrame for the video.
    total_frames:
        Total number of frames in the video.

    Returns
    -------
    dict
        Evidence packet matching the schema in the spec.
    """
    start = candidate["start_frame"]
    end = candidate["end_frame"]

    # Context range: punch candidates may carry a broader 2-5s context range.
    ctx_start = max(0, int(candidate.get("context_start_frame", start - _CONTEXT_PAD)))
    ctx_end = min(total_frames - 1, int(candidate.get("context_end_frame", end + _CONTEXT_PAD)))

    # Slice tracks to context range.  Assume "frame" column exists.
    mask = (df["frame"] >= ctx_start) & (df["frame"] <= ctx_end)
    ctx_df = df.loc[mask].copy().sort_values("frame").reset_index(drop=True)

    if ctx_df.empty:
        logger.warning(
            "No track rows for candidate %s [%d–%d]",
            candidate.get("candidate_id", "?"), ctx_start, ctx_end,
        )
        return {}

    frames = ctx_df["frame"].tolist()

    # --- Per-person features ---
    person_keys = {}
    for pid in (0, 1):
        prefix = f"p{pid}_"
        person_keys[f"person_{pid}"] = {
            "frames": frames,
            "cx": _round_list(ctx_df[f"{prefix}cx"].tolist()),
            "cy": _round_list(ctx_df[f"{prefix}cy"].tolist()),
            "area": _round_list(ctx_df[f"{prefix}area"].tolist()),
            "velocity": _round_list(ctx_df[f"{prefix}velocity"].tolist()),
            "acceleration": _round_list(ctx_df[f"{prefix}acceleration"].tolist()),
            "direction_change_deg": _round_list(
                ctx_df[f"{prefix}direction_change_deg"].tolist()
            ),
            "area_delta": _round_list(ctx_df[f"{prefix}area_delta"].tolist()),
        }

    # --- Interaction features ---
    interaction = {
        "fighter_distance": _round_list(ctx_df["fighter_distance"].tolist()),
        "closing_speed": _round_list(ctx_df["closing_speed"].tolist()),
        "iou": _round_list(ctx_df["iou"].tolist()),
        "near_contact": ctx_df["near_contact"].astype(bool).tolist(),
    }

    # --- Summary statistics ---
    summary: dict[str, Any] = {}
    for pid in (0, 1):
        prefix = f"p{pid}_"
        accel_vals = ctx_df[f"{prefix}acceleration"].values
        vel_vals = ctx_df[f"{prefix}velocity"].values
        dir_vals = ctx_df[f"{prefix}direction_change_deg"].values
        area_vals = ctx_df[f"{prefix}area"].values

        summary[f"person_{pid}_peak_accel"] = _safe_nanmax(accel_vals)
        summary[f"person_{pid}_mean_velocity"] = _safe_nanmean(vel_vals)
        summary[f"person_{pid}_max_dir_change"] = _safe_nanmax(dir_vals)
        summary[f"person_{pid}_area_trend"] = _area_trend(area_vals)

    summary["min_distance"] = _safe_nanmin(ctx_df["fighter_distance"].values)
    summary["max_closing_speed"] = _safe_nanmax(ctx_df["closing_speed"].values)
    summary["max_iou"] = _safe_nanmax(ctx_df["iou"].values)
    summary["near_contact_count"] = int(ctx_df["near_contact"].astype(bool).sum())

    # --- Assemble packet ---
    packet: dict[str, Any] = {
        "candidate_id": candidate["candidate_id"],
        "video_name": candidate["video_name"],
        "start_frame": start,
        "end_frame": end,
        "start_sec": candidate["start_sec"],
        "end_sec": candidate["end_sec"],
        "is_background": candidate["is_background"],
        "proposal_type": candidate.get("proposal_type", "punch"),
        "peak_frame": candidate.get("peak_frame"),
        "peak_actionness": candidate.get("peak_actionness"),
        "peak_context_actionness": candidate.get("peak_context_actionness"),
        "context_frames": [ctx_start, ctx_end],
        "person_0": person_keys["person_0"],
        "person_1": person_keys["person_1"],
        "interaction": interaction,
        "summary": summary,
        "pose_summary": pose_summary or {
            "available": False,
            "warnings": ["pose_summary_missing"],
        },
    }
    return _to_native(packet)


# ---------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------

def _batch_list(items: list[Any], size: int) -> list[list[Any]]:
    """Split *items* into sublists of at most *size* elements."""
    return [items[i: i + size] for i in range(0, len(items), size)]


def _load_pose_summaries(video_name: str, sidecars_dir: Path) -> dict[str, dict[str, Any]]:
    """Load per-candidate pose summaries, if the pose stage has run."""
    pose_path = sidecars_dir / f"{video_name}_pose_summary.json"
    if not pose_path.exists():
        logger.warning("Pose summary not found for %s; evidence will be bbox-only.", video_name)
        return {}
    try:
        rows = json.loads(pose_path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        logger.warning("Pose summary is invalid JSON for %s: %s", video_name, exc)
        return {}
    if not isinstance(rows, list):
        logger.warning("Pose summary must be a list for %s: %s", video_name, pose_path)
        return {}
    summaries: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        candidate_id = str(row.get("candidate_id", ""))
        pose = row.get("pose")
        if candidate_id and isinstance(pose, dict):
            summaries[candidate_id] = pose
    return summaries


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def process_video(
    video_cfg: dict[str, Any],
    sidecars_dir: Path,
    batch_size: int,
) -> int:
    """Build evidence packets for every candidate of one video.

    Returns the number of packets created.
    """
    video_name: str = video_cfg["video_name"]
    total_frames: int = int(video_cfg["total_frames"])

    # Load candidates
    cands_path = sidecars_dir / f"{video_name}_candidates.json"
    if not cands_path.exists():
        logger.error("Candidates file not found: %s", cands_path)
        return 0

    candidates: list[dict[str, Any]] = json.loads(
        cands_path.read_text(encoding="utf-8")
    )
    if not candidates:
        logger.warning("No candidates in %s — skipping.", cands_path.name)
        return 0

    # Load tracks
    tracks_path = sidecars_dir / f"{video_name}_tracks.parquet"
    if not tracks_path.exists():
        logger.error("Track file not found: %s", tracks_path)
        return 0
    df = pd.read_parquet(tracks_path)
    pose_summaries = _load_pose_summaries(video_name, sidecars_dir)

    # Build packets
    packets: list[dict[str, Any]] = []
    for cand in candidates:
        candidate_id = str(cand.get("candidate_id", ""))
        pkt = build_evidence_packet(
            cand,
            df,
            total_frames,
            pose_summary=pose_summaries.get(candidate_id),
        )
        if pkt:
            packets.append(pkt)

    if not packets:
        logger.warning("No evidence packets produced for %s.", video_name)
        return 0

    # Batch and save
    for old_batch in sidecars_dir.glob(f"{video_name}_evidence_batch_*.json"):
        old_batch.unlink()

    batches = _batch_list(packets, batch_size)
    for batch_idx, batch in enumerate(batches, start=1):
        out_path = sidecars_dir / f"{video_name}_evidence_batch_{batch_idx:03d}.json"
        out_path.write_text(json.dumps(batch, indent=2, allow_nan=False), encoding="utf-8")
        logger.info(
            "Saved batch %d/%d (%d packets) → %s",
            batch_idx, len(batches), len(batch), out_path.name,
        )

    logger.info(
        "Video %s: %d packets in %d batch(es).",
        video_name, len(packets), len(batches),
    )
    return len(packets)


def main() -> None:
    """Entry point: parse args, load config, build evidence for each video."""
    parser = argparse.ArgumentParser(
        description="Build evidence packets from track data for each candidate window.",
    )
    parser.add_argument(
        "--videos-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "pilot_videos.json",
        help="Path to the video manifest JSON.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Number of evidence packets per output JSON batch (default: 10).",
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
    if not sidecars_dir.exists():
        logger.error("Sidecars directory does not exist: %s", sidecars_dir)
        return

    total_packets = 0
    total_batches = 0
    for vcfg in videos:
        n = process_video(vcfg, sidecars_dir, args.batch_size)
        total_packets += n
        total_batches += math.ceil(n / args.batch_size) if n else 0

    logger.info(
        "Done — %d total evidence packets in %d batch(es) across %d video(s).",
        total_packets, total_batches, len(videos),
    )


if __name__ == "__main__":
    main()
