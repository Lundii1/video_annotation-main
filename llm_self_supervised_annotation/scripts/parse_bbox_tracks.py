#!/usr/bin/env python3
"""parse_bbox_tracks.py – Parse XML bbox annotations into per-frame parquet tables.

For each video listed in ``configs/pilot_videos.json`` this script:

1. Parses the companion ``.xml`` keyframe file.
2. Builds a dense per-frame DataFrame with bbox coordinates, centres, and area
   for up to two persons (``p0`` / ``p1``).
3. Linearly interpolates missing frames (between known keyframes only).
4. Computes derived motion and interaction features:
   velocity, acceleration, direction-change angle, area-delta,
   fighter distance, closing speed, IoU, and near-contact flag.
5. Saves each table to ``data/sidecars/{video_name}_tracks.parquet``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Path anchors
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "pilot_videos.json"
SIDECAR_DIR: Path = PROJECT_ROOT / "data" / "sidecars"

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# XML parsing
# ---------------------------------------------------------------------------

def _parse_bbox(bbox_str: str) -> tuple[float, float, float, float, float]:
    """Parse a space-separated bbox string ``"x1 y1 x2 y2 conf"``."""
    parts = bbox_str.strip().split()
    x1, y1, x2, y2 = float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])
    conf = float(parts[4]) if len(parts) > 4 else 1.0
    return x1, y1, x2, y2, conf


def parse_xml(xml_path: Path) -> dict[int, dict[int, tuple[float, float, float, float]]]:
    """Parse the keyframe XML and return raw bbox data.

    Returns
    -------
    dict[int, dict[int, tuple]]
        Mapping ``frame_idx -> {person_id: (x1, y1, x2, y2)}``.
        ``person_id`` is 0-based (XML personID 1 → 0, personID 2 → 1).
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    frames: dict[int, dict[int, tuple[float, float, float, float]]] = {}
    for kf in root.iter("keyframe"):
        frame_idx = int(kf.get("key", "-1"))
        if frame_idx < 0:
            continue
        persons: dict[int, tuple[float, float, float, float]] = {}
        for key_el in kf.iter("key"):
            pid_raw = key_el.get("personID")
            bbox_raw = key_el.get("bbox")
            if pid_raw is None or bbox_raw is None:
                continue
            pid = int(pid_raw) - 1  # 0-based
            x1, y1, x2, y2, _conf = _parse_bbox(bbox_raw)
            persons[pid] = (x1, y1, x2, y2)
        frames[frame_idx] = persons
    return frames


# ---------------------------------------------------------------------------
# DataFrame construction
# ---------------------------------------------------------------------------

_PERSON_IDS = [0, 1]  # p0, p1

_BBOX_COLS = ["x1", "y1", "x2", "y2"]
_CENTER_COLS = ["cx", "cy"]
_AREA_COL = "area"
_PRESENT_COL = "present"


def _col(pid: int, suffix: str) -> str:
    """Column name helper: e.g. ``p0_x1``."""
    return f"p{pid}_{suffix}"


def build_raw_dataframe(
    frames: dict[int, dict[int, tuple[float, float, float, float]]],
) -> pd.DataFrame:
    """Create a dense DataFrame from sparse keyframe data.

    One row per frame index from 0 to the maximum observed keyframe key
    (inclusive).  Columns for each person include bbox coordinates, centre,
    area, and a ``present`` flag.
    """
    if not frames:
        return pd.DataFrame()

    max_frame = max(frames.keys())
    n_frames = max_frame + 1

    # Pre-allocate arrays
    data: dict[str, np.ndarray] = {"frame": np.arange(n_frames, dtype=np.int32)}

    for pid in _PERSON_IDS:
        for bc in _BBOX_COLS:
            data[_col(pid, bc)] = np.full(n_frames, np.nan, dtype=np.float64)
        data[_col(pid, _PRESENT_COL)] = np.zeros(n_frames, dtype=bool)

    # Fill from parsed data
    for fidx, persons in frames.items():
        for pid in _PERSON_IDS:
            if pid in persons:
                x1, y1, x2, y2 = persons[pid]
                data[_col(pid, "x1")][fidx] = x1
                data[_col(pid, "y1")][fidx] = y1
                data[_col(pid, "x2")][fidx] = x2
                data[_col(pid, "y2")][fidx] = y2
                data[_col(pid, _PRESENT_COL)][fidx] = True

    df = pd.DataFrame(data)

    # Compute centres and area from raw bbox
    for pid in _PERSON_IDS:
        x1c = _col(pid, "x1")
        y1c = _col(pid, "y1")
        x2c = _col(pid, "x2")
        y2c = _col(pid, "y2")
        df[_col(pid, "cx")] = (df[x1c] + df[x2c]) / 2.0
        df[_col(pid, "cy")] = (df[y1c] + df[y2c]) / 2.0
        df[_col(pid, "area")] = (df[x2c] - df[x1c]) * (df[y2c] - df[y1c])

    return df


# ---------------------------------------------------------------------------
# Interpolation (between known keyframes only – no extrapolation)
# ---------------------------------------------------------------------------

def _interpolate_person(df: pd.DataFrame, pid: int) -> pd.DataFrame:
    """Linearly interpolate bbox and derived columns for a given person.

    Only fills gaps *between* the first and last known keyframe for this
    person – i.e., ``limit_direction='both'`` with ``limit_area='inside'``.
    """
    cols = [_col(pid, c) for c in _BBOX_COLS + _CENTER_COLS + [_AREA_COL]]
    for col in cols:
        df[col] = df[col].interpolate(method="linear", limit_area="inside")
    return df


# ---------------------------------------------------------------------------
# Derived feature computation (vectorised)
# ---------------------------------------------------------------------------

def _compute_velocity(df: pd.DataFrame, pid: int) -> pd.Series:
    """Euclidean displacement of centre from frame N-1 to N."""
    dcx = df[_col(pid, "cx")].diff()
    dcy = df[_col(pid, "cy")].diff()
    return np.sqrt(dcx**2 + dcy**2)


def _compute_acceleration(velocity: pd.Series) -> pd.Series:
    """|velocity[N] - velocity[N-1]|."""
    return velocity.diff().abs()


def _compute_direction_change(df: pd.DataFrame, pid: int) -> pd.Series:
    """Angle (degrees) between consecutive velocity vectors.

    Uses ``np.arctan2`` on the cross-product and dot-product of successive
    displacement vectors.  Returns 0.0 when either vector is zero.
    """
    dcx = df[_col(pid, "cx")].diff()
    dcy = df[_col(pid, "cy")].diff()

    # Shifted displacement vectors (N-1 vs N)
    dcx_prev = dcx.shift(1)
    dcy_prev = dcy.shift(1)

    cross = dcx_prev * dcy - dcy_prev * dcx
    dot = dcx_prev * dcx + dcy_prev * dcy

    angle_rad = np.arctan2(cross, dot)
    angle_deg = np.abs(np.degrees(angle_rad))

    # Zero out where either vector has zero magnitude
    mag_curr = np.sqrt(dcx**2 + dcy**2)
    mag_prev = np.sqrt(dcx_prev**2 + dcy_prev**2)
    zero_mask = (mag_curr < 1e-9) | (mag_prev < 1e-9)
    angle_deg = angle_deg.where(~zero_mask, 0.0)

    return angle_deg


def _compute_iou_vectorised(df: pd.DataFrame) -> pd.Series:
    """Compute IoU between p0 and p1 bboxes for every frame.

    Returns 0.0 for non-overlapping or missing boxes.
    """
    x1_a, y1_a = df["p0_x1"].values, df["p0_y1"].values
    x2_a, y2_a = df["p0_x2"].values, df["p0_y2"].values
    x1_b, y1_b = df["p1_x1"].values, df["p1_y1"].values
    x2_b, y2_b = df["p1_x2"].values, df["p1_y2"].values

    inter_x1 = np.maximum(x1_a, x1_b)
    inter_y1 = np.maximum(y1_a, y1_b)
    inter_x2 = np.minimum(x2_a, x2_b)
    inter_y2 = np.minimum(y2_a, y2_b)

    inter_w = np.clip(inter_x2 - inter_x1, 0, None)
    inter_h = np.clip(inter_y2 - inter_y1, 0, None)
    inter_area = inter_w * inter_h

    area_a = (x2_a - x1_a) * (y2_a - y1_a)
    area_b = (x2_b - x1_b) * (y2_b - y1_b)
    union = area_a + area_b - inter_area

    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, inter_area / union, 0.0)

    return pd.Series(iou, index=df.index, name="iou", dtype=np.float64)


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add all derived motion and interaction columns to *df* in-place."""

    # Per-person features
    for pid in _PERSON_IDS:
        vel = _compute_velocity(df, pid)
        df[_col(pid, "velocity")] = vel
        df[_col(pid, "acceleration")] = _compute_acceleration(vel)
        df[_col(pid, "direction_change_deg")] = _compute_direction_change(df, pid)
        df[_col(pid, "area_delta")] = df[_col(pid, "area")].diff()

    # Interaction features
    dx = df["p0_cx"] - df["p1_cx"]
    dy = df["p0_cy"] - df["p1_cy"]
    fighter_dist = np.sqrt(dx**2 + dy**2)
    df["fighter_distance"] = fighter_dist
    df["closing_speed"] = fighter_dist.shift(1) - fighter_dist  # positive = closing

    df["iou"] = _compute_iou_vectorised(df)

    # near_contact: distance < median(all bbox diagonals) * 1.2
    all_diags: list[pd.Series] = []
    for pid in _PERSON_IDS:
        w = df[_col(pid, "x2")] - df[_col(pid, "x1")]
        h = df[_col(pid, "y2")] - df[_col(pid, "y1")]
        all_diags.append(np.sqrt(w**2 + h**2))
    combined_diags = pd.concat(all_diags, ignore_index=True).dropna()
    if len(combined_diags) > 0:
        threshold = float(combined_diags.median()) * 1.2
    else:
        threshold = 0.0
    df["near_contact"] = fighter_dist < threshold

    return df


# ---------------------------------------------------------------------------
# Pipeline for a single video
# ---------------------------------------------------------------------------

def process_video(entry: dict[str, Any]) -> None:
    """Parse XML, build features, and write parquet for one video entry."""
    video_name: str = entry["video_name"]
    xml_rel: str = entry["xml_path"]

    # Resolve xml path relative to PROJECT_ROOT
    xml_path = (PROJECT_ROOT / xml_rel).resolve()
    if not xml_path.exists():
        logger.error("XML not found: %s – skipping %s", xml_path, video_name)
        return

    logger.info("Processing %s  (%s)", video_name, xml_path.name)

    # 1. Parse
    raw_frames = parse_xml(xml_path)
    if not raw_frames:
        logger.warning("  No keyframes found in %s", xml_path.name)
        return

    # 2. Build DataFrame
    df = build_raw_dataframe(raw_frames)

    # 3. Interpolate
    for pid in _PERSON_IDS:
        df = _interpolate_person(df, pid)

    # 4. Derived features
    df = add_derived_features(df)

    # 5. Save parquet
    SIDECAR_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SIDECAR_DIR / f"{video_name}_tracks.parquet"
    df.to_parquet(out_path, index=False, engine="pyarrow")

    # 6. Summary log
    total = len(df)
    for pid in _PERSON_IDS:
        present_count = int(df[_col(pid, _PRESENT_COL)].sum())
        pct = present_count / total * 100 if total else 0
        logger.info(
            "  p%d present in %d / %d frames (%.1f%%)",
            pid, present_count, total, pct,
        )
    logger.info("  Saved %d rows → %s", total, out_path.relative_to(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    """CLI entry-point."""
    parser = argparse.ArgumentParser(
        description="Parse XML bbox annotations into per-frame parquet feature tables.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_PATH,
        help=f"Path to pilot_videos.json. Default: {CONFIG_PATH}",
    )
    parser.add_argument(
        "--video-name",
        type=str,
        default=None,
        help="Process only the video with this slug name (optional filter).",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable DEBUG-level logging.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    config_path: Path = args.config.resolve()
    if not config_path.exists():
        logger.error("Config file not found: %s", config_path)
        logger.error("Run discover_inputs.py first to generate it.")
        sys.exit(1)

    entries: list[dict[str, Any]] = json.loads(config_path.read_text(encoding="utf-8"))
    if not entries:
        logger.warning("No video entries in %s – nothing to do.", config_path)
        sys.exit(0)

    if args.video_name:
        entries = [e for e in entries if e["video_name"] == args.video_name]
        if not entries:
            logger.error("No entry with video_name=%r found.", args.video_name)
            sys.exit(1)

    logger.info("Processing %d video(s) from %s", len(entries), config_path.name)

    for entry in entries:
        try:
            process_video(entry)
        except Exception:
            logger.exception("Failed to process %s", entry.get("video_name", "?"))

    logger.info("Done.")


if __name__ == "__main__":
    main()
