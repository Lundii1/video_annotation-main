#!/usr/bin/env python3
"""Validate tracking parquet files used by the annotation pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = PROJECT_ROOT / "configs"
SIDECARS_DIR = PROJECT_ROOT / "data" / "sidecars"

logger = logging.getLogger(__name__)

PERSON_IDS = (0, 1)
BASE_PERSON_COLUMNS = ("x1", "y1", "x2", "y2", "present", "cx", "cy", "area")
DERIVED_PERSON_COLUMNS = ("velocity", "acceleration", "direction_change_deg", "area_delta")
INTERACTION_COLUMNS = ("fighter_distance", "closing_speed", "iou", "near_contact")
VALID_TRACKING_SOURCES = {"existing_xml_bbox", "xml", "yolo", "xmem"}


def _required_columns() -> list[str]:
    cols = ["frame"]
    for pid in PERSON_IDS:
        cols.extend(f"p{pid}_{suffix}" for suffix in BASE_PERSON_COLUMNS)
        cols.extend(f"p{pid}_{suffix}" for suffix in DERIVED_PERSON_COLUMNS)
    cols.extend(INTERACTION_COLUMNS)
    return cols


def _fail(errors: list[str], message: str) -> None:
    errors.append(message)


def _validate_metadata(video_name: str, errors: list[str]) -> None:
    meta_path = SIDECARS_DIR / f"{video_name}_tracking_source.json"
    if not meta_path.exists():
        _fail(errors, f"{video_name}: tracking metadata missing: {meta_path}")
        return
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        _fail(errors, f"{video_name}: tracking metadata is invalid JSON: {exc}")
        return
    source = meta.get("source")
    if source not in VALID_TRACKING_SOURCES:
        _fail(errors, f"{video_name}: unsupported tracking source in metadata: {source!r}")
    output = meta.get("output")
    if not output:
        _fail(errors, f"{video_name}: tracking metadata missing output path")


def _validate_track_rows(
    *,
    video_name: str,
    manifest_entry: dict[str, Any],
    df: pd.DataFrame,
    min_present_ratio: float,
    errors: list[str],
    warnings: list[str],
) -> None:
    expected_frames = int(manifest_entry["total_frames"])
    if len(df) != expected_frames:
        _fail(errors, f"{video_name}: track row count {len(df)} != manifest total_frames {expected_frames}")
        return

    frames = df["frame"].to_numpy()
    expected = np.arange(expected_frames)
    if not np.array_equal(frames, expected):
        _fail(errors, f"{video_name}: frame column must be contiguous 0..{expected_frames - 1}")

    width = float(manifest_entry.get("width", 0) or 0)
    height = float(manifest_entry.get("height", 0) or 0)
    for pid in PERSON_IDS:
        present_col = f"p{pid}_present"
        present = df[present_col].astype(bool)
        present_ratio = float(present.mean()) if len(present) else 0.0
        if present_ratio < min_present_ratio:
            warnings.append(
                f"{video_name}: p{pid} raw present ratio is low ({present_ratio:.1%})"
            )

        x1 = df[f"p{pid}_x1"]
        y1 = df[f"p{pid}_y1"]
        x2 = df[f"p{pid}_x2"]
        y2 = df[f"p{pid}_y2"]
        has_box = x1.notna() | y1.notna() | x2.notna() | y2.notna()
        valid_order = (x2 > x1) & (y2 > y1)
        if bool((has_box & ~valid_order).any()):
            _fail(errors, f"{video_name}: p{pid} has bbox rows where x2<=x1 or y2<=y1")
        if width > 0:
            out_x = has_box & ((x1 < -1) | (x2 > width + 1))
            if bool(out_x.any()):
                warnings.append(f"{video_name}: p{pid} has bbox x coordinates outside video width")
        if height > 0:
            out_y = has_box & ((y1 < -1) | (y2 > height + 1))
            if bool(out_y.any()):
                warnings.append(f"{video_name}: p{pid} has bbox y coordinates outside video height")

        for suffix in ("cx", "cy", "area", "velocity", "acceleration", "direction_change_deg", "area_delta"):
            col = f"p{pid}_{suffix}"
            values = df[col]
            if np.isinf(values.to_numpy(dtype=float, na_value=np.nan)).any():
                _fail(errors, f"{video_name}: {col} contains infinite values")

    iou = df["iou"]
    finite_iou = iou[np.isfinite(iou)]
    if len(finite_iou) and bool(((finite_iou < -1e-6) | (finite_iou > 1 + 1e-6)).any()):
        _fail(errors, f"{video_name}: iou values must be in [0,1]")
    if df["near_contact"].isna().any():
        _fail(errors, f"{video_name}: near_contact contains null values")


def validate_tracking_output(
    manifest_entry: dict[str, Any],
    *,
    min_present_ratio: float,
) -> tuple[list[str], list[str]]:
    video_name = str(manifest_entry["video_name"])
    errors: list[str] = []
    warnings: list[str] = []
    track_path = SIDECARS_DIR / f"{video_name}_tracks.parquet"
    if not track_path.exists():
        return [f"{video_name}: tracking parquet missing: {track_path}"], warnings

    try:
        df = pd.read_parquet(track_path)
    except Exception as exc:
        return [f"{video_name}: could not read tracking parquet: {exc}"], warnings

    missing_cols = sorted(set(_required_columns()) - set(df.columns))
    if missing_cols:
        _fail(errors, f"{video_name}: tracking parquet missing columns: {', '.join(missing_cols)}")
        return errors, warnings

    _validate_metadata(video_name, errors)
    _validate_track_rows(
        video_name=video_name,
        manifest_entry=manifest_entry,
        df=df,
        min_present_ratio=min_present_ratio,
        errors=errors,
        warnings=warnings,
    )
    return errors, warnings


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate tracking parquet sidecars.")
    parser.add_argument(
        "--videos-config",
        type=Path,
        default=CONFIGS_DIR / "pilot_videos.json",
        help="Path to the video manifest JSON.",
    )
    parser.add_argument("--video-name", help="Validate one video from the manifest.")
    parser.add_argument(
        "--min-present-ratio",
        type=float,
        default=0.05,
        help="Warn when raw present coverage for a person falls below this ratio.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)

    if not args.videos_config.exists():
        raise SystemExit(f"Video manifest not found: {args.videos_config}")
    if not (0 <= args.min_present_ratio <= 1):
        raise SystemExit("--min-present-ratio must be between 0 and 1")

    videos: list[dict[str, Any]] = json.loads(args.videos_config.read_text(encoding="utf-8"))
    if args.video_name:
        videos = [video for video in videos if video.get("video_name") == args.video_name]
        if not videos:
            raise SystemExit(f"Video '{args.video_name}' not found in {args.videos_config}")

    all_errors: list[str] = []
    for entry in videos:
        errors, warnings = validate_tracking_output(
            entry,
            min_present_ratio=args.min_present_ratio,
        )
        video_name = entry["video_name"]
        for warning in warnings:
            logger.warning(warning)
        if errors:
            all_errors.extend(errors)
        else:
            logger.info("%s tracking valid", video_name)

    if all_errors:
        for error in all_errors:
            logger.error(error)
        sys.exit(1)
    logger.info("All requested tracking outputs are valid.")


if __name__ == "__main__":
    main()
