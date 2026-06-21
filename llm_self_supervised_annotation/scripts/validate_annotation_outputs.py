#!/usr/bin/env python3
"""Validate exported annotation JSON files against the existing app contract."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = PROJECT_ROOT / "configs"
OUTPUTS_DIR = PROJECT_ROOT / "data" / "outputs"

DEFAULT_APP_FPS = 10.0
VALID_ACTIONS = {*range(1, 21), 99}
VALID_OUTCOMES = set(range(0, 6))
VALID_POSTURES = set(range(0, 6))
VALID_PERSONS = {0, 1}

logger = logging.getLogger(__name__)


def _expected_app_fps(source_fps: float, app_fps: float) -> float:
    return min(source_fps, app_fps)


def _expected_app_frames(duration: float, export_fps: float) -> int:
    return max(1, int(duration * export_fps))


def _fail(errors: list[str], message: str) -> None:
    errors.append(message)


def _validate_video_block(
    *,
    video_name: str,
    actual_video: dict,
    manifest_video: dict,
    app_fps: float,
    errors: list[str],
) -> None:
    required_video_keys = {"src", "fps", "frames", "duration", "height", "width"}
    missing_keys = sorted(required_video_keys - set(actual_video))
    if missing_keys:
        _fail(errors, f"{video_name}: video block missing keys: {', '.join(missing_keys)}")
        return

    source_fps = float(manifest_video["fps"])
    expected_fps = _expected_app_fps(source_fps, app_fps)
    expected_frames = _expected_app_frames(float(manifest_video["duration_sec"]), expected_fps)

    try:
        actual_fps = float(actual_video["fps"])
        actual_frames = int(actual_video["frames"])
    except (TypeError, ValueError):
        _fail(errors, f"{video_name}: video fps/frames are not numeric")
        return

    if abs(actual_fps - expected_fps) > 1e-6:
        _fail(
            errors,
            f"{video_name}: exported fps {actual_fps} does not match app fps {expected_fps}",
        )
    if actual_frames != expected_frames:
        _fail(
            errors,
            f"{video_name}: exported frames {actual_frames} does not match app frames {expected_frames}",
        )

    for field, manifest_field in (("duration", "duration_sec"), ("height", "height"), ("width", "width")):
        actual = actual_video.get(field)
        expected = manifest_video.get(manifest_field)
        if expected is not None and actual != expected:
            _fail(errors, f"{video_name}: video.{field}={actual!r} does not match manifest {expected!r}")

    src = str(actual_video.get("src", ""))
    if not src:
        _fail(errors, f"{video_name}: video.src is empty")
    elif not (PROJECT_ROOT / src).resolve().exists() and not (PROJECT_ROOT.parent / src).resolve().exists():
        _fail(errors, f"{video_name}: video.src path does not resolve from project: {src}")


def _validate_segment(
    *,
    video_name: str,
    index: int,
    segment: dict,
    total_frames: int,
    allow_neutral: bool,
    errors: list[str],
) -> None:
    required_segment_keys = {"start", "end", "person", "action", "outcome", "posture"}
    missing_keys = sorted(required_segment_keys - set(segment))
    if missing_keys:
        _fail(errors, f"{video_name}: segment {index} missing keys: {', '.join(missing_keys)}")
        return

    for key in required_segment_keys:
        if not isinstance(segment.get(key), int):
            _fail(errors, f"{video_name}: segment {index} {key} must be int, got {segment.get(key)!r}")
            return

    start = segment["start"]
    end = segment["end"]
    if not (0 <= start <= end < total_frames):
        _fail(
            errors,
            f"{video_name}: segment {index} range {start}-{end} outside 0-{total_frames - 1}",
        )
    if segment["person"] not in VALID_PERSONS:
        _fail(errors, f"{video_name}: segment {index} invalid person {segment['person']}")
    if segment["action"] not in VALID_ACTIONS:
        _fail(errors, f"{video_name}: segment {index} invalid action {segment['action']}")
    if segment["action"] == 8 and not allow_neutral:
        _fail(errors, f"{video_name}: segment {index} exported Neutral action 8")
    if segment["outcome"] not in VALID_OUTCOMES:
        _fail(errors, f"{video_name}: segment {index} invalid outcome {segment['outcome']}")
    if segment["posture"] not in VALID_POSTURES:
        _fail(errors, f"{video_name}: segment {index} invalid posture {segment['posture']}")


def validate_output(
    *,
    manifest_video: dict,
    app_fps: float,
    allow_empty: bool,
    allow_neutral: bool,
) -> tuple[int, list[str]]:
    video_name = str(manifest_video["video_name"])
    path = OUTPUTS_DIR / f"{video_name}_annotation.json"
    errors: list[str] = []
    if not path.exists():
        return 0, [f"{video_name}: output file missing: {path}"]

    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        return 0, [f"{video_name}: invalid JSON: {exc}"]

    if payload.get("version") != "0.1":
        _fail(errors, f"{video_name}: version must be '0.1', got {payload.get('version')!r}")
    annotation = payload.get("annotation")
    if not isinstance(annotation, dict):
        return 0, [*errors, f"{video_name}: annotation must be an object"]
    video = annotation.get("video")
    if not isinstance(video, dict):
        return 0, [*errors, f"{video_name}: annotation.video must be an object"]
    rows = annotation.get("skillAnnotationList")
    if not isinstance(rows, list):
        return 0, [*errors, f"{video_name}: skillAnnotationList must be a list"]

    _validate_video_block(
        video_name=video_name,
        actual_video=video,
        manifest_video=manifest_video,
        app_fps=app_fps,
        errors=errors,
    )

    try:
        total_frames = int(video["frames"])
    except (KeyError, TypeError, ValueError):
        total_frames = 0
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            _fail(errors, f"{video_name}: segment {idx} must be an object")
            continue
        _validate_segment(
            video_name=video_name,
            index=idx,
            segment=row,
            total_frames=total_frames,
            allow_neutral=allow_neutral,
            errors=errors,
        )

    if not rows and not allow_empty:
        _fail(errors, f"{video_name}: exported zero segments")
    return len(rows), errors


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate app-compatible annotation JSON exports.",
    )
    parser.add_argument(
        "--videos-config",
        type=Path,
        default=CONFIGS_DIR / "pilot_videos.json",
        help="Path to the video manifest JSON.",
    )
    parser.add_argument("--video-name", help="Validate one video from the manifest.")
    parser.add_argument(
        "--app-fps",
        type=float,
        default=DEFAULT_APP_FPS,
        help="Annotation app extraction FPS. Defaults to 10.",
    )
    parser.add_argument(
        "--allow-empty",
        action="store_true",
        help="Allow outputs with no exported segments.",
    )
    parser.add_argument(
        "--allow-neutral",
        action="store_true",
        help="Allow exported action 8 Neutral rows.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)

    if args.app_fps <= 0:
        raise SystemExit("--app-fps must be positive")
    if not args.videos_config.exists():
        raise SystemExit(f"Video manifest not found: {args.videos_config}")

    manifest: list[dict] = json.loads(args.videos_config.read_text(encoding="utf-8"))
    if args.video_name:
        manifest = [row for row in manifest if row.get("video_name") == args.video_name]
        if not manifest:
            raise SystemExit(f"Video '{args.video_name}' not found in {args.videos_config}")

    total_errors: list[str] = []
    for row in manifest:
        count, errors = validate_output(
            manifest_video=row,
            app_fps=args.app_fps,
            allow_empty=args.allow_empty,
            allow_neutral=args.allow_neutral,
        )
        if errors:
            total_errors.extend(errors)
        else:
            logger.info("%s valid: %d segment(s)", row["video_name"], count)

    if total_errors:
        for error in total_errors:
            logger.error(error)
        sys.exit(1)
    logger.info("All requested annotation outputs are app-compatible.")


if __name__ == "__main__":
    main()
