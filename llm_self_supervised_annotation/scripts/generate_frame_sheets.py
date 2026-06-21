#!/usr/bin/env python3
"""Generate contact-sheet images for candidate windows.

Each sheet contains sampled frames from a proposal with P0/P1 bbox overlays,
frame numbers, and timestamps.  These images are the visual evidence consumed
by the vision-labeling agents.  The script also writes one video-level overview
sheet per video so the long-video planning agent has visual context.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"
SIDECARS_DIR = DATA_DIR / "sidecars"
FRAMES_DIR = DATA_DIR / "frames"

logger = logging.getLogger(__name__)

_PERSON_COLORS = {
    0: (255, 40, 40),
    1: (40, 120, 255),
}


def _ffmpeg_executable() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _resolve_project_path(path_value: str) -> Path:
    return (PROJECT_ROOT / path_value).resolve()


def _sample_frames(start: int, end: int, count: int) -> list[int]:
    if count <= 1 or start >= end:
        return [start]
    values = []
    for i in range(count):
        ratio = i / (count - 1)
        values.append(int(round(start + ratio * (end - start))))
    return sorted(set(values))


def _extract_frame(video_path: Path, frame_idx: int, fps: float, out_path: Path) -> None:
    ffmpeg = _ffmpeg_executable()
    if ffmpeg is None:
        try:
            _extract_frame_cv2(video_path, frame_idx, out_path)
            return
        except ImportError as exc:
            raise RuntimeError(
                "Frame extraction needs ffmpeg on PATH or opencv-python-headless installed."
            ) from exc

    timestamp = max(0.0, frame_idx / fps)
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{timestamp:.4f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-q:v",
        "2",
        str(out_path),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=30)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        logger.warning(
            "ffmpeg failed extracting frame %s from %s; retrying with OpenCV fallback.",
            frame_idx,
            video_path.name,
        )
        try:
            _extract_frame_cv2(video_path, frame_idx, out_path)
        except ImportError as import_exc:
            raise RuntimeError(
                "Frame extraction failed with ffmpeg and opencv-python-headless is not installed."
            ) from import_exc
        except Exception as cv_exc:
            raise RuntimeError(
                f"Frame extraction failed with ffmpeg and OpenCV for frame {frame_idx}."
            ) from cv_exc


def _extract_frame_cv2(video_path: Path, frame_idx: int, out_path: Path) -> None:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        target = max(0, int(frame_idx))
        if frame_count > 0:
            target = min(target, frame_count - 1)

        frame = None
        for offset in [0, -1, -2, -5, -10, -20, -30, 1, 2, 5, 10]:
            probe = target + offset
            if probe < 0:
                continue
            if frame_count > 0 and probe >= frame_count:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, probe)
            ok, candidate = cap.read()
            if ok and candidate is not None:
                frame = candidate
                break
        if frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            for idx in range(target + 1):
                ok, candidate = cap.read()
                if not ok or candidate is None:
                    break
                if idx == target:
                    frame = candidate
                    break
        if frame is None:
            raise RuntimeError(f"Could not read frame near {frame_idx} from {video_path}")
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        Image.fromarray(frame).save(out_path, "JPEG", quality=92)
    finally:
        cap.release()


def _extract_frames_cv2(video_path: Path, frame_indices: list[int], out_paths: list[Path]) -> None:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        last_frame = None
        for frame_idx, out_path in zip(frame_indices, out_paths):
            target = max(0, int(frame_idx))
            if frame_count > 0:
                target = min(target, frame_count - 1)
            frame = None
            for offset in [0, -1, -2, -5, -10, 1, 2, 5, 10]:
                probe = target + offset
                if probe < 0:
                    continue
                if frame_count > 0 and probe >= frame_count:
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES, probe)
                ok, candidate = cap.read()
                if ok and candidate is not None:
                    frame = candidate
                    break
            if frame is None:
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                if fps > 0:
                    cap.set(cv2.CAP_PROP_POS_MSEC, (target / fps) * 1000.0)
                    ok, candidate = cap.read()
                    if ok and candidate is not None:
                        frame = candidate
            if frame is None:
                if last_frame is not None:
                    logger.warning(
                        "Could not read frame near %s from %s; reusing previous decoded frame.",
                        frame_idx,
                        video_path.name,
                    )
                    frame = last_frame.copy()
                else:
                    logger.warning(
                        "Could not read first sampled frame near %s from %s; using placeholder.",
                        frame_idx,
                        video_path.name,
                    )
                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
                    Image.new("RGB", (width, height), (20, 20, 20)).save(
                        out_path,
                        "JPEG",
                        quality=92,
                    )
                    continue
            last_frame = frame.copy()
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            Image.fromarray(frame).save(out_path, "JPEG", quality=92)
    finally:
        cap.release()


def _finite_number(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _draw_bbox(
    draw: ImageDraw.ImageDraw,
    row: pd.Series,
    pid: int,
    scale_x: float,
    scale_y: float,
    *,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    bbox_width: int = 1,
) -> None:
    cols = [f"p{pid}_x1", f"p{pid}_y1", f"p{pid}_x2", f"p{pid}_y2"]
    if not all(_finite_number(row.get(col)) for col in cols):
        return

    x1 = (float(row[cols[0]]) - offset_x) * scale_x
    y1 = (float(row[cols[1]]) - offset_y) * scale_y
    x2 = (float(row[cols[2]]) - offset_x) * scale_x
    y2 = (float(row[cols[3]]) - offset_y) * scale_y
    color = _PERSON_COLORS[pid]
    stroke_width = max(1, int(bbox_width))
    draw.rectangle([x1, y1, x2, y2], outline=color, width=stroke_width)
    label = f"P{pid}"
    label_box = [x1, max(0, y1 - 14), x1 + 22, y1]
    draw.rectangle(label_box, fill=color)
    draw.text((x1 + 3, max(0, y1 - 13)), label, fill=(255, 255, 255))


def _resize_image(image: Image.Image, cell_width: int) -> Image.Image:
    ratio = cell_width / image.width
    cell_height = max(1, int(round(image.height * ratio)))
    resampling = getattr(Image, "Resampling", Image).LANCZOS
    return image.resize((cell_width, cell_height), resampling)


def _crop_around_people(
    image: Image.Image,
    row: pd.Series,
    *,
    padding_ratio: float = 0.75,
) -> tuple[Image.Image, tuple[float, float]]:
    boxes: list[tuple[float, float, float, float]] = []
    for pid in (0, 1):
        cols = [f"p{pid}_x1", f"p{pid}_y1", f"p{pid}_x2", f"p{pid}_y2"]
        if all(_finite_number(row.get(col)) for col in cols):
            boxes.append(tuple(float(row[col]) for col in cols))
    if not boxes:
        return image.copy(), (0.0, 0.0)

    x1 = min(box[0] for box in boxes)
    y1 = min(box[1] for box in boxes)
    x2 = max(box[2] for box in boxes)
    y2 = max(box[3] for box in boxes)
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    pad = max(width, height) * padding_ratio

    crop_x1 = max(0.0, x1 - pad)
    crop_y1 = max(0.0, y1 - pad)
    crop_x2 = min(float(image.width), x2 + pad)
    crop_y2 = min(float(image.height), y2 + pad)
    if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
        return image.copy(), (0.0, 0.0)
    crop = image.crop((
        int(round(crop_x1)),
        int(round(crop_y1)),
        int(round(crop_x2)),
        int(round(crop_y2)),
    ))
    return crop, (crop_x1, crop_y1)


def _build_sheet(
    frame_paths: list[Path],
    frame_indices: list[int],
    fps: float,
    tracks: pd.DataFrame,
    *,
    columns: int,
    cell_width: int,
    include_crops: bool,
    bbox_width: int,
) -> Image.Image:
    full_cells: list[Image.Image] = []
    crop_cells: list[Image.Image] = []
    for frame_path, frame_idx in zip(frame_paths, frame_indices):
        row_idx = min(max(frame_idx, 0), len(tracks) - 1)
        row = tracks.iloc[row_idx]

        original = Image.open(frame_path).convert("RGB")
        orig_w, orig_h = original.size
        image = _resize_image(original, cell_width)
        scale_x = image.width / orig_w
        scale_y = image.height / orig_h
        draw = ImageDraw.Draw(image)
        _draw_bbox(draw, row, 0, scale_x, scale_y, bbox_width=bbox_width)
        _draw_bbox(draw, row, 1, scale_x, scale_y, bbox_width=bbox_width)

        timestamp = frame_idx / fps
        header = f"f={frame_idx}  t={timestamp:.2f}s"
        draw.rectangle([0, 0, image.width, 20], fill=(0, 0, 0))
        draw.text((6, 4), header, fill=(255, 255, 255))
        full_cells.append(image)

        if include_crops:
            crop, (offset_x, offset_y) = _crop_around_people(original, row)
            crop_orig_w, crop_orig_h = crop.size
            crop = _resize_image(crop, cell_width)
            crop_scale_x = crop.width / crop_orig_w
            crop_scale_y = crop.height / crop_orig_h
            crop_draw = ImageDraw.Draw(crop)
            _draw_bbox(
                crop_draw,
                row,
                0,
                crop_scale_x,
                crop_scale_y,
                offset_x=offset_x,
                offset_y=offset_y,
                bbox_width=bbox_width,
            )
            _draw_bbox(
                crop_draw,
                row,
                1,
                crop_scale_x,
                crop_scale_y,
                offset_x=offset_x,
                offset_y=offset_y,
                bbox_width=bbox_width,
            )
            crop_draw.rectangle([0, 0, crop.width, 20], fill=(0, 0, 0))
            crop_draw.text((6, 4), f"ZOOM f={frame_idx}  t={timestamp:.2f}s", fill=(255, 255, 255))
            crop_cells.append(crop)

    cells = full_cells + crop_cells
    if not cells:
        raise ValueError("No frames available for contact sheet")

    cell_h = max(cell.height for cell in cells)
    rows = math.ceil(len(cells) / columns)
    sheet = Image.new("RGB", (cell_width * columns, cell_h * rows), (20, 20, 20))
    for idx, cell in enumerate(cells):
        x = (idx % columns) * cell_width
        y = (idx // columns) * cell_h
        sheet.paste(cell, (x, y))
    return sheet


def _overview_frames(
    *,
    candidates: list[dict[str, Any]],
    total_frames: int,
    frame_count: int,
) -> list[int]:
    """Select a compact mix of uniform video samples and candidate peak frames."""
    frame_count = max(1, frame_count)
    uniform_count = max(1, frame_count // 2)
    max_frame = max(0, total_frames - 2)
    uniform = _sample_frames(0, max_frame, uniform_count)

    action_candidates = [
        cand for cand in candidates
        if not bool(cand.get("is_background", False))
    ]
    action_candidates.sort(
        key=lambda cand: float(cand.get("peak_actionness", 0.0)),
        reverse=True,
    )
    peak_budget = max(0, frame_count - len(uniform))
    peaks = [
        int(cand.get("peak_frame", cand.get("start_frame", 0)))
        for cand in action_candidates[:peak_budget]
    ]

    selected = sorted(set(
        max(0, min(max_frame, int(frame)))
        for frame in [*uniform, *peaks]
    ))
    if len(selected) <= frame_count:
        return selected

    # Keep a balanced subset if duplicate removal still leaves too many frames.
    step = (len(selected) - 1) / max(1, frame_count - 1)
    return [selected[int(round(i * step))] for i in range(frame_count)]


def _write_video_overview(
    *,
    video_cfg: dict[str, Any],
    candidates: list[dict[str, Any]],
    tracks: pd.DataFrame,
    out_dir: Path,
    overview_frames: int,
    columns: int,
    cell_width: int,
    bbox_width: int,
    force: bool,
) -> dict[str, Any] | None:
    video_name = video_cfg["video_name"]
    fps = float(video_cfg["fps"])
    total_frames = int(video_cfg["total_frames"])
    video_path = _resolve_project_path(video_cfg["video_path"])
    sampled_frames = _overview_frames(
        candidates=candidates,
        total_frames=total_frames,
        frame_count=overview_frames,
    )
    if not sampled_frames:
        logger.warning("No overview frames selected for %s", video_name)
        return None

    overview_path = out_dir / f"{video_name}_overview.jpg"
    manifest_path = SIDECARS_DIR / f"{video_name}_video_overview.json"
    can_reuse = False
    if overview_path.exists() and manifest_path.exists() and not force:
        try:
            previous = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
            can_reuse = (
                previous.get("sampled_frames") == sampled_frames
                and int(previous.get("bbox_width", -1)) == int(bbox_width)
            )
        except json.JSONDecodeError:
            can_reuse = False
    with tempfile.TemporaryDirectory(prefix="video_overview_") as tmp_dir_name:
        tmp_dir = Path(tmp_dir_name)
        frame_paths = [tmp_dir / f"{video_name}_{frame_idx}.jpg" for frame_idx in sampled_frames]
        if not overview_path.exists() or force or not can_reuse:
            if overview_path.exists() and not force and not can_reuse:
                logger.info("Regenerating stale overview sheet for %s", video_name)
            if _ffmpeg_executable() is None:
                _extract_frames_cv2(video_path, sampled_frames, frame_paths)
            else:
                for frame_idx, frame_path in zip(sampled_frames, frame_paths):
                    _extract_frame(video_path, frame_idx, fps, frame_path)
            sheet = _build_sheet(
                frame_paths,
                sampled_frames,
                fps,
                tracks,
                columns=columns,
                cell_width=cell_width,
                include_crops=False,
                bbox_width=bbox_width,
            )
            sheet.save(overview_path, "JPEG", quality=88, optimize=True)

    manifest = {
        "video_name": video_name,
        "sheet_path": str(overview_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "sampled_frames": sampled_frames,
        "sampled_timestamps": [round(frame / fps, 3) for frame in sampled_frames],
        "bbox_width": int(bbox_width),
        "candidate_ranges": [
            {
                "candidate_id": str(cand.get("candidate_id")),
                "start_frame": int(cand.get("start_frame", 0)),
                "end_frame": int(cand.get("end_frame", 0)),
                "context_start_frame": int(cand.get("context_start_frame", cand.get("start_frame", 0))),
                "context_end_frame": int(cand.get("context_end_frame", cand.get("end_frame", 0))),
                "peak_frame": int(cand.get("peak_frame", cand.get("start_frame", 0))),
                "peak_actionness": float(cand.get("peak_actionness", 0.0)),
                "is_background": bool(cand.get("is_background", False)),
                "proposal_type": str(cand.get("proposal_type", "punch")),
            }
            for cand in candidates
        ],
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    logger.info("Saved video overview for %s to %s", video_name, overview_path.name)
    return manifest


def process_video(
    video_cfg: dict[str, Any],
    *,
    frames_per_candidate: int,
    columns: int,
    cell_width: int,
    bbox_width: int,
    force: bool,
    limit_candidates: int | None,
    include_crops: bool,
    overview_frames: int,
    generate_overview: bool,
) -> list[dict[str, Any]]:
    video_name = video_cfg["video_name"]
    fps = float(video_cfg["fps"])
    video_path = _resolve_project_path(video_cfg["video_path"])

    candidates_path = SIDECARS_DIR / f"{video_name}_candidates.json"
    tracks_path = SIDECARS_DIR / f"{video_name}_tracks.parquet"
    if not candidates_path.exists() or not tracks_path.exists():
        logger.warning("Skipping %s; missing candidates or tracks", video_name)
        return []
    if not video_path.exists():
        logger.warning("Skipping %s; video not found: %s", video_name, video_path)
        return []

    candidates = json.loads(candidates_path.read_text(encoding="utf-8"))
    if limit_candidates is not None:
        candidates = candidates[:limit_candidates]
    tracks = pd.read_parquet(tracks_path)
    out_dir = FRAMES_DIR / video_name
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = SIDECARS_DIR / f"{video_name}_frame_sheets.json"
    previous_manifest: dict[str, dict[str, Any]] = {}
    if manifest_path.exists():
        try:
            previous_rows = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
            if isinstance(previous_rows, list):
                previous_manifest = {
                    str(row.get("candidate_id")): row
                    for row in previous_rows
                    if isinstance(row, dict) and row.get("candidate_id")
                }
        except json.JSONDecodeError:
            previous_manifest = {}

    manifest: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="frame_sheet_") as tmp_dir_name:
        tmp_dir = Path(tmp_dir_name)
        for cand in candidates:
            candidate_id = cand["candidate_id"]
            if "start_sec" in cand:
                expected_start_sec = int(cand["start_frame"]) / fps
                if abs(float(cand["start_sec"]) - expected_start_sec) > 0.25:
                    logger.warning(
                        "Candidate %s has stale timing: start_frame=%s start_sec=%s current_fps=%.3f. "
                        "Regenerate candidates and evidence for this video.",
                        candidate_id,
                        cand["start_frame"],
                        cand["start_sec"],
                        fps,
                    )
            sheet_path = out_dir / f"{candidate_id}_sheet.jpg"
            sample_frames = _sample_frames(
                int(cand["start_frame"]),
                int(cand["end_frame"]),
                frames_per_candidate,
            )
            current_manifest_row = {
                "candidate_id": candidate_id,
                "video_name": video_name,
                "sheet_path": str(sheet_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "sampled_frames": sample_frames,
                "sampled_timestamps": [round(f / fps, 3) for f in sample_frames],
                "start_frame": int(cand["start_frame"]),
                "end_frame": int(cand["end_frame"]),
                "context_start_frame": int(cand.get("context_start_frame", cand["start_frame"])),
                "context_end_frame": int(cand.get("context_end_frame", cand["end_frame"])),
                "proposal_type": str(cand.get("proposal_type", "punch")),
                "includes_zoom_crops": include_crops,
                "bbox_width": int(bbox_width),
            }
            previous = previous_manifest.get(str(candidate_id), {})
            can_reuse = (
                sheet_path.exists()
                and not force
                and previous.get("sampled_frames") == sample_frames
                and int(previous.get("start_frame", -1)) == int(cand["start_frame"])
                and int(previous.get("end_frame", -1)) == int(cand["end_frame"])
                and bool(previous.get("includes_zoom_crops", include_crops)) == include_crops
                and int(previous.get("bbox_width", -1)) == int(bbox_width)
            )
            if can_reuse:
                manifest.append(current_manifest_row)
                continue
            if sheet_path.exists() and not force:
                logger.info("Regenerating stale candidate sheet for %s", candidate_id)

            frame_paths: list[Path] = []
            for frame_idx in sample_frames:
                frame_path = tmp_dir / f"{candidate_id}_{frame_idx}.jpg"
                frame_paths.append(frame_path)
            if _ffmpeg_executable() is None:
                _extract_frames_cv2(video_path, sample_frames, frame_paths)
            else:
                for frame_idx, frame_path in zip(sample_frames, frame_paths):
                    _extract_frame(video_path, frame_idx, fps, frame_path)

            sheet = _build_sheet(
                frame_paths,
                sample_frames,
                fps,
                tracks,
                columns=columns,
                cell_width=cell_width,
                include_crops=include_crops,
                bbox_width=bbox_width,
            )
            sheet.save(sheet_path, "JPEG", quality=88, optimize=True)
            manifest.append(current_manifest_row)

    manifest_path.write_text(
        json.dumps(manifest, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    if generate_overview:
        _write_video_overview(
            video_cfg=video_cfg,
            candidates=candidates,
            tracks=tracks,
            out_dir=out_dir,
            overview_frames=overview_frames,
            columns=columns,
            cell_width=cell_width,
            bbox_width=bbox_width,
            force=force,
        )
    logger.info("Saved %d frame sheets for %s", len(manifest), video_name)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate contact-sheet frame images for candidate windows.",
    )
    parser.add_argument(
        "--videos-config",
        type=Path,
        default=CONFIGS_DIR / "pilot_videos.json",
        help="Path to the video manifest JSON.",
    )
    parser.add_argument("--frames-per-candidate", type=int, default=12)
    parser.add_argument("--columns", type=int, default=5)
    parser.add_argument("--cell-width", type=int, default=320)
    parser.add_argument(
        "--bbox-width",
        type=int,
        default=1,
        help="BBox outline stroke width in contact sheets. Default is 1.",
    )
    parser.add_argument("--force", action="store_true", help="Regenerate existing sheets.")
    parser.add_argument("--limit-candidates", type=int, default=None)
    parser.add_argument("--video-name", type=str, default=None)
    parser.add_argument(
        "--overview-frames",
        type=int,
        default=18,
        help="Number of frames to include in the video-level overview sheet.",
    )
    parser.add_argument(
        "--skip-overview",
        action="store_true",
        help="Do not generate the video-level overview sheet.",
    )
    parser.add_argument(
        "--no-crops",
        action="store_true",
        help="Do not append zoomed crop rows below the full-frame contact sheet.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    videos = json.loads(args.videos_config.read_text(encoding="utf-8"))
    if args.video_name:
        videos = [v for v in videos if v["video_name"] == args.video_name]

    total = 0
    for video_cfg in videos:
        total += len(process_video(
            video_cfg,
            frames_per_candidate=args.frames_per_candidate,
            columns=args.columns,
            cell_width=args.cell_width,
            bbox_width=args.bbox_width,
            force=args.force,
            limit_candidates=args.limit_candidates,
            include_crops=not args.no_crops,
            overview_frames=args.overview_frames,
            generate_overview=not args.skip_overview,
        ))
    logger.info("Done - generated or reused %d sheet(s).", total)


if __name__ == "__main__":
    main()
