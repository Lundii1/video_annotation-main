#!/usr/bin/env python3
"""Run the configured fighter tracking layer.

The downstream pipeline consumes one stable contract:

    data/sidecars/{video_name}_tracks.parquet

This script keeps the existing XML bbox parser as the default tracking source
and adds an optional YOLO detector backend for cases where XML tracks are not
available or are unreliable. XMem is represented in config as a planned tracker
slot, but this script only runs backends that can produce the parquet contract.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from parse_bbox_tracks import (
    PROJECT_ROOT,
    SIDECAR_DIR,
    _PERSON_IDS,
    _col,
    _interpolate_person,
    add_derived_features,
    build_raw_dataframe,
    process_video as process_xml_video,
)

logger = logging.getLogger(__name__)
CONFIGS_DIR = PROJECT_ROOT / "configs"


def _load_agent_config(path: Path | None) -> dict[str, Any]:
    config_path = path or (CONFIGS_DIR / "agent_pipeline.json")
    if not config_path.exists():
        config_path = CONFIGS_DIR / "agent_pipeline.example.json"
    return json.loads(config_path.read_text(encoding="utf-8"))


def _tracking_config(agent_config: dict[str, Any]) -> dict[str, Any]:
    tracking = dict(agent_config.get("tracking", {}))
    planned = tracking.get("planned_tools", {})
    if "yolo" not in tracking and isinstance(planned, dict) and "yolo" in planned:
        tracking["yolo"] = planned["yolo"]
    if "xmem" not in tracking and isinstance(planned, dict) and "xmem" in planned:
        tracking["xmem"] = planned["xmem"]
    tracking.setdefault("current_source", "existing_xml_bbox")
    tracking.setdefault("yolo", {"enabled": False})
    tracking.setdefault("xmem", {"enabled": False})
    return tracking


def _resolve_project_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def _resolve_yolo_model_path(model_path: str, *, allow_auto_download: bool) -> str:
    path = Path(model_path)
    candidates = [path] if path.is_absolute() else [PROJECT_ROOT / path, Path.cwd() / path]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate.resolve())
    if allow_auto_download:
        return model_path
    raise FileNotFoundError(
        f"YOLO model weights not found: {model_path}. Put the weights under the project "
        "and set tracking.yolo.model_path, or set tracking.yolo.allow_auto_download=true."
    )


def _resolve_xmem_mask_dir(video_name: str, xmem_cfg: dict[str, Any]) -> Path:
    template = str(xmem_cfg.get("mask_dir_template") or "data/xmem_outputs/{video_name}")
    value = template.format(video_name=video_name)
    path = _resolve_project_path(value)
    if path.exists():
        return path

    output_root = str(xmem_cfg.get("output_root") or "data/xmem_outputs")
    candidates = [
        _resolve_project_path(output_root) / video_name,
        _resolve_project_path(output_root) / "G" / video_name,
        _resolve_project_path(output_root) / "Annotations" / video_name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"XMem mask output directory not found for {video_name}. Expected {path}. "
        "Run prepare_xmem_inputs.py, then run official XMem eval.py on the generated generic dataset."
    )


def _iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def _assign_two_tracks(
    boxes: list[tuple[float, float, float, float, float]],
    previous: dict[int, tuple[float, float, float, float]],
    *,
    min_iou: float,
) -> dict[int, tuple[float, float, float, float]]:
    """Assign detected person boxes to p0/p1 with a simple IoU tracker."""
    if not boxes:
        return {}

    ordered = sorted(boxes, key=lambda box: box[4], reverse=True)[:2]
    if not previous:
        # Bootstrap identities by horizontal position. This matches the existing
        # two-person contract, not fighter names.
        ordered_by_x = sorted(ordered, key=lambda box: (box[0] + box[2]) / 2.0)
        return {
            pid: tuple(box[:4])  # type: ignore[return-value]
            for pid, box in enumerate(ordered_by_x[:2])
        }

    assignments: dict[int, tuple[float, float, float, float]] = {}
    used: set[int] = set()
    for pid in _PERSON_IDS:
        prev_box = previous.get(pid)
        if prev_box is None:
            continue
        best_idx = -1
        best_iou = -1.0
        for idx, box in enumerate(ordered):
            if idx in used:
                continue
            score = _iou(prev_box, tuple(box[:4]))
            if score > best_iou:
                best_iou = score
                best_idx = idx
        if best_idx >= 0 and best_iou >= min_iou:
            used.add(best_idx)
            assignments[pid] = tuple(ordered[best_idx][:4])  # type: ignore[assignment]

    missing_pids = [pid for pid in _PERSON_IDS if pid not in assignments]
    remaining_boxes = [box for idx, box in enumerate(ordered) if idx not in used]
    remaining_boxes.sort(key=lambda box: (box[0] + box[2]) / 2.0)
    for pid, box in zip(missing_pids, remaining_boxes):
        assignments[pid] = tuple(box[:4])  # type: ignore[assignment]
    return assignments


def _dense_track_dataframe(
    detections: dict[int, dict[int, tuple[float, float, float, float]]],
    total_frames: int,
) -> pd.DataFrame:
    detections.setdefault(max(0, total_frames - 1), {})
    df = build_raw_dataframe(detections)
    for pid in _PERSON_IDS:
        df = _interpolate_person(df, pid)
    df = add_derived_features(df)
    return df


def process_yolo_video(entry: dict[str, Any], yolo_cfg: dict[str, Any]) -> None:
    """Detect two person tracks with YOLO and save the standard parquet file."""
    if not yolo_cfg.get("enabled", False):
        raise RuntimeError("YOLO tracking source selected but tracking.yolo.enabled is false.")

    try:
        import cv2
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "YOLO tracking requires optional packages: opencv-python-headless and ultralytics."
        ) from exc

    video_name = str(entry["video_name"])
    video_path = _resolve_project_path(str(entry["video_path"]))
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    model_path = _resolve_yolo_model_path(
        str(yolo_cfg.get("model_path") or "yolov8n.pt"),
        allow_auto_download=bool(yolo_cfg.get("allow_auto_download", False)),
    )
    confidence = float(yolo_cfg.get("confidence", 0.35))
    frame_stride = max(1, int(yolo_cfg.get("frame_stride", 5)))
    min_track_iou = float(yolo_cfg.get("min_track_iou", 0.05))
    person_class_id = int(yolo_cfg.get("person_class_id", 0))
    total_frames = int(entry.get("total_frames", 0))

    model = YOLO(model_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    if total_frames <= 0:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    detections: dict[int, dict[int, tuple[float, float, float, float]]] = {}
    previous: dict[int, tuple[float, float, float, float]] = {}
    processed = 0

    try:
        for frame_idx in range(0, total_frames, frame_stride):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            result = model.predict(
                frame,
                conf=confidence,
                classes=[person_class_id],
                verbose=False,
            )[0]
            boxes: list[tuple[float, float, float, float, float]] = []
            if result.boxes is not None:
                xyxy = result.boxes.xyxy.cpu().numpy()
                confs = result.boxes.conf.cpu().numpy()
                for coords, conf in zip(xyxy, confs):
                    x1, y1, x2, y2 = [float(v) for v in coords[:4]]
                    boxes.append((x1, y1, x2, y2, float(conf)))
            assigned = _assign_two_tracks(boxes, previous, min_iou=min_track_iou)
            if assigned:
                detections[frame_idx] = assigned
                previous = assigned
            processed += 1
    finally:
        cap.release()

    if not detections:
        raise RuntimeError(f"YOLO produced no person detections for {video_name}.")

    detected_frame_count = len(detections)
    df = _dense_track_dataframe(detections, total_frames)
    SIDECAR_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SIDECAR_DIR / f"{video_name}_tracks.parquet"
    df.to_parquet(out_path, index=False, engine="pyarrow")

    meta_path = SIDECAR_DIR / f"{video_name}_tracking_source.json"
    meta_path.write_text(
        json.dumps(
            {
                "video_name": video_name,
                "source": "yolo",
                "model_path": model_path,
                "confidence": confidence,
                "frame_stride": frame_stride,
                "processed_frames": processed,
                "detected_frames": detected_frame_count,
                "dense_rows": len(df),
                "output": str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            },
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    logger.info(
        "Saved YOLO tracks for %s: %d detected frame(s), stride=%d",
        video_name,
        detected_frame_count,
        frame_stride,
    )


def _frame_index_from_mask(path: Path) -> int:
    stem = path.stem
    digits = "".join(ch for ch in stem if ch.isdigit())
    if not digits:
        raise ValueError(f"Mask filename does not contain a frame number: {path.name}")
    value = int(digits)
    # XMem examples typically use 00000/00001-style sorted names. If masks are
    # 1-based, the extra terminal empty row below still keeps parquet dense.
    return max(0, value - 1)


def _bbox_from_mask(mask: np.ndarray, label: int) -> tuple[float, float, float, float] | None:
    ys, xs = np.where(mask == label)
    if len(xs) == 0 or len(ys) == 0:
        return None
    x1 = float(xs.min())
    y1 = float(ys.min())
    x2 = float(xs.max() + 1)
    y2 = float(ys.max() + 1)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def process_xmem_video(entry: dict[str, Any], xmem_cfg: dict[str, Any]) -> None:
    """Import XMem propagated mask PNGs and save the standard parquet file."""
    if not xmem_cfg.get("enabled", False):
        raise RuntimeError("XMem tracking source selected but tracking.xmem.enabled is false.")

    video_name = str(entry["video_name"])
    total_frames = int(entry.get("total_frames", 0))
    if total_frames <= 0:
        raise RuntimeError(f"Invalid total_frames for {video_name}: {total_frames}")

    mask_dir = _resolve_xmem_mask_dir(video_name, xmem_cfg)
    mask_paths = sorted([*mask_dir.glob("*.png"), *mask_dir.glob("*.jpg")])
    if not mask_paths:
        raise RuntimeError(f"No XMem mask images found in {mask_dir}")

    object_labels_cfg = dict(xmem_cfg.get("object_labels", {"0": 1, "1": 2}))
    object_labels = {int(person_id): int(label) for person_id, label in object_labels_cfg.items()}
    detections: dict[int, dict[int, tuple[float, float, float, float]]] = {}
    for mask_path in mask_paths:
        try:
            frame_idx = _frame_index_from_mask(mask_path)
        except ValueError:
            logger.warning("Skipping XMem mask with non-frame filename: %s", mask_path.name)
            continue
        if frame_idx >= total_frames:
            logger.warning("Skipping XMem mask outside video frame range: %s", mask_path.name)
            continue
        mask = np.asarray(Image.open(mask_path))
        if mask.ndim == 3:
            # Palette PNGs usually load as 2D labels. RGB masks are ambiguous,
            # so use the first channel only for explicit numeric labels.
            mask = mask[:, :, 0]
        frame_boxes: dict[int, tuple[float, float, float, float]] = {}
        for pid in _PERSON_IDS:
            label = object_labels.get(pid, pid + 1)
            bbox = _bbox_from_mask(mask, label)
            if bbox is not None:
                frame_boxes[pid] = bbox
        if frame_boxes:
            detections[frame_idx] = frame_boxes

    if not detections:
        raise RuntimeError(f"XMem masks did not contain configured object labels for {video_name}.")

    df = _dense_track_dataframe(detections, total_frames)
    SIDECAR_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SIDECAR_DIR / f"{video_name}_tracks.parquet"
    df.to_parquet(out_path, index=False, engine="pyarrow")

    meta_path = SIDECAR_DIR / f"{video_name}_tracking_source.json"
    meta_path.write_text(
        json.dumps(
            {
                "video_name": video_name,
                "source": "xmem",
                "mask_dir": str(mask_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "mask_files": len(mask_paths),
                "detected_frames": len(detections),
                "dense_rows": len(df),
                "object_labels": {str(k): v for k, v in object_labels.items()},
                "output": str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            },
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    logger.info(
        "Saved XMem tracks for %s: %d mask frame(s), rows=%d",
        video_name,
        len(detections),
        len(df),
    )


def process_video(entry: dict[str, Any], tracking: dict[str, Any], source_override: str | None) -> None:
    source = source_override or str(tracking.get("current_source", "existing_xml_bbox"))
    video_name = str(entry["video_name"])
    xml_path = _resolve_project_path(str(entry.get("xml_path", ""))) if entry.get("xml_path") else None

    if source == "auto":
        if xml_path and xml_path.exists():
            source = "existing_xml_bbox"
        elif tracking.get("yolo", {}).get("enabled", False):
            source = "yolo"
        else:
            raise RuntimeError(f"No available tracking source for {video_name}.")

    if source in {"existing_xml_bbox", "xml"}:
        out_path = SIDECAR_DIR / f"{video_name}_tracks.parquet"
        process_xml_video(entry)
        if not out_path.exists():
            raise RuntimeError(f"XML tracking did not produce expected output: {out_path}")
        meta_path = SIDECAR_DIR / f"{video_name}_tracking_source.json"
        meta_path.write_text(
            json.dumps(
                {
                    "video_name": video_name,
                    "source": "existing_xml_bbox",
                    "xml_path": str(entry.get("xml_path", "")),
                    "output": str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                },
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            ),
            encoding="utf-8",
        )
        return

    if source == "yolo":
        process_yolo_video(entry, tracking.get("yolo", {}))
        return

    if source == "xmem":
        process_xmem_video(entry, tracking.get("xmem", {}))
        return

    raise RuntimeError(f"Unsupported tracking source for {video_name}: {source}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run configured bbox/tracking backend.")
    parser.add_argument(
        "--videos-config",
        type=Path,
        default=CONFIGS_DIR / "pilot_videos.json",
        help="Path to the video manifest JSON.",
    )
    parser.add_argument(
        "--agent-config",
        type=Path,
        default=None,
        help="Path to agent/tracking config.",
    )
    parser.add_argument("--video-name", type=str, default=None)
    parser.add_argument(
        "--source",
        choices=["auto", "existing_xml_bbox", "xml", "yolo", "xmem"],
        default=None,
        help="Override tracking.current_source for this run.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if not args.videos_config.exists():
        raise SystemExit(f"Video manifest not found: {args.videos_config}")
    videos: list[dict[str, Any]] = json.loads(args.videos_config.read_text(encoding="utf-8"))
    if args.video_name:
        videos = [video for video in videos if video.get("video_name") == args.video_name]
        if not videos:
            raise SystemExit(f"Video '{args.video_name}' not found in {args.videos_config}")

    agent_config = _load_agent_config(args.agent_config)
    tracking = _tracking_config(agent_config)
    logger.info(
        "Tracking source=%s videos=%d",
        args.source or tracking.get("current_source", "existing_xml_bbox"),
        len(videos),
    )
    for entry in videos:
        process_video(entry, tracking, args.source)


if __name__ == "__main__":
    main()
