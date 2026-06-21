#!/usr/bin/env python3
"""Extract pose keypoints inside existing P0/P1 bbox tracks.

This stage deliberately does not track or segment fighters. It trusts the
existing XML/app bbox identities, crops each sampled candidate frame around the
P0/P1 boxes, runs a local pose model inside those ROIs, and writes pose sidecars
that can be folded into LLM evidence packets.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = PROJECT_ROOT / "configs"
SIDECARS_DIR = PROJECT_ROOT / "data" / "sidecars"

logger = logging.getLogger(__name__)

KEYPOINT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

DEFAULT_POSE_CONFIG: dict[str, Any] = {
    "enabled": True,
    "provider": "ultralytics_yolo_pose",
    "model_path": "data/models/yolov8n-pose.pt",
    "allow_auto_download": False,
    "confidence": 0.25,
    "keypoint_confidence": 0.15,
    "bbox_padding": 0.25,
    "imgsz": 640,
    "batch_size": 16,
    "max_det": 2,
}


@dataclass
class PoseTask:
    frame: int
    person: int
    bbox: tuple[float, float, float, float]
    crop_box: tuple[int, int, int, int]
    crop: np.ndarray


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _resolve_project_path(path_value: str) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def _load_agent_config(path: Path | None) -> dict[str, Any]:
    config_path = path or (CONFIGS_DIR / "agent_pipeline.json")
    if not config_path.exists():
        config_path = CONFIGS_DIR / "agent_pipeline.example.json"
    return _load_json(config_path)


def _pose_config(agent_config: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(DEFAULT_POSE_CONFIG)
    raw = agent_config.get("pose", {})
    if isinstance(raw, dict):
        cfg.update(raw)
    return cfg


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _round(value: Any, digits: int = 3) -> float | None:
    if not _finite(value):
        return None
    return round(float(value), digits)


def _native(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        value = float(obj)
        return round(value, 4) if math.isfinite(value) else None
    if isinstance(obj, float):
        return round(obj, 4) if math.isfinite(obj) else None
    if isinstance(obj, np.ndarray):
        return [_native(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_native(v) for v in obj]
    return obj


def _valid_bbox(row: pd.Series, person: int) -> tuple[float, float, float, float] | None:
    values = tuple(float(row[f"p{person}_{suffix}"]) for suffix in ("x1", "y1", "x2", "y2"))
    if not all(_finite(v) for v in values):
        return None
    x1, y1, x2, y2 = values
    if x2 <= x1 or y2 <= y1:
        return None
    return values


def _padded_crop_box(
    bbox: tuple[float, float, float, float],
    *,
    width: int,
    height: int,
    padding: float,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    px = bw * padding
    py = bh * padding
    left = max(0, int(math.floor(x1 - px)))
    top = max(0, int(math.floor(y1 - py)))
    right = min(width, int(math.ceil(x2 + px)))
    bottom = min(height, int(math.ceil(y2 + py)))
    return left, top, right, bottom


def _empty_rows(
    *,
    video_name: str,
    frame: int,
    person: int,
    bbox: tuple[float, float, float, float] | None,
    crop_box: tuple[int, int, int, int] | None,
    reason: str,
) -> list[dict[str, Any]]:
    x1, y1, x2, y2 = bbox if bbox is not None else (None, None, None, None)
    cx1, cy1, cx2, cy2 = crop_box if crop_box is not None else (None, None, None, None)
    rows = []
    for kid, name in enumerate(KEYPOINT_NAMES):
        rows.append(
            {
                "video_name": video_name,
                "frame": int(frame),
                "person": int(person),
                "keypoint_id": kid,
                "keypoint_name": name,
                "x": None,
                "y": None,
                "confidence": 0.0,
                "detected": False,
                "pose_score": 0.0,
                "bbox_x1": x1,
                "bbox_y1": y1,
                "bbox_x2": x2,
                "bbox_y2": y2,
                "crop_x1": cx1,
                "crop_y1": cy1,
                "crop_x2": cx2,
                "crop_y2": cy2,
                "missing_reason": reason,
            }
        )
    return rows


def _select_detection(result: Any) -> tuple[np.ndarray | None, np.ndarray | None, float]:
    keypoints = getattr(result, "keypoints", None)
    if keypoints is None or keypoints.xy is None:
        return None, None, 0.0
    xy = keypoints.xy.detach().cpu().numpy()
    if xy.size == 0:
        return None, None, 0.0
    conf_obj = getattr(keypoints, "conf", None)
    if conf_obj is None:
        conf = np.ones((xy.shape[0], xy.shape[1]), dtype=np.float32)
    else:
        conf = conf_obj.detach().cpu().numpy()

    best_idx = 0
    best_score = -1.0
    for idx in range(xy.shape[0]):
        kp_conf = conf[idx]
        valid = kp_conf > 0.05
        if not valid.any():
            score = 0.0
        else:
            score = float(np.mean(kp_conf[valid]) * (np.sum(valid) / len(KEYPOINT_NAMES)))
        if score > best_score:
            best_idx = idx
            best_score = score
    return xy[best_idx], conf[best_idx], max(0.0, best_score)


def _rows_from_result(
    *,
    video_name: str,
    task: PoseTask,
    result: Any,
) -> list[dict[str, Any]]:
    xy, conf, pose_score = _select_detection(result)
    if xy is None or conf is None:
        return _empty_rows(
            video_name=video_name,
            frame=task.frame,
            person=task.person,
            bbox=task.bbox,
            crop_box=task.crop_box,
            reason="pose_not_detected",
        )

    crop_x1, crop_y1, crop_x2, crop_y2 = task.crop_box
    bbox_x1, bbox_y1, bbox_x2, bbox_y2 = task.bbox
    rows = []
    for kid, name in enumerate(KEYPOINT_NAMES):
        kconf = float(conf[kid]) if kid < len(conf) and _finite(conf[kid]) else 0.0
        if kid < len(xy) and kconf > 0.0 and _finite(xy[kid][0]) and _finite(xy[kid][1]):
            x = float(xy[kid][0]) + crop_x1
            y = float(xy[kid][1]) + crop_y1
            detected = True
            reason = ""
        else:
            x = None
            y = None
            detected = False
            reason = "keypoint_missing"
        rows.append(
            {
                "video_name": video_name,
                "frame": int(task.frame),
                "person": int(task.person),
                "keypoint_id": kid,
                "keypoint_name": name,
                "x": _round(x),
                "y": _round(y),
                "confidence": _round(kconf, 4) or 0.0,
                "detected": detected,
                "pose_score": _round(pose_score, 4) or 0.0,
                "bbox_x1": _round(bbox_x1),
                "bbox_y1": _round(bbox_y1),
                "bbox_x2": _round(bbox_x2),
                "bbox_y2": _round(bbox_y2),
                "crop_x1": int(crop_x1),
                "crop_y1": int(crop_y1),
                "crop_x2": int(crop_x2),
                "crop_y2": int(crop_y2),
                "missing_reason": reason,
            }
        )
    return rows


def _read_frame(cap: Any, frame_idx: int) -> np.ndarray | None:
    import cv2

    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
    ok, frame = cap.read()
    if ok and frame is not None:
        return frame
    for offset in (-1, 1, -2, 2, -5, 5):
        probe = int(frame_idx) + offset
        if probe < 0:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, probe)
        ok, frame = cap.read()
        if ok and frame is not None:
            return frame
    return None


def _load_frame_sheets(video_name: str, *, required: bool) -> list[dict[str, Any]]:
    path = SIDECARS_DIR / f"{video_name}_frame_sheets.json"
    if path.exists():
        rows = _load_json(path)
        if isinstance(rows, list):
            return rows
    candidates_path = SIDECARS_DIR / f"{video_name}_candidates.json"
    if not candidates_path.exists():
        if not required:
            return []
        raise FileNotFoundError(f"Missing frame sheets and candidates for {video_name}")
    rows = _load_json(candidates_path)
    if not isinstance(rows, list):
        raise ValueError(f"Candidate sidecar must be a list: {candidates_path}")
    # Conservative fallback: pose at start/mid/end when frame sheets are absent.
    for row in rows:
        start = int(row["start_frame"])
        end = int(row["end_frame"])
        mid = int(round((start + end) / 2))
        row["sampled_frames"] = sorted(set([start, mid, end]))
    return rows


def _sample_full_video_frames(*, total_frames: int, fps: float, sample_fps: float) -> list[int]:
    if sample_fps <= 0 or total_frames <= 0 or fps <= 0:
        return []
    step = max(1, int(round(fps / sample_fps)))
    frames = list(range(0, total_frames, step))
    last_frame = total_frames - 1
    if frames and frames[-1] != last_frame:
        frames.append(last_frame)
    return sorted(set(frames))


def _collect_sampled_frames(frame_sheets: list[dict[str, Any]]) -> list[int]:
    frames: set[int] = set()
    for sheet in frame_sheets:
        for frame in sheet.get("sampled_frames", []):
            if _finite(frame):
                frames.add(int(frame))
    return sorted(frames)


def _build_pose_tasks(
    *,
    video_name: str,
    video_path: Path,
    tracks_df: pd.DataFrame,
    frame_indices: list[int],
    padding: float,
) -> tuple[list[PoseTask], list[dict[str, Any]]]:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    tasks: list[PoseTask] = []
    rows: list[dict[str, Any]] = []
    indexed_tracks = tracks_df.set_index("frame", drop=False)

    try:
        for frame_idx in frame_indices:
            if frame_idx not in indexed_tracks.index:
                for pid in (0, 1):
                    rows.extend(
                        _empty_rows(
                            video_name=video_name,
                            frame=frame_idx,
                            person=pid,
                            bbox=None,
                            crop_box=None,
                            reason="track_row_missing",
                        )
                    )
                continue
            frame = _read_frame(cap, frame_idx)
            if frame is None:
                for pid in (0, 1):
                    bbox = _valid_bbox(indexed_tracks.loc[frame_idx], pid)
                    rows.extend(
                        _empty_rows(
                            video_name=video_name,
                            frame=frame_idx,
                            person=pid,
                            bbox=bbox,
                            crop_box=None,
                            reason="video_frame_missing",
                        )
                    )
                continue

            height, width = frame.shape[:2]
            track_row = indexed_tracks.loc[frame_idx]
            for pid in (0, 1):
                bbox = _valid_bbox(track_row, pid)
                if bbox is None:
                    rows.extend(
                        _empty_rows(
                            video_name=video_name,
                            frame=frame_idx,
                            person=pid,
                            bbox=None,
                            crop_box=None,
                            reason="bbox_missing",
                        )
                    )
                    continue
                crop_box = _padded_crop_box(bbox, width=width, height=height, padding=padding)
                left, top, right, bottom = crop_box
                if right - left < 16 or bottom - top < 16:
                    rows.extend(
                        _empty_rows(
                            video_name=video_name,
                            frame=frame_idx,
                            person=pid,
                            bbox=bbox,
                            crop_box=crop_box,
                            reason="bbox_too_small",
                        )
                    )
                    continue
                crop = frame[top:bottom, left:right].copy()
                tasks.append(
                    PoseTask(
                        frame=frame_idx,
                        person=pid,
                        bbox=bbox,
                        crop_box=crop_box,
                        crop=crop,
                    )
                )
    finally:
        cap.release()
    return tasks, rows


def _load_pose_model(pose_cfg: dict[str, Any]) -> Any:
    if pose_cfg.get("provider") != "ultralytics_yolo_pose":
        raise RuntimeError(f"Unsupported pose provider: {pose_cfg.get('provider')}")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Pose extraction requires the optional ultralytics package. "
            "Install it or run the pipeline with --skip-pose."
        ) from exc

    model_path = _resolve_project_path(str(pose_cfg.get("model_path", "")))
    if not model_path.exists():
        if pose_cfg.get("allow_auto_download", False):
            logger.warning("Pose model missing; allowing Ultralytics auto-download: %s", model_path)
            return YOLO(model_path.name)
        raise FileNotFoundError(
            f"Pose model weights not found: {model_path}. Put yolov8n-pose.pt there "
            "or set pose.allow_auto_download=true temporarily."
        )
    return YOLO(str(model_path))


def _run_pose_model(
    *,
    model: Any,
    tasks: list[PoseTask],
    pose_cfg: dict[str, Any],
    video_name: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    batch_size = max(1, int(pose_cfg.get("batch_size", 16)))
    conf = float(pose_cfg.get("confidence", 0.25))
    imgsz = int(pose_cfg.get("imgsz", 640))
    max_det = int(pose_cfg.get("max_det", 2))

    for offset in range(0, len(tasks), batch_size):
        batch = tasks[offset: offset + batch_size]
        crops = [task.crop for task in batch]
        results = model.predict(
            crops,
            conf=conf,
            imgsz=imgsz,
            max_det=max_det,
            verbose=False,
        )
        for task, result in zip(batch, results):
            rows.extend(_rows_from_result(video_name=video_name, task=task, result=result))
    return rows


def _point(frame_df: pd.DataFrame, name: str, *, min_conf: float) -> tuple[float, float] | None:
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


def _range(values: list[float]) -> float | None:
    clean = [float(v) for v in values if _finite(v)]
    if not clean:
        return None
    return max(clean) - min(clean)


def _line_angle_range(values: list[float]) -> float | None:
    """Range for orientation lines where 180 and -180 describe the same line."""
    folded = [((float(v) + 90.0) % 180.0) - 90.0 for v in values if _finite(v)]
    return _range(folded)


def _person_summary(
    pose_df: pd.DataFrame,
    *,
    sampled_frames: list[int],
    person: int,
    keypoint_confidence: float,
) -> dict[str, Any]:
    sub = pose_df[
        (pose_df["person"] == person)
        & (pose_df["frame"].isin(sampled_frames))
    ].copy()
    if sub.empty:
        return {
            "available": False,
            "sampled_frames": len(sampled_frames),
            "detected_frames": 0,
            "available_ratio": 0.0,
            "warnings": ["pose_rows_missing"],
        }

    detected_frames = int(
        sub[sub["detected"].astype(bool)].groupby("frame").size().shape[0]
    )
    available_ratio = detected_frames / max(len(sampled_frames), 1)
    valid = sub[sub["detected"].astype(bool) & (sub["confidence"] >= keypoint_confidence)]

    left_ext: list[float] = []
    right_ext: list[float] = []
    wrist_x_norms: dict[str, list[float]] = {"left_wrist": [], "right_wrist": []}
    high_guard = 0
    low_hands = 0
    guard_frames = 0
    nose_x: list[float] = []
    nose_y: list[float] = []
    shoulder_angles: list[float] = []
    torso_lean_angles: list[float] = []

    for _frame, frame_df in sub.groupby("frame"):
        dims = _bbox_dims(frame_df)
        if dims is None:
            continue
        x1, y1, _x2, _y2, bw, bh = dims
        left_shoulder = _point(frame_df, "left_shoulder", min_conf=keypoint_confidence)
        right_shoulder = _point(frame_df, "right_shoulder", min_conf=keypoint_confidence)
        left_wrist = _point(frame_df, "left_wrist", min_conf=keypoint_confidence)
        right_wrist = _point(frame_df, "right_wrist", min_conf=keypoint_confidence)
        left_hip = _point(frame_df, "left_hip", min_conf=keypoint_confidence)
        right_hip = _point(frame_df, "right_hip", min_conf=keypoint_confidence)
        nose = _point(frame_df, "nose", min_conf=keypoint_confidence)

        if left_wrist and left_shoulder:
            left_ext.append(_distance_norm(left_wrist, left_shoulder, bh))
            wrist_x_norms["left_wrist"].append((left_wrist[0] - x1) / max(bw, 1.0))
        if right_wrist and right_shoulder:
            right_ext.append(_distance_norm(right_wrist, right_shoulder, bh))
            wrist_x_norms["right_wrist"].append((right_wrist[0] - x1) / max(bw, 1.0))

        shoulder_ys = [p[1] for p in (left_shoulder, right_shoulder) if p is not None]
        wrist_ys = [p[1] for p in (left_wrist, right_wrist) if p is not None]
        if shoulder_ys and wrist_ys:
            guard_frames += 1
            shoulder_y = float(np.mean(shoulder_ys))
            if min(wrist_ys) <= shoulder_y + 0.18 * bh:
                high_guard += 1
            if len(wrist_ys) >= 2 and all(wy >= shoulder_y + 0.25 * bh for wy in wrist_ys):
                low_hands += 1

        if nose:
            nose_x.append((nose[0] - x1) / max(bw, 1.0))
            nose_y.append((nose[1] - y1) / max(bh, 1.0))

        if left_shoulder and right_shoulder:
            shoulder_angles.append(
                math.degrees(
                    math.atan2(
                        right_shoulder[1] - left_shoulder[1],
                        right_shoulder[0] - left_shoulder[0],
                    )
                )
            )
        if left_shoulder and right_shoulder and left_hip and right_hip:
            shoulder_mid = (
                (left_shoulder[0] + right_shoulder[0]) / 2.0,
                (left_shoulder[1] + right_shoulder[1]) / 2.0,
            )
            hip_mid = (
                (left_hip[0] + right_hip[0]) / 2.0,
                (left_hip[1] + right_hip[1]) / 2.0,
            )
            torso_lean_angles.append(
                math.degrees(
                    math.atan2(
                        hip_mid[0] - shoulder_mid[0],
                        max(hip_mid[1] - shoulder_mid[1], 1.0),
                    )
                )
            )

    high_ratio = high_guard / max(guard_frames, 1)
    low_ratio = low_hands / max(guard_frames, 1)
    if available_ratio < 0.25:
        guard_estimate = "unknown_low_pose_coverage"
    elif high_ratio >= 0.5:
        guard_estimate = "high_guard_like"
    elif low_ratio >= 0.5:
        guard_estimate = "low_hands_like"
    else:
        guard_estimate = "mixed_or_unknown"

    max_left = max(left_ext) if left_ext else None
    max_right = max(right_ext) if right_ext else None
    max_ext = max([v for v in (max_left, max_right) if v is not None], default=None)
    cues: list[str] = []
    if max_ext is not None and max_ext >= 0.5:
        cues.append("wrist_far_from_shoulder")
    if high_ratio >= 0.5:
        cues.append("hands_near_head_or_shoulders")
    if low_ratio >= 0.5:
        cues.append("hands_low_relative_to_shoulders")
    if (_range(nose_y) or 0.0) >= 0.12:
        cues.append("head_level_changes")
    shoulder_angle_range = _line_angle_range(shoulder_angles)
    if (shoulder_angle_range or 0.0) >= 12.0:
        cues.append("shoulder_rotation_changes")

    return _native(
        {
            "available": detected_frames > 0,
            "sampled_frames": len(sampled_frames),
            "detected_frames": detected_frames,
            "available_ratio": available_ratio,
            "mean_keypoint_confidence": float(valid["confidence"].mean()) if not valid.empty else 0.0,
            "guard_estimate": guard_estimate,
            "high_guard_frame_ratio": high_ratio,
            "low_hands_frame_ratio": low_ratio,
            "max_left_wrist_extension_norm": max_left,
            "max_right_wrist_extension_norm": max_right,
            "max_any_wrist_extension_norm": max_ext,
            "left_wrist_horizontal_range_norm": _range(wrist_x_norms["left_wrist"]),
            "right_wrist_horizontal_range_norm": _range(wrist_x_norms["right_wrist"]),
            "head_horizontal_range_norm": _range(nose_x),
            "head_vertical_range_norm": _range(nose_y),
            "shoulder_line_angle_range_deg": shoulder_angle_range,
            "torso_lean_angle_range_deg": _range(torso_lean_angles),
            "dominant_pose_cues": cues,
            "warnings": [] if available_ratio >= 0.5 else ["low_pose_coverage"],
        }
    )


def _interaction_summary(
    pose_df: pd.DataFrame,
    *,
    sampled_frames: list[int],
    keypoint_confidence: float,
) -> dict[str, Any]:
    head_names = ["nose", "left_eye", "right_eye", "left_ear", "right_ear"]
    torso_names = ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]
    wrist_names = ["left_wrist", "right_wrist"]
    p0_to_p1_head: list[float] = []
    p1_to_p0_head: list[float] = []
    p0_to_p1_torso: list[float] = []
    p1_to_p0_torso: list[float] = []

    def points(frame_df: pd.DataFrame, names: list[str]) -> list[tuple[float, float]]:
        out = []
        for name in names:
            p = _point(frame_df, name, min_conf=keypoint_confidence)
            if p is not None:
                out.append(p)
        return out

    def min_dist(
        attackers: list[tuple[float, float]],
        defenders: list[tuple[float, float]],
        defender_dims: tuple[float, float, float, float, float, float] | None,
    ) -> float | None:
        if not attackers or not defenders or defender_dims is None:
            return None
        normalizer = defender_dims[5]
        return min(_distance_norm(a, d, normalizer) for a in attackers for d in defenders)

    for frame in sampled_frames:
        p0 = pose_df[(pose_df["frame"] == frame) & (pose_df["person"] == 0)]
        p1 = pose_df[(pose_df["frame"] == frame) & (pose_df["person"] == 1)]
        if p0.empty or p1.empty:
            continue
        p0_wrists = points(p0, wrist_names)
        p1_wrists = points(p1, wrist_names)
        p0_head = points(p0, head_names)
        p1_head = points(p1, head_names)
        p0_torso = points(p0, torso_names)
        p1_torso = points(p1, torso_names)
        p0_dims = _bbox_dims(p0)
        p1_dims = _bbox_dims(p1)
        for target, value in (
            (p0_to_p1_head, min_dist(p0_wrists, p1_head, p1_dims)),
            (p1_to_p0_head, min_dist(p1_wrists, p0_head, p0_dims)),
            (p0_to_p1_torso, min_dist(p0_wrists, p1_torso, p1_dims)),
            (p1_to_p0_torso, min_dist(p1_wrists, p0_torso, p0_dims)),
        ):
            if value is not None and _finite(value):
                target.append(value)

    def close_count(values: list[float], threshold: float) -> int:
        return sum(1 for value in values if value <= threshold)

    return _native(
        {
            "p0_wrist_to_p1_head_min_norm": min(p0_to_p1_head) if p0_to_p1_head else None,
            "p1_wrist_to_p0_head_min_norm": min(p1_to_p0_head) if p1_to_p0_head else None,
            "p0_wrist_to_p1_torso_min_norm": min(p0_to_p1_torso) if p0_to_p1_torso else None,
            "p1_wrist_to_p0_torso_min_norm": min(p1_to_p0_torso) if p1_to_p0_torso else None,
            "p0_wrist_near_p1_head_frames": close_count(p0_to_p1_head, 0.25),
            "p1_wrist_near_p0_head_frames": close_count(p1_to_p0_head, 0.25),
            "p0_wrist_near_p1_torso_frames": close_count(p0_to_p1_torso, 0.3),
            "p1_wrist_near_p0_torso_frames": close_count(p1_to_p0_torso, 0.3),
        }
    )


def _candidate_summaries(
    *,
    video_name: str,
    frame_sheets: list[dict[str, Any]],
    pose_df: pd.DataFrame,
    keypoint_confidence: float,
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for sheet in frame_sheets:
        sampled_frames = [int(frame) for frame in sheet.get("sampled_frames", []) if _finite(frame)]
        pose = {
            "available": bool(sampled_frames),
            "source": "ultralytics_yolo_pose_on_existing_bboxes",
            "sampled_frames": sampled_frames,
            "person_0": _person_summary(
                pose_df,
                sampled_frames=sampled_frames,
                person=0,
                keypoint_confidence=keypoint_confidence,
            ),
            "person_1": _person_summary(
                pose_df,
                sampled_frames=sampled_frames,
                person=1,
                keypoint_confidence=keypoint_confidence,
            ),
            "interaction": _interaction_summary(
                pose_df,
                sampled_frames=sampled_frames,
                keypoint_confidence=keypoint_confidence,
            ),
        }
        summaries.append(
            _native(
                {
                    "candidate_id": sheet["candidate_id"],
                    "video_name": video_name,
                    "start_frame": int(sheet["start_frame"]),
                    "end_frame": int(sheet["end_frame"]),
                    "pose": pose,
                }
            )
        )
    return summaries


def process_video(
    entry: dict[str, Any],
    *,
    pose_cfg: dict[str, Any],
    force: bool,
    sample_fps: float,
    keypoints_only: bool,
) -> None:
    video_name = str(entry["video_name"])
    keypoints_path = SIDECARS_DIR / f"{video_name}_pose_keypoints.parquet"
    summary_path = SIDECARS_DIR / f"{video_name}_pose_summary.json"

    tracks_path = SIDECARS_DIR / f"{video_name}_tracks.parquet"
    if not tracks_path.exists():
        raise FileNotFoundError(f"Tracking parquet not found: {tracks_path}")
    video_path = _resolve_project_path(str(entry["video_path"]))
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    frame_sheets = _load_frame_sheets(video_name, required=sample_fps <= 0 and not keypoints_only)
    sheet_frames = _collect_sampled_frames(frame_sheets)
    dense_frames = _sample_full_video_frames(
        total_frames=int(entry.get("total_frames", 0)),
        fps=float(entry.get("fps", 0.0)),
        sample_fps=sample_fps,
    )
    sampled_frames = sorted(set(sheet_frames) | set(dense_frames))
    if not sampled_frames:
        raise RuntimeError(f"No sampled frames available for pose extraction: {video_name}")

    tracks_df = pd.read_parquet(tracks_path)

    existing_pose_df: pd.DataFrame | None = None
    existing_frames: set[int] = set()
    if keypoints_path.exists() and not force:
        existing_pose_df = pd.read_parquet(keypoints_path)
        if "frame" in existing_pose_df:
            existing_frames = {int(frame) for frame in existing_pose_df["frame"].dropna().unique()}

    missing_frames = [frame for frame in sampled_frames if frame not in existing_frames]
    rows: list[dict[str, Any]] = []
    tasks, rows = _build_pose_tasks(
        video_name=video_name,
        video_path=video_path,
        tracks_df=tracks_df,
        frame_indices=missing_frames if existing_pose_df is not None and not force else sampled_frames,
        padding=float(pose_cfg.get("bbox_padding", 0.25)),
    )
    logger.info(
        "%s: pose crops=%d sampled_frames=%d missing_frames=%d sample_fps=%.3f",
        video_name,
        len(tasks),
        len(sampled_frames),
        len(missing_frames) if existing_pose_df is not None and not force else len(sampled_frames),
        sample_fps,
    )

    if tasks:
        model = _load_pose_model(pose_cfg)
        rows.extend(
            _run_pose_model(
                model=model,
                tasks=tasks,
                pose_cfg=pose_cfg,
                video_name=video_name,
            )
        )

    new_pose_df = pd.DataFrame(rows)
    if existing_pose_df is not None and not force:
        pose_df = pd.concat([existing_pose_df, new_pose_df], ignore_index=True)
    else:
        pose_df = new_pose_df
    if not pose_df.empty:
        pose_df = (
            pose_df
            .drop_duplicates(["frame", "person", "keypoint_id"], keep="last")
            .sort_values(["frame", "person", "keypoint_id"])
            .reset_index(drop=True)
        )
    keypoints_path.parent.mkdir(parents=True, exist_ok=True)
    pose_df.to_parquet(keypoints_path, index=False, engine="pyarrow")

    if keypoints_only:
        logger.info("Saved dense pose keypoints for %s; skipping candidate summaries.", video_name)
        return

    if not frame_sheets:
        logger.info("No frame sheets available for %s; pose summary will be empty.", video_name)

    summaries = _candidate_summaries(
        video_name=video_name,
        frame_sheets=frame_sheets,
        pose_df=pose_df,
        keypoint_confidence=float(pose_cfg.get("keypoint_confidence", 0.15)),
    )
    summary_path.write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    detected_frames = (
        int(pose_df[pose_df["detected"].astype(bool)].groupby(["frame", "person"]).size().shape[0])
        if not pose_df.empty
        else 0
    )
    logger.info(
        "Saved pose sidecars for %s: keypoint_rows=%d detected_frame_persons=%d summaries=%d",
        video_name,
        len(pose_df),
        detected_frames,
        len(summaries),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract pose keypoints inside existing bbox tracks.")
    parser.add_argument(
        "--videos-config",
        type=Path,
        default=CONFIGS_DIR / "pilot_videos.json",
        help="Path to video manifest JSON.",
    )
    parser.add_argument(
        "--agent-config",
        type=Path,
        default=None,
        help="Path to agent config containing the optional pose block.",
    )
    parser.add_argument("--video-name", type=str, default=None)
    parser.add_argument("--force", action="store_true", help="Regenerate pose sidecars.")
    parser.add_argument(
        "--sample-fps",
        type=float,
        default=0.0,
        help="Also sample the full video at this FPS for dense pre-candidate pose evidence.",
    )
    parser.add_argument(
        "--keypoints-only",
        action="store_true",
        help="Write dense keypoint parquet only; skip candidate pose summary generation.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if not args.videos_config.exists():
        raise SystemExit(f"Video manifest not found: {args.videos_config}")
    agent_config = _load_agent_config(args.agent_config)
    pose_cfg = _pose_config(agent_config)
    if not pose_cfg.get("enabled", True):
        logger.info("Pose extraction disabled in config; skipping.")
        return

    videos: list[dict[str, Any]] = _load_json(args.videos_config)
    if args.video_name:
        videos = [entry for entry in videos if entry.get("video_name") == args.video_name]
        if not videos:
            raise SystemExit(f"No video with video_name={args.video_name!r}")

    for entry in videos:
        process_video(
            entry,
            pose_cfg=pose_cfg,
            force=args.force,
            sample_fps=args.sample_fps,
            keypoints_only=args.keypoints_only,
        )


if __name__ == "__main__":
    main()
