#!/usr/bin/env python3
"""Convert model predictions to app-compatible annotation files.

By default the exporter reads the canonical agent sidecar:

- ``data/sidecars/{video_name}_agent_predictions.json``

The older direct-Qwen sidecar can still be exported with ``--source qwen`` for
experiments, but it is never selected by default.

The final envelope remains the existing annotation app JSON format.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"
SIDECARS_DIR = DATA_DIR / "sidecars"
OUTPUTS_DIR = DATA_DIR / "outputs"
DEFAULT_APP_FPS = 10.0
VALID_ACTION_IDS = {*range(1, 21), 99}
NEUTRAL_ACTION_ID = 8
PUNCH_ACTION_IDS = {1, 2, 3, 4, 5, 6, 7, 99}

logger = logging.getLogger(__name__)


def _prediction_path(video_name: str, source: str) -> Path:
    if source == "agent":
        return SIDECARS_DIR / f"{video_name}_agent_predictions.json"
    if source == "qwen":
        return SIDECARS_DIR / f"{video_name}_qwen_vision_predictions.json"
    raise ValueError(f"Unsupported prediction source: {source}")


def _resolve_prediction_source(video_name: str, source: str) -> tuple[str, Path] | None:
    if source != "auto":
        return source, _prediction_path(video_name, source)

    candidates = [
        ("agent", _prediction_path(video_name, "agent")),
        ("qwen", _prediction_path(video_name, "qwen")),
    ]
    existing = [(name, path) for name, path in candidates if path.exists()]
    if not existing:
        return None

    selected_name, selected_path = next(
        ((name, path) for name, path in existing if name == "agent"),
        existing[0],
    )
    skipped = ", ".join(name for name, _ in existing if name != selected_name)
    if skipped:
        logger.info(
            "%s auto-selected %s predictions; skipped non-default source(s): %s",
            video_name,
            selected_name,
            skipped,
        )
    else:
        logger.info("%s auto-selected %s predictions", video_name, selected_name)
    return selected_name, selected_path


def _expected_candidate_ids(video_name: str) -> set[str]:
    frame_sheets_path = SIDECARS_DIR / f"{video_name}_frame_sheets.json"
    if frame_sheets_path.exists():
        sheets = json.loads(frame_sheets_path.read_text(encoding="utf-8"))
        return {str(sheet["candidate_id"]) for sheet in sheets}

    candidates_path = SIDECARS_DIR / f"{video_name}_candidates.json"
    if candidates_path.exists():
        candidates = json.loads(candidates_path.read_text(encoding="utf-8"))
        return {str(candidate["candidate_id"]) for candidate in candidates}
    return set()


def _expected_candidate_ranges(video_name: str) -> dict[str, tuple[int, int]]:
    frame_sheets_path = SIDECARS_DIR / f"{video_name}_frame_sheets.json"
    source_path = frame_sheets_path
    if not source_path.exists():
        source_path = SIDECARS_DIR / f"{video_name}_candidates.json"
    if not source_path.exists():
        return {}
    rows = json.loads(source_path.read_text(encoding="utf-8"))
    ranges: dict[str, tuple[int, int]] = {}
    for row in rows:
        ranges[str(row["candidate_id"])] = (int(row["start_frame"]), int(row["end_frame"]))
    return ranges


def _delete_stale_output(video_name: str, reason: str) -> None:
    stale_output = OUTPUTS_DIR / f"{video_name}_annotation.json"
    if stale_output.exists():
        stale_output.unlink()
        logger.warning(
            "Deleted stale output for '%s' because %s: %s",
            video_name,
            reason,
            stale_output,
        )


def _validate_segment(seg: dict, total_frames: int) -> list[str]:
    errors: list[str] = []
    action = seg.get("action")
    if not isinstance(action, int) or action not in VALID_ACTION_IDS:
        errors.append(f"action={action!r} not in valid actions {sorted(VALID_ACTION_IDS)}")
    outcome = seg.get("outcome")
    if not isinstance(outcome, int) or not (0 <= outcome <= 5):
        errors.append(f"outcome={outcome!r} not in [0,5]")
    posture = seg.get("posture")
    if not isinstance(posture, int) or not (0 <= posture <= 5):
        errors.append(f"posture={posture!r} not in [0,5]")
    person = seg.get("person")
    if person not in (0, 1):
        errors.append(f"person={person!r} not in {0,1}")
    start = seg.get("start")
    end = seg.get("end")
    if not isinstance(start, int) or not isinstance(end, int):
        errors.append(f"start/end must be int, got start={start!r} end={end!r}")
    elif not (0 <= start <= end < total_frames):
        errors.append(f"frame range invalid: start={start}, end={end}, total_frames={total_frames}")
    return errors


def _temporal_iou(seg_a: dict, seg_b: dict) -> float:
    inter_start = max(seg_a["start"], seg_b["start"])
    inter_end = min(seg_a["end"], seg_b["end"])
    intersection = max(0, inter_end - inter_start + 1)
    len_a = seg_a["end"] - seg_a["start"] + 1
    len_b = seg_b["end"] - seg_b["start"] + 1
    union = len_a + len_b - intersection
    return intersection / union if union > 0 else 0.0


def _scale_frame(frame: int, source_fps: float, output_fps: float, total_frames: int) -> int:
    if source_fps <= 0:
        return max(0, min(total_frames - 1, int(frame)))
    scaled = int(round(frame * output_fps / source_fps))
    return max(0, min(total_frames - 1, scaled))


def _merge_same_label(segments: list[dict], gap_frames: int) -> list[dict]:
    if not segments:
        return []
    ordered = sorted(
        segments,
        key=lambda s: (s["person"], s["action"], s["outcome"], s["posture"], s["start"]),
    )
    merged: list[dict] = []
    for seg in ordered:
        if not merged:
            merged.append(seg)
            continue
        prev = merged[-1]
        same_label = (
            prev["person"] == seg["person"]
            and prev["action"] == seg["action"]
            and prev["outcome"] == seg["outcome"]
            and prev["posture"] == seg["posture"]
        )
        can_merge = same_label and prev["action"] not in PUNCH_ACTION_IDS
        if can_merge and seg["start"] - prev["end"] <= gap_frames:
            prev["end"] = max(prev["end"], seg["end"])
            prev["_confidence"] = max(prev.get("_confidence", 0.0), seg.get("_confidence", 0.0))
        else:
            merged.append(seg)
    return merged


def _nms_segments(segments: list[dict], iou_threshold: float) -> list[dict]:
    kept: list[dict] = []
    groups: dict[tuple[int, int, int, int], list[dict]] = {}
    for seg in segments:
        key = (seg["person"], seg["action"], seg["outcome"], seg["posture"])
        groups.setdefault(key, []).append(seg)
    for group_segments in groups.values():
        group_segments.sort(key=lambda s: s.get("_confidence", 0.0), reverse=True)
        group_kept: list[dict] = []
        for seg in group_segments:
            if all(_temporal_iou(seg, kept_seg) <= iou_threshold for kept_seg in group_kept):
                group_kept.append(seg)
        kept.extend(group_kept)
    kept.sort(key=lambda s: (s["start"], s["person"], -s.get("_confidence", 0.0)))
    return kept


def _strip_internal_fields(segments: list[dict]) -> list[dict]:
    return [
        {
            "start": seg["start"],
            "end": seg["end"],
            "person": seg["person"],
            "action": seg["action"],
            "outcome": seg["outcome"],
            "posture": seg["posture"],
        }
        for seg in segments
    ]


def export_video(
    video_cfg: dict,
    *,
    source: str,
    min_confidence: float,
    output_fps: float | None,
    merge_gap_sec: float,
    nms_iou: float,
) -> dict[str, int] | None:
    video_name: str = video_cfg["video_name"]
    source_fps: float = float(video_cfg["fps"])
    source_total_frames: int = int(video_cfg["total_frames"])
    duration: float = float(video_cfg["duration_sec"])
    height: int = int(video_cfg.get("height", 0))
    width: int = int(video_cfg.get("width", 0))
    src: str = video_cfg.get("video_path", "")

    export_fps = output_fps if output_fps is not None else min(source_fps, DEFAULT_APP_FPS)
    output_total_frames = int(duration * export_fps) if duration else int(
        round(source_total_frames * export_fps / source_fps)
    )
    output_total_frames = max(1, output_total_frames)

    resolved = _resolve_prediction_source(video_name, source)
    if resolved is None:
        _delete_stale_output(video_name, f"{source} predictions are missing")
        logger.error(
            "%s predictions missing for '%s'. Run a labeling pipeline first.",
            source,
            video_name,
        )
        return None
    resolved_source, predictions_path = resolved
    if not predictions_path.exists():
        _delete_stale_output(video_name, f"{resolved_source} predictions are missing")
        logger.error(
            "%s predictions missing for '%s'. Run the matching labeling pipeline first.",
            resolved_source,
            video_name,
        )
        return None
    predictions: list[dict] = json.loads(predictions_path.read_text(encoding="utf-8-sig"))
    expected_ids = _expected_candidate_ids(video_name)
    expected_ranges = _expected_candidate_ranges(video_name)
    if expected_ids:
        predicted_ids = {str(candidate.get("candidate_id", "")) for candidate in predictions}
        missing_ids = sorted(expected_ids - predicted_ids)
        extra_ids = sorted(predicted_ids - expected_ids)
        stale_ids: list[str] = []
        for candidate in predictions:
            candidate_id = str(candidate.get("candidate_id", ""))
            if candidate_id not in expected_ranges:
                continue
            expected_start, expected_end = expected_ranges[candidate_id]
            pred_start = candidate.get("candidate_start_frame")
            pred_end = candidate.get("candidate_end_frame")
            if pred_start is None or pred_end is None:
                stale_ids.append(candidate_id)
                continue
            try:
                pred_range = (int(pred_start), int(pred_end))
            except (TypeError, ValueError):
                stale_ids.append(candidate_id)
                continue
            if pred_range != (expected_start, expected_end):
                stale_ids.append(candidate_id)
        if missing_ids or extra_ids or stale_ids:
            _delete_stale_output(video_name, f"{resolved_source} predictions are incomplete")
            logger.error(
                "%s predictions incomplete/stale for '%s': missing=%d extra=%d stale=%d. "
                "Regenerate predictions without --limit, or use the labeler's force option if available.",
                resolved_source,
                video_name,
                len(missing_ids),
                len(extra_ids),
                len(stale_ids),
            )
            if missing_ids:
                logger.error("First missing candidate ids: %s", ", ".join(missing_ids[:10]))
            if stale_ids:
                logger.error("First stale candidate ids: %s", ", ".join(stale_ids[:10]))
            return None

    candidates_path = SIDECARS_DIR / f"{video_name}_candidates.json"
    cand_map = {}
    if candidates_path.exists():
        candidates_data = json.loads(candidates_path.read_text(encoding="utf-8"))
        cand_map = {c["candidate_id"]: c for c in candidates_data}

    segments: list[dict] = []
    above_threshold = 0
    neutral_suppressed = 0
    for candidate in predictions:
        cand_id = candidate.get("candidate_id", "")
        for ann in candidate.get("annotations", []):
            confidence = float(ann.get("confidence", 0.0))
            if confidence < min_confidence:
                continue
            action = int(ann.get("action", 8))
            if action == NEUTRAL_ACTION_ID:
                neutral_suppressed += 1
                continue
            above_threshold += 1

            if cand_id in cand_map:
                raw_start = int(ann.get("start_frame", cand_map[cand_id]["start_frame"]))
                raw_end = int(ann.get("end_frame", cand_map[cand_id]["end_frame"]))
            else:
                raw_start = int(ann.get("start_frame", ann.get("start", candidate.get("start_frame", 0))))
                raw_end = int(ann.get("end_frame", ann.get("end", candidate.get("end_frame", raw_start))))

            start = _scale_frame(raw_start, source_fps, export_fps, output_total_frames)
            end = _scale_frame(raw_end, source_fps, export_fps, output_total_frames)
            if end < start:
                start, end = end, start
            if start == end and end < output_total_frames - 1:
                end += 1

            seg = {
                "start": start,
                "end": end,
                "person": int(ann.get("person", 0)),
                "action": action,
                "outcome": int(ann.get("outcome", 0)),
                "posture": int(ann.get("posture", 0)),
                "_confidence": confidence,
                "_candidate_id": cand_id,
            }
            errs = _validate_segment(seg, output_total_frames)
            if errs:
                logger.warning(
                    "Invalid segment in '%s' candidate '%s': %s",
                    video_name,
                    cand_id or "?",
                    "; ".join(errs),
                )
                continue
            segments.append(seg)

    merge_gap_frames = max(0, int(round(merge_gap_sec * export_fps)))
    merged_segments = _merge_same_label(segments, merge_gap_frames)
    cleaned_segments = _nms_segments(merged_segments, nms_iou)
    public_segments = _strip_internal_fields(cleaned_segments)

    envelope = {
        "version": "0.1",
        "annotation": {
            "video": {
                "src": src,
                "fps": export_fps,
                "frames": output_total_frames,
                "duration": duration,
                "height": height,
                "width": width,
                "originalFrames": source_total_frames,
            },
            "skillAnnotationList": public_segments,
        },
    }

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUTS_DIR / f"{video_name}_annotation.json"
    out_path.write_text(
        json.dumps(envelope, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    summary = {
        "video": video_name,
        "total_candidates": len(predictions),
        "above_threshold": above_threshold,
        "neutral_suppressed": neutral_suppressed,
        "pre_cleanup_segments": len(segments),
        "exported_segments": len(public_segments),
    }
    logger.info(
        "%s -> source=%s fps=%.3f->%.3f frames=%d->%d candidates=%d above_threshold=%d neutral_suppressed=%d exported=%d",
        video_name,
        predictions_path.name,
        source_fps,
        export_fps,
        source_total_frames,
        output_total_frames,
        len(predictions),
        above_threshold,
        neutral_suppressed,
        len(public_segments),
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert AI agent predictions to app-compatible annotation JSON files.",
    )
    parser.add_argument(
        "--videos-config",
        type=Path,
        default=CONFIGS_DIR / "pilot_videos.json",
        help="Path to the video manifest JSON.",
    )
    parser.add_argument(
        "--source",
        choices=["auto", "agent", "qwen"],
        default="agent",
        help="Prediction sidecar to export. Defaults to the GPT-master agent sidecar. Use --source qwen explicitly for legacy Qwen outputs.",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.50,
        help=(
            "Minimum model confidence for exporting non-neutral annotations. "
            "Defaults to 0.50 so low-volume videos do not become empty when agents disagree."
        ),
    )
    parser.add_argument(
        "--output-fps",
        type=float,
        default=None,
        help=(
            "Optional app timeline FPS. Defaults to min(source FPS, 10), matching the "
            "annotation app's default video extraction FPS."
        ),
    )
    parser.add_argument("--merge-gap-sec", type=float, default=0.5)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument(
        "--video-name",
        help="Export a single pilot video by name.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)

    pilot_path = args.videos_config
    if not pilot_path.exists():
        logger.error("pilot_videos.json not found at %s", pilot_path)
        sys.exit(1)

    pilot_videos: list[dict] = json.loads(pilot_path.read_text(encoding="utf-8"))
    if not pilot_videos:
        logger.warning("pilot_videos.json is empty - nothing to export")
        return
    if args.video_name:
        pilot_videos = [v for v in pilot_videos if v.get("video_name") == args.video_name]
        if not pilot_videos:
            logger.error("Video '%s' not found in %s", args.video_name, pilot_path)
            sys.exit(1)

    summaries: list[dict] = []
    failures = 0
    for video_cfg in pilot_videos:
        result = export_video(
            video_cfg,
            source=args.source,
            min_confidence=args.min_confidence,
            output_fps=args.output_fps,
            merge_gap_sec=args.merge_gap_sec,
            nms_iou=args.nms_iou,
        )
        if result is not None:
            summaries.append(result)
        else:
            failures += 1

    if summaries:
        logger.info("")
        logger.info(
            "%-30s %12s %12s %12s %12s",
            "Video",
            "Candidates",
            "AboveThr",
            "SuppNeutral",
            "Exported",
        )
        logger.info("-" * 86)
        for s in summaries:
            logger.info(
                "%-30s %12d %12d %12d %12d",
                s["video"][:30],
                s["total_candidates"],
                s["above_threshold"],
                s["neutral_suppressed"],
                s["exported_segments"],
            )
    else:
        logger.warning("No videos were exported.")
    if failures:
        logger.error("%d video(s) were not exported because predictions are missing or invalid.", failures)
        sys.exit(1)
    logger.info("Done.")


if __name__ == "__main__":
    main()
