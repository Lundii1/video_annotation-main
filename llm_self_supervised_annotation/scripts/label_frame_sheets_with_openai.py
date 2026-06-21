#!/usr/bin/env python3
"""Legacy OpenAI direct vision labeler.

The supported path now uses Qwen via label_frame_sheets_with_qwen.py. This
script is gated so it cannot spend API calls on non-exported OpenAI artifacts by
accident.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = PROJECT_ROOT / "configs"
PROMPTS_DIR = PROJECT_ROOT / "prompts"
SIDECARS_DIR = PROJECT_ROOT / "data" / "sidecars"

logger = logging.getLogger(__name__)


def _load_config(path: Path | None) -> dict[str, Any]:
    config_path = path or (CONFIGS_DIR / "vision_provider.json")
    if not config_path.exists():
        config_path = CONFIGS_DIR / "vision_provider.example.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.setdefault("provider", "openai")
    config.setdefault("base_url", "https://api.openai.com/v1")
    config.setdefault("api_key_env", "OPENAI_API_KEY")
    config.setdefault("model", "gpt-4o-mini")
    config.setdefault("max_output_tokens", 1800)
    config.setdefault("temperature", 0.0)
    config.setdefault("structured_outputs", True)
    return config


def _api_key(config: dict[str, Any]) -> str:
    direct = config.get("api_key")
    env_name = config.get("api_key_env", "OPENAI_API_KEY")
    key = direct or os.environ.get(env_name)
    if not key:
        raise RuntimeError(
            f"Missing OpenAI API key. Set {env_name} or provide api_key in a local ignored config."
        )
    return key


def _image_data_url(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _extract_text(response_json: dict[str, Any]) -> str:
    if isinstance(response_json.get("output_text"), str):
        return response_json["output_text"]

    parts: list[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            if value.get("type") in {"output_text", "text"} and isinstance(value.get("text"), str):
                parts.append(value["text"])
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(response_json.get("output", []))
    return "\n".join(parts).strip()


def _parse_json_object(text: str) -> tuple[dict[str, Any] | None, bool]:
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data, True
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, dict):
                return data, True
        except json.JSONDecodeError:
            pass
    return None, False


def _format_label_list(mapping: dict[str, str]) -> str:
    return "\n".join(f"- {key}: {value}" for key, value in mapping.items())


def _load_prompts(labels: dict[str, Any]) -> tuple[str, str]:
    raw = (PROMPTS_DIR / "openai_vision_labeling.md").read_text(encoding="utf-8")
    raw = raw.replace("{{ACTIONS_LIST}}", _format_label_list(labels["actions"]))
    raw = raw.replace("{{OUTCOMES_LIST}}", _format_label_list(labels["outcomes"]))
    raw = raw.replace("{{POSTURES_LIST}}", _format_label_list(labels["postures"]))

    marker = "## User Prompt Template"
    if marker not in raw:
        raise ValueError(f"Prompt template is missing the '{marker}' marker")
    system_prompt, user_template = raw.split(marker, maxsplit=1)
    return system_prompt.strip(), user_template.strip()


def _prediction_schema() -> dict[str, Any]:
    annotation_schema = {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "person",
            "action",
            "action_name",
            "outcome",
            "outcome_name",
            "posture",
            "posture_name",
            "start_frame",
            "end_frame",
            "confidence",
            "reasoning",
        ],
        "properties": {
            "person": {"type": "integer", "enum": [0, 1]},
            "action": {"type": "integer", "enum": [*[i for i in range(1, 21) if i != 8], 99]},
            "action_name": {"type": "string"},
            "outcome": {"type": "integer", "enum": list(range(0, 6))},
            "outcome_name": {"type": "string"},
            "posture": {"type": "integer", "enum": list(range(0, 6))},
            "posture_name": {"type": "string"},
            "start_frame": {"type": "integer"},
            "end_frame": {"type": "integer"},
            "confidence": {"type": "number"},
            "reasoning": {"type": "string"},
        },
    }
    return {
        "type": "json_schema",
        "name": "boxing_candidate_annotation",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["candidate_id", "annotations", "no_action_reason", "warnings"],
            "properties": {
                "candidate_id": {"type": "string"},
                "annotations": {
                    "type": "array",
                    "items": annotation_schema,
                },
                "no_action_reason": {"type": "string"},
                "warnings": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
        },
    }


def _load_evidence(video_name: str) -> dict[str, dict[str, Any]]:
    evidence: dict[str, dict[str, Any]] = {}
    for batch_path in sorted(SIDECARS_DIR.glob(f"{video_name}_evidence_batch_*.json")):
        batch = json.loads(batch_path.read_text(encoding="utf-8"))
        for packet in batch:
            evidence[packet["candidate_id"]] = packet
    return evidence


def _compact_evidence(packet: dict[str, Any] | None) -> dict[str, Any]:
    if not packet:
        return {
            "bbox_summary": {},
            "interaction": {},
            "warnings": ["missing_bbox_evidence"],
        }
    summary = packet.get("summary", {})
    return {
        "start_frame": packet.get("start_frame"),
        "end_frame": packet.get("end_frame"),
        "is_background": packet.get("is_background"),
        "context_frames": packet.get("context_frames"),
        "bbox_summary": {
            "person_0_peak_accel": summary.get("person_0_peak_accel"),
            "person_0_mean_velocity": summary.get("person_0_mean_velocity"),
            "person_0_max_dir_change": summary.get("person_0_max_dir_change"),
            "person_0_area_trend": summary.get("person_0_area_trend"),
            "person_1_peak_accel": summary.get("person_1_peak_accel"),
            "person_1_mean_velocity": summary.get("person_1_mean_velocity"),
            "person_1_max_dir_change": summary.get("person_1_max_dir_change"),
            "person_1_area_trend": summary.get("person_1_area_trend"),
            "min_distance": summary.get("min_distance"),
            "max_closing_speed": summary.get("max_closing_speed"),
            "max_iou": summary.get("max_iou"),
            "near_contact_count": summary.get("near_contact_count"),
        },
    }


def _build_item(sheet: dict[str, Any], evidence: dict[str, dict[str, Any]]) -> dict[str, Any]:
    candidate_id = sheet["candidate_id"]
    sampled_timestamps = sheet.get("sampled_timestamps", [])
    return {
        "candidate_id": candidate_id,
        "video_name": sheet.get("video_name"),
        "candidate_range": {
            "start_frame": sheet["start_frame"],
            "end_frame": sheet["end_frame"],
            "start_timestamp": sampled_timestamps[0] if sampled_timestamps else None,
            "end_timestamp": sampled_timestamps[-1] if sampled_timestamps else None,
        },
        "sampled_frames": sheet.get("sampled_frames", []),
        "sampled_timestamps": sampled_timestamps,
        "bbox_evidence": _compact_evidence(evidence.get(candidate_id)),
    }


def _build_user_message(
    user_template: str,
    *,
    video_cfg: dict[str, Any],
    item: dict[str, Any],
) -> str:
    msg = user_template
    msg = msg.replace("{{VIDEO_NAME}}", video_cfg["video_name"])
    msg = msg.replace("{{FPS}}", str(video_cfg["fps"]))
    msg = msg.replace("{{TOTAL_FRAMES}}", str(video_cfg["total_frames"]))
    msg = msg.replace("{{DURATION_SEC}}", str(video_cfg["duration_sec"]))
    msg = msg.replace(
        "{{OPENAI_VISION_ITEM_JSON}}",
        json.dumps(item, indent=2, ensure_ascii=False, allow_nan=False),
    )
    return msg


def call_openai_label(
    *,
    config: dict[str, Any],
    system_prompt: str,
    user_prompt: str,
    image_path: Path,
) -> str:
    base_url = config.get("base_url", "https://api.openai.com/v1").rstrip("/")
    payload: dict[str, Any] = {
        "model": config.get("model", "gpt-4o-mini"),
        "instructions": system_prompt,
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": user_prompt},
                    {"type": "input_image", "image_url": _image_data_url(image_path)},
                ],
            }
        ],
        "max_output_tokens": int(config.get("max_output_tokens", 1800)),
        "temperature": float(config.get("temperature", 0.0)),
    }
    if config.get("structured_outputs", True):
        payload["text"] = {"format": _prediction_schema()}

    headers = {
        "Authorization": f"Bearer {_api_key(config)}",
        "Content-Type": "application/json",
    }
    with httpx.Client(timeout=float(config.get("timeout_sec", 120.0))) as client:
        response = client.post(f"{base_url}/responses", headers=headers, json=payload)
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError:
            logger.error("OpenAI API error %s: %s", response.status_code, response.text[:2000])
            raise
        return _extract_text(response.json())


def _as_int(value: Any, fallback: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return fallback


def _as_float(value: Any, fallback: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def _clamp(value: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, value))


VALID_ACTION_IDS = {*range(1, 21), 99}


def _normalize_prediction(
    parsed: dict[str, Any],
    *,
    sheet: dict[str, Any],
) -> dict[str, Any]:
    candidate_id = sheet["candidate_id"]
    start = int(sheet["start_frame"])
    end = int(sheet["end_frame"])

    annotations: list[dict[str, Any]] = []
    for annotation in parsed.get("annotations", []):
        if not isinstance(annotation, dict):
            continue

        person = _as_int(annotation.get("person"), -1)
        action = _as_int(annotation.get("action"), -1)
        outcome = _as_int(annotation.get("outcome"), -1)
        posture = _as_int(annotation.get("posture"), -1)
        confidence = max(0.0, min(1.0, _as_float(annotation.get("confidence"), 0.0)))

        if person not in (0, 1):
            continue
        if action not in VALID_ACTION_IDS or action == 8:
            continue
        if not (0 <= outcome <= 5):
            continue
        if not (0 <= posture <= 5):
            continue

        ann_start = _clamp(_as_int(annotation.get("start_frame"), start), start, end)
        ann_end = _clamp(_as_int(annotation.get("end_frame"), end), start, end)
        if ann_end < ann_start:
            ann_start, ann_end = ann_end, ann_start

        cleaned = {
            "person": person,
            "action": action,
            "action_name": str(annotation.get("action_name", "")),
            "outcome": outcome,
            "outcome_name": str(annotation.get("outcome_name", "")),
            "posture": posture,
            "posture_name": str(annotation.get("posture_name", "")),
            "start_frame": ann_start,
            "end_frame": ann_end,
            "confidence": confidence,
            "reasoning": str(annotation.get("reasoning", "")),
        }

        annotations.append(cleaned)

    annotations = sorted(annotations, key=lambda ann: (ann["start_frame"], ann["person"], ann["action"]))
    return {
        "candidate_id": candidate_id,
        "annotations": annotations,
        "no_action_reason": str(parsed.get("no_action_reason", "")),
        "warnings": [
            str(warning)
            for warning in parsed.get("warnings", [])
            if isinstance(warning, (str, int, float))
        ],
    }


def _load_existing_predictions(path: Path, *, force: bool) -> list[dict[str, Any]]:
    if force or not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def process_video(
    video_cfg: dict[str, Any],
    *,
    config: dict[str, Any],
    system_prompt: str,
    user_template: str,
    dry_run: bool,
    limit: int | None,
    force: bool,
) -> int:
    video_name = video_cfg["video_name"]
    sheets_path = SIDECARS_DIR / f"{video_name}_frame_sheets.json"
    if not sheets_path.exists():
        logger.warning("Frame-sheet manifest not found for %s", video_name)
        return 0

    sheets: list[dict[str, Any]] = json.loads(sheets_path.read_text(encoding="utf-8"))
    if limit is not None:
        sheets = sheets[:limit]

    evidence = _load_evidence(video_name)
    output_path = SIDECARS_DIR / f"{video_name}_openai_vision_predictions.json"
    raw_log_path = SIDECARS_DIR / f"{video_name}_openai_vision_responses.jsonl"

    if force and not dry_run:
        if output_path.exists():
            output_path.unlink()
        if raw_log_path.exists():
            raw_log_path.unlink()

    predictions = _load_existing_predictions(output_path, force=force) if not dry_run else []
    seen = {record.get("candidate_id") for record in predictions}

    processed = 0
    for sheet in sheets:
        candidate_id = sheet["candidate_id"]
        if candidate_id in seen:
            continue

        image_path = PROJECT_ROOT / sheet["sheet_path"]
        if not image_path.exists():
            logger.warning("Contact sheet missing for %s: %s", candidate_id, image_path)
            continue

        item = _build_item(sheet, evidence)
        user_prompt = _build_user_message(user_template, video_cfg=video_cfg, item=item)

        if dry_run:
            logger.info(
                "[DRY-RUN] %s -> %s (%d prompt chars)",
                candidate_id,
                image_path,
                len(user_prompt),
            )
            processed += 1
            continue

        raw = call_openai_label(
            config=config,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            image_path=image_path,
        )
        parsed, parsed_ok = _parse_json_object(raw)
        if parsed is None:
            parsed = {
                "candidate_id": candidate_id,
                "annotations": [],
                "no_action_reason": "Could not parse GPT-4o-mini response.",
                "warnings": ["parse_error"],
            }
        normalized = _normalize_prediction(parsed, sheet=sheet)
        predictions.append(normalized)
        seen.add(candidate_id)
        processed += 1

        _append_jsonl(
            raw_log_path,
            {
                "candidate_id": candidate_id,
                "sheet_path": sheet["sheet_path"],
                "parsed_ok": parsed_ok,
                "raw_response": raw,
            },
        )
        output_path.write_text(
            json.dumps(predictions, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )

    if not dry_run:
        output_path.write_text(
            json.dumps(predictions, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        logger.info("Saved %d OpenAI vision predictions for %s", len(predictions), video_name)
    return processed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Label contact-sheet candidates directly with GPT-4o-mini vision.",
    )
    parser.add_argument("--provider-config", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--video-name", type=str, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--legacy-openai-vision",
        action="store_true",
        help=(
            "Explicitly run the old GPT-4o-mini direct vision path. Its outputs "
            "are ignored by export_annotation_json.py."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if not args.legacy_openai_vision:
        logger.error(
            "label_frame_sheets_with_openai.py is legacy OpenAI vision and is disabled by default. "
            "Use label_frame_sheets_with_qwen.py -> export_annotation_json.py for app annotations. "
            "To run this legacy path for research only, pass --legacy-openai-vision."
        )
        sys.exit(2)

    config = _load_config(args.provider_config)
    if config.get("provider") != "openai":
        logger.error("Only provider='openai' is supported for direct vision labeling.")
        sys.exit(1)
    if not args.dry_run:
        _api_key(config)

    labels = json.loads((CONFIGS_DIR / "labels.json").read_text(encoding="utf-8"))
    system_prompt, user_template = _load_prompts(labels)

    pilot_path = CONFIGS_DIR / "pilot_videos.json"
    if not pilot_path.exists():
        logger.error("pilot_videos.json not found at %s", pilot_path)
        sys.exit(1)

    videos: list[dict[str, Any]] = json.loads(pilot_path.read_text(encoding="utf-8"))
    if args.video_name:
        videos = [video for video in videos if video.get("video_name") == args.video_name]
        if not videos:
            logger.error("Video '%s' not found in %s", args.video_name, pilot_path)
            sys.exit(1)

    total = 0
    for video_cfg in videos:
        total += process_video(
            video_cfg,
            config=config,
            system_prompt=system_prompt,
            user_template=user_template,
            dry_run=args.dry_run,
            limit=args.limit,
            force=args.force,
        )
    logger.info("Done - processed %d sheet(s).", total)


if __name__ == "__main__":
    main()
