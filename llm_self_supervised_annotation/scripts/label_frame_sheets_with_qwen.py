#!/usr/bin/env python3
"""Label contact-sheet candidates directly with Qwen vision/omni models.

Supported annotation path:

    frame sheet + compact bbox evidence -> Qwen -> final app labels

The script writes ``data/sidecars/{video_name}_qwen_vision_predictions.json``.
``export_annotation_json.py`` consumes only that file type.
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

from provider_adapters import _httpx_verify, load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = PROJECT_ROOT / "configs"
PROMPTS_DIR = PROJECT_ROOT / "prompts"
SIDECARS_DIR = PROJECT_ROOT / "data" / "sidecars"

logger = logging.getLogger(__name__)


class QwenAPIError(RuntimeError):
    def __init__(self, *, model: str, status_code: int, body: str) -> None:
        self.model = model
        self.status_code = status_code
        self.body = body
        super().__init__(f"Qwen API error for {model}: HTTP {status_code}: {body[:500]}")


def _load_config(path: Path | None) -> dict[str, Any]:
    config_path = path or (CONFIGS_DIR / "qwen_provider.json")
    if not config_path.exists():
        config_path = CONFIGS_DIR / "qwen_provider.example.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.setdefault("provider", "qwen")
    config.setdefault("base_url", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1")
    config.setdefault("api_key_envs", ["DASHSCOPE_API_KEY", "QWEN_API_KEY"])
    config.setdefault(
        "models",
        [
            "qwen3.5-omni-plus",
            "qwen3.5-omni-plus-2026-03-15",
            "qwen3-omni-flash-realtime",
        ],
    )
    config.setdefault("max_tokens", 1800)
    config.setdefault("temperature", 0.0)
    config.setdefault("stream", True)
    config.setdefault("modalities", ["text"])
    config.setdefault("json_mode", True)
    config.setdefault("fallback_on_status", [403])
    config.setdefault("timeout_sec", 180)
    config.setdefault("verify_ssl", True)
    config.setdefault("ca_bundle_env", "SSL_CERT_FILE")
    return config


def _api_key(config: dict[str, Any]) -> str:
    direct = config.get("api_key")
    if direct:
        return str(direct)

    env_names: list[str] = []
    if isinstance(config.get("api_key_envs"), list):
        env_names.extend(str(name) for name in config["api_key_envs"])
    if config.get("api_key_env"):
        env_names.append(str(config["api_key_env"]))
    if not env_names:
        env_names = ["DASHSCOPE_API_KEY", "QWEN_API_KEY"]

    for env_name in env_names:
        key = os.environ.get(env_name)
        if key:
            return key
    raise RuntimeError(
        f"Missing Qwen API key. Set one of: {', '.join(env_names)}."
    )


def _models(config: dict[str, Any]) -> list[str]:
    raw = config.get("models")
    if isinstance(raw, list) and raw:
        return [str(model) for model in raw]
    if config.get("model"):
        return [str(config["model"])]
    return ["qwen3.5-omni-plus"]


def _image_data_url(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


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
    raw = (PROMPTS_DIR / "qwen_vision_labeling.md").read_text(encoding="utf-8")
    raw = raw.replace("{{ACTIONS_LIST}}", _format_label_list(labels["actions"]))
    raw = raw.replace("{{OUTCOMES_LIST}}", _format_label_list(labels["outcomes"]))
    raw = raw.replace("{{POSTURES_LIST}}", _format_label_list(labels["postures"]))

    marker = "## User Prompt Template"
    if marker not in raw:
        raise ValueError(f"Prompt template is missing the '{marker}' marker")
    system_prompt, user_template = raw.split(marker, maxsplit=1)
    return system_prompt.strip(), user_template.strip()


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
            "pose_summary": {"available": False},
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
        "pose_summary": packet.get("pose_summary", {"available": False}),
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
        "{{QWEN_VISION_ITEM_JSON}}",
        json.dumps(item, indent=2, ensure_ascii=False, allow_nan=False),
    )
    return msg


def _chat_text_from_response(data: dict[str, Any]) -> str:
    choices = data.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message", {})
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "\n".join(parts)
    return str(content)


def _raise_for_status(response: httpx.Response, *, model: str) -> None:
    if response.status_code < 400:
        return
    try:
        body = response.text[:4000]
    except httpx.ResponseNotRead:
        body = response.read().decode("utf-8", errors="replace")[:4000]
    logger.error("Qwen API error for %s: HTTP %s: %s", model, response.status_code, body[:2000])
    raise QwenAPIError(model=model, status_code=response.status_code, body=body)


def _parse_stream_line(line: str) -> dict[str, Any] | None:
    line = line.strip()
    if not line:
        return None
    if line.startswith("data:"):
        line = line[len("data:"):].strip()
    if not line or line == "[DONE]":
        return None
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        logger.debug("Skipping non-JSON stream line: %s", line[:200])
        return None


def _stream_chat_completion(
    *,
    client: httpx.Client,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    model: str,
) -> str:
    parts: list[str] = []
    with client.stream("POST", url, headers=headers, json=payload) as response:
        _raise_for_status(response, model=model)
        for line in response.iter_lines():
            event = _parse_stream_line(line)
            if not event:
                continue
            choices = event.get("choices") or []
            for choice in choices:
                delta = choice.get("delta") or {}
                content = delta.get("content")
                if isinstance(content, str):
                    parts.append(content)
    return "".join(parts)


def _non_stream_chat_completion(
    *,
    client: httpx.Client,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    model: str,
) -> str:
    response = client.post(url, headers=headers, json=payload)
    _raise_for_status(response, model=model)
    return _chat_text_from_response(response.json())


def _payload_for_model(
    *,
    config: dict[str, Any],
    model: str,
    system_prompt: str,
    user_prompt: str,
    image_path: Path,
    json_mode: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": _image_data_url(image_path)}},
                    {"type": "text", "text": user_prompt},
                ],
            },
        ],
        "max_tokens": int(config.get("max_tokens", 1800)),
        "temperature": float(config.get("temperature", 0.0)),
        "stream": bool(config.get("stream", True)),
        "modalities": config.get("modalities", ["text"]),
    }
    if payload["stream"]:
        payload["stream_options"] = {"include_usage": True}
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    if "enable_thinking" in config:
        payload["enable_thinking"] = bool(config["enable_thinking"])
    return payload


def call_qwen_label(
    *,
    config: dict[str, Any],
    system_prompt: str,
    user_prompt: str,
    image_path: Path,
) -> tuple[str, str]:
    base_url = config.get("base_url", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1").rstrip("/")
    url = f"{base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {_api_key(config)}",
        "Content-Type": "application/json",
    }
    fallback_statuses = {int(status) for status in config.get("fallback_on_status", [403])}
    last_error: Exception | None = None

    with httpx.Client(
        timeout=float(config.get("timeout_sec", 180)),
        verify=_httpx_verify(config),
    ) as client:
        for model in _models(config):
            attempts = [bool(config.get("json_mode", True))]
            if attempts[0]:
                attempts.append(False)

            for json_mode in attempts:
                payload = _payload_for_model(
                    config=config,
                    model=model,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    image_path=image_path,
                    json_mode=json_mode,
                )
                try:
                    if payload["stream"]:
                        text = _stream_chat_completion(
                            client=client,
                            url=url,
                            headers=headers,
                            payload=payload,
                            model=model,
                        )
                    else:
                        text = _non_stream_chat_completion(
                            client=client,
                            url=url,
                            headers=headers,
                            payload=payload,
                            model=model,
                        )
                    return text, model
                except QwenAPIError as exc:
                    last_error = exc
                    if exc.status_code == 400 and json_mode:
                        logger.warning(
                            "Qwen model %s rejected JSON mode; retrying once without response_format.",
                            model,
                        )
                        continue
                    if exc.status_code in fallback_statuses:
                        logger.warning(
                            "Qwen model %s returned HTTP %s; trying next configured model.",
                            model,
                            exc.status_code,
                        )
                        break
                    raise

    raise RuntimeError("All configured Qwen models failed.") from last_error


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
        "candidate_start_frame": start,
        "candidate_end_frame": end,
        "annotations": annotations,
        "no_action_reason": str(parsed.get("no_action_reason", "")),
        "warnings": [
            str(warning)
            for warning in parsed.get("warnings", [])
            if isinstance(warning, (str, int, float))
        ],
    }


def _load_existing_predictions(
    path: Path,
    *,
    force: bool,
    sheet_ranges: dict[str, tuple[int, int]],
) -> list[dict[str, Any]]:
    if force or not path.exists():
        return []
    records = json.loads(path.read_text(encoding="utf-8"))
    kept: list[dict[str, Any]] = []
    stale = 0
    for record in records:
        candidate_id = str(record.get("candidate_id", ""))
        expected = sheet_ranges.get(candidate_id)
        if expected is None:
            stale += 1
            continue
        try:
            observed = (
                int(record["candidate_start_frame"]),
                int(record["candidate_end_frame"]),
            )
        except (KeyError, TypeError, ValueError):
            stale += 1
            continue
        if observed != expected:
            stale += 1
            continue
        kept.append(record)
    if stale:
        logger.warning("Discarded %d stale existing Qwen prediction(s).", stale)
    return kept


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
    output_path = SIDECARS_DIR / f"{video_name}_qwen_vision_predictions.json"
    raw_log_path = SIDECARS_DIR / f"{video_name}_qwen_vision_responses.jsonl"

    if force and not dry_run:
        if output_path.exists():
            output_path.unlink()
        if raw_log_path.exists():
            raw_log_path.unlink()

    sheet_ranges = {
        str(sheet["candidate_id"]): (int(sheet["start_frame"]), int(sheet["end_frame"]))
        for sheet in sheets
    }
    predictions = (
        _load_existing_predictions(output_path, force=force, sheet_ranges=sheet_ranges)
        if not dry_run
        else []
    )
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
                "[DRY-RUN] %s -> %s (%d prompt chars, models=%s)",
                candidate_id,
                image_path,
                len(user_prompt),
                ", ".join(_models(config)),
            )
            processed += 1
            continue

        raw, model_used = call_qwen_label(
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
                "no_action_reason": "Could not parse Qwen response.",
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
                "model": model_used,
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
        logger.info("Saved %d Qwen vision predictions for %s", len(predictions), video_name)
    return processed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Label contact-sheet candidates directly with Qwen vision/omni models.",
    )
    parser.add_argument("--provider-config", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--video-name", type=str, default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    load_dotenv()

    config = _load_config(args.provider_config)
    if config.get("provider") != "qwen":
        logger.error("Only provider='qwen' is supported for Qwen direct vision labeling.")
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
