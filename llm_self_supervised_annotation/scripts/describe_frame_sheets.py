#!/usr/bin/env python3
"""Legacy observation-only contact-sheet describer.

The supported path now labels contact sheets directly with GPT-4o-mini via
label_frame_sheets_with_openai.py. This observation-only script is gated so it
cannot spend API calls on unused intermediate artifacts by accident.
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
    return json.loads(config_path.read_text(encoding="utf-8"))


def _api_key(config: dict[str, Any]) -> str:
    direct = config.get("api_key")
    env_name = config.get("api_key_env", "OPENAI_API_KEY")
    key = direct or os.environ.get(env_name)
    if not key:
        raise RuntimeError(
            f"Missing vision API key. Set {env_name} or provide api_key in a local ignored config."
        )
    return key


def _image_data_url(path: Path) -> str:
    raw = path.read_bytes()
    encoded = base64.b64encode(raw).decode("ascii")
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


def _clamp_observation(
    observation: dict[str, Any],
    sheet: dict[str, Any],
) -> dict[str, Any]:
    start = int(sheet["start_frame"])
    end = int(sheet["end_frame"])
    observation["candidate_id"] = sheet["candidate_id"]

    try:
        confidence = float(observation.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    observation["confidence"] = max(0.0, min(1.0, confidence))

    for key in ("rough_start_frame", "rough_end_frame"):
        value = observation.get(key)
        if value is None:
            continue
        try:
            observation[key] = max(start, min(end, int(value)))
        except (TypeError, ValueError):
            observation[key] = None

    if observation.get("visible_action") is False:
        observation["attacker"] = None
        observation["defender"] = None
        observation["action_family"] = "no_action"

    return observation


def _build_prompt(template: str, sheet: dict[str, Any]) -> str:
    return (
        f"{template}\n\n"
        "Candidate metadata:\n"
        f"{json.dumps(sheet, indent=2, ensure_ascii=False)}\n"
    )


def call_openai_vision(
    *,
    config: dict[str, Any],
    prompt: str,
    image_path: Path,
) -> str:
    base_url = config.get("base_url", "https://api.openai.com/v1").rstrip("/")
    url = f"{base_url}/responses"
    payload = {
        "model": config.get("model", "gpt-4o-mini"),
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {"type": "input_image", "image_url": _image_data_url(image_path)},
                ],
            }
        ],
        "max_output_tokens": int(config.get("max_output_tokens", 1200)),
        "temperature": float(config.get("temperature", 0.0)),
    }
    headers = {
        "Authorization": f"Bearer {_api_key(config)}",
        "Content-Type": "application/json",
    }
    with httpx.Client(timeout=90.0) as client:
        response = client.post(url, headers=headers, json=payload)
        response.raise_for_status()
        return _extract_text(response.json())


def process_video(
    video_cfg: dict[str, Any],
    *,
    config: dict[str, Any],
    prompt_template: str,
    dry_run: bool,
    limit: int | None,
) -> int:
    video_name = video_cfg["video_name"]
    sheets_path = SIDECARS_DIR / f"{video_name}_frame_sheets.json"
    if not sheets_path.exists():
        logger.warning("Frame-sheet manifest not found for %s", video_name)
        return 0

    sheets = json.loads(sheets_path.read_text(encoding="utf-8"))
    if limit is not None:
        sheets = sheets[:limit]

    output_path = SIDECARS_DIR / f"{video_name}_vision_observations.json"
    records: list[dict[str, Any]] = []
    if output_path.exists() and not dry_run:
        records = json.loads(output_path.read_text(encoding="utf-8"))
    seen = {r.get("candidate_id") for r in records}

    processed = 0
    for sheet in sheets:
        if sheet["candidate_id"] in seen:
            continue
        image_path = PROJECT_ROOT / sheet["sheet_path"]
        prompt = _build_prompt(prompt_template, sheet)

        if dry_run:
            logger.info(
                "[DRY-RUN] %s -> %s (%d chars)",
                sheet["candidate_id"],
                image_path,
                len(prompt),
            )
            processed += 1
            continue

        raw = call_openai_vision(config=config, prompt=prompt, image_path=image_path)
        parsed, parsed_ok = _parse_json_object(raw)
        if parsed is None:
            parsed = {
                "candidate_id": sheet["candidate_id"],
                "visible_action": False,
                "action_family": "unclear",
                "confidence": 0.0,
                "visual_summary": "Could not parse model response.",
                "warnings": ["parse_error"],
            }
        parsed = _clamp_observation(parsed, sheet)
        records.append({
            "candidate_id": sheet["candidate_id"],
            "video_name": video_name,
            "sheet_path": sheet["sheet_path"],
            "parsed_ok": parsed_ok,
            "observation": parsed,
            "raw_response": raw,
        })
        processed += 1

        output_path.write_text(
            json.dumps(records, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )

    if not dry_run:
        output_path.write_text(
            json.dumps(records, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        logger.info("Saved %d vision observations for %s", len(records), video_name)
    return processed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Describe contact sheets with GPT-4o-mini vision.",
    )
    parser.add_argument("--provider-config", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--video-name", type=str, default=None)
    parser.add_argument(
        "--legacy-observation-pass",
        action="store_true",
        help=(
            "Explicitly run the old observation-only pass. Its outputs are "
            "ignored by export_annotation_json.py."
        ),
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if not args.legacy_observation_pass:
        logger.error(
            "describe_frame_sheets.py is a legacy observation-only pass and is disabled by default. "
            "Use label_frame_sheets_with_openai.py -> export_annotation_json.py for app annotations. "
            "To run this legacy pass for research only, pass --legacy-observation-pass."
        )
        sys.exit(2)

    config = _load_config(args.provider_config)
    if config.get("provider", "openai") != "openai":
        logger.error("Only provider='openai' is supported for vision sheets.")
        sys.exit(1)
    if not args.dry_run:
        _api_key(config)

    prompt_template = (PROMPTS_DIR / "vision_event_description.md").read_text(encoding="utf-8")
    videos = json.loads((CONFIGS_DIR / "pilot_videos.json").read_text(encoding="utf-8"))
    if args.video_name:
        videos = [v for v in videos if v["video_name"] == args.video_name]

    total = 0
    for video_cfg in videos:
        total += process_video(
            video_cfg,
            config=config,
            prompt_template=prompt_template,
            dry_run=args.dry_run,
            limit=args.limit,
        )
    logger.info("Done - processed %d sheet(s).", total)


if __name__ == "__main__":
    main()
