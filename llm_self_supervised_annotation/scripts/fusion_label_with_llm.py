#!/usr/bin/env python3
"""Legacy DeepSeek fusion labeler.

The supported path now labels contact sheets directly with GPT-4o-mini via
label_frame_sheets_with_openai.py. This script is gated so it cannot be run
accidentally during the OpenAI-only pilot.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from label_with_llm import (
    LLMProvider,
    build_prompts,
    create_provider,
    parse_llm_response,
    validate_prediction,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = PROJECT_ROOT / "configs"
PROMPTS_DIR = PROJECT_ROOT / "prompts"
SIDECARS_DIR = PROJECT_ROOT / "data" / "sidecars"

logger = logging.getLogger(__name__)


def _batch(items: list[Any], size: int) -> list[list[Any]]:
    return [items[i:i + size] for i in range(0, len(items), size)]


def _format_user_message(
    template: str,
    *,
    video_cfg: dict[str, Any],
    items: list[dict[str, Any]],
) -> str:
    msg = template
    msg = msg.replace("{{VIDEO_NAME}}", video_cfg["video_name"])
    msg = msg.replace("{{FPS}}", str(video_cfg["fps"]))
    msg = msg.replace("{{TOTAL_FRAMES}}", str(video_cfg["total_frames"]))
    msg = msg.replace("{{DURATION_SEC}}", str(video_cfg["duration_sec"]))
    msg = msg.replace("{{BATCH_SIZE}}", str(len(items)))
    msg = msg.replace(
        "{{FUSION_ITEMS_JSON}}",
        json.dumps(items, indent=2, ensure_ascii=False, allow_nan=False),
    )
    return msg


def _load_evidence(video_name: str) -> dict[str, dict[str, Any]]:
    evidence: dict[str, dict[str, Any]] = {}
    for batch_path in sorted(SIDECARS_DIR.glob(f"{video_name}_evidence_batch_*.json")):
        batch = json.loads(batch_path.read_text(encoding="utf-8"))
        for packet in batch:
            evidence[packet["candidate_id"]] = packet
    return evidence


def _load_vision(video_name: str) -> dict[str, dict[str, Any]]:
    path = SIDECARS_DIR / f"{video_name}_vision_observations.json"
    if not path.exists():
        return {}
    records = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for record in records:
        out[record["candidate_id"]] = record.get("observation", {})
    return out


def _compact_evidence(packet: dict[str, Any]) -> dict[str, Any]:
    return {
        "candidate_id": packet["candidate_id"],
        "start_frame": packet["start_frame"],
        "end_frame": packet["end_frame"],
        "start_sec": packet["start_sec"],
        "end_sec": packet["end_sec"],
        "is_background": packet["is_background"],
        "context_frames": packet.get("context_frames"),
        "bbox_summary": packet.get("summary", {}),
    }


def _build_fusion_items(video_name: str, *, allow_missing_vision: bool) -> list[dict[str, Any]]:
    evidence = _load_evidence(video_name)
    vision = _load_vision(video_name)
    if not evidence:
        logger.warning("No evidence packets found for %s", video_name)
        return []
    if not vision and not allow_missing_vision:
        logger.warning("No vision observations found for %s", video_name)
        return []

    items: list[dict[str, Any]] = []
    for candidate_id, packet in sorted(evidence.items()):
        observation = vision.get(candidate_id)
        if observation is None and not allow_missing_vision:
            continue
        items.append({
            **_compact_evidence(packet),
            "vision_observation": observation or {
                "candidate_id": candidate_id,
                "visible_action": False,
                "action_family": "unclear",
                "confidence": 0.0,
                "visual_summary": "No vision observation available.",
                "warnings": ["missing_vision"],
            },
        })
    return items


def _clamp_annotation_to_item(annotation: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    start = int(item["start_frame"])
    end = int(item["end_frame"])
    for key, fallback in (("start_frame", start), ("end_frame", end)):
        try:
            value = int(annotation.get(key, fallback))
        except (TypeError, ValueError):
            value = fallback
        annotation[key] = max(start, min(end, value))
    if annotation["end_frame"] < annotation["start_frame"]:
        annotation["start_frame"], annotation["end_frame"] = (
            annotation["end_frame"],
            annotation["start_frame"],
        )
    return annotation


def _validate_candidate(candidate: dict[str, Any], item_map: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    candidate_id = candidate.get("candidate_id")
    if candidate_id not in item_map:
        return None
    item = item_map[candidate_id]
    annotations = []
    seen_persons: set[int] = set()
    for ann in candidate.get("annotations", []):
        if not validate_prediction(ann):
            continue
        ann = _clamp_annotation_to_item(ann, item)
        person = int(ann["person"])
        if person in seen_persons:
            continue
        seen_persons.add(person)
        annotations.append(ann)
    return {
        "candidate_id": candidate_id,
        "annotations": annotations,
    }


def process_video(
    video_cfg: dict[str, Any],
    *,
    system_prompt: str,
    user_template: str,
    provider: LLMProvider | None,
    dry_run: bool,
    batch_size: int,
) -> int:
    video_name = video_cfg["video_name"]
    items = _build_fusion_items(video_name, allow_missing_vision=False)
    if not items:
        return 0

    item_map = {item["candidate_id"]: item for item in items}
    all_predictions: list[dict[str, Any]] = []
    for batch_index, batch_items in enumerate(_batch(items, batch_size), start=1):
        user_msg = _format_user_message(
            user_template,
            video_cfg=video_cfg,
            items=batch_items,
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ]

        if dry_run:
            logger.info(
                "[DRY-RUN] %s batch %d: %d item(s), prompt %d chars",
                video_name,
                batch_index,
                len(batch_items),
                len(user_msg),
            )
            continue

        if provider is None:
            raise RuntimeError("Provider is required when dry_run=False")
        raw = provider.complete(messages)
        parsed, parsed_ok = parse_llm_response(raw, provider, dry_run=False)
        if not parsed_ok or parsed is None:
            logger.warning("Could not parse fusion batch %d for %s", batch_index, video_name)
            continue
        for candidate in parsed:
            valid = _validate_candidate(candidate, item_map)
            if valid is not None:
                all_predictions.append(valid)

    if not dry_run:
        out_path = SIDECARS_DIR / f"{video_name}_fusion_predictions.json"
        out_path.write_text(
            json.dumps(all_predictions, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        logger.info("Saved %d fusion predictions for %s", len(all_predictions), video_name)
    return len(items)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Fuse vision observations with bbox summaries using DeepSeek.",
    )
    parser.add_argument("--provider-config", type=Path, default=CONFIGS_DIR / "provider.json")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--video-name", type=str, default=None)
    parser.add_argument(
        "--legacy-deepseek-fusion",
        action="store_true",
        help=(
            "Explicitly run the old GPT-4o-mini observation + DeepSeek fusion path. "
            "Its outputs are ignored by export_annotation_json.py."
        ),
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if not args.legacy_deepseek_fusion:
        logger.error(
            "fusion_label_with_llm.py is legacy DeepSeek fusion and is disabled by default. "
            "Use label_frame_sheets_with_openai.py -> export_annotation_json.py for app annotations. "
            "To run this baseline for research only, pass --legacy-deepseek-fusion."
        )
        sys.exit(2)

    labels = json.loads((CONFIGS_DIR / "labels.json").read_text(encoding="utf-8"))
    system_prompt, user_template = build_prompts(labels, PROMPTS_DIR / "fusion_labeling.md")

    provider: LLMProvider | None = None
    if not args.dry_run:
        if not args.provider_config.exists():
            logger.error("Provider config not found: %s", args.provider_config)
            sys.exit(1)
        provider_cfg = json.loads(args.provider_config.read_text(encoding="utf-8"))
        provider = create_provider(provider_cfg["default"])

    videos = json.loads((CONFIGS_DIR / "pilot_videos.json").read_text(encoding="utf-8"))
    if args.video_name:
        videos = [v for v in videos if v["video_name"] == args.video_name]

    total = 0
    for video_cfg in videos:
        total += process_video(
            video_cfg,
            system_prompt=system_prompt,
            user_template=user_template,
            provider=provider,
            dry_run=args.dry_run,
            batch_size=args.batch_size,
        )
    logger.info("Done - processed %d fusion item(s).", total)


if __name__ == "__main__":
    main()
