#!/usr/bin/env python3
"""Run the modular multi-provider AI-assisted annotation pipeline.

This script consumes the existing candidate/frame-sheet artifacts and writes a
provider-neutral sidecar:

    data/sidecars/{video_name}_agent_predictions.json

The app-compatible annotation JSON is produced by export_annotation_json.py.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from agent_schema import (
    consensus_without_master,
    format_label_list,
    normalize_agent_prediction,
)
from provider_adapters import (
    GeminiClient,
    OpenAIResponsesClient,
    OpenRouterClient,
    PROJECT_ROOT,
    ProviderAPIError,
    ProviderConfigError,
    create_provider_client,
    extract_json_object,
    load_dotenv,
)

CONFIGS_DIR = PROJECT_ROOT / "configs"
PROMPTS_DIR = PROJECT_ROOT / "prompts"
SIDECARS_DIR = PROJECT_ROOT / "data" / "sidecars"

logger = logging.getLogger(__name__)

ProviderClient = OpenRouterClient | GeminiClient | OpenAIResponsesClient


def _load_config(path: Path | None) -> dict[str, Any]:
    config_path = path or (CONFIGS_DIR / "agent_pipeline.json")
    if not config_path.exists():
        config_path = CONFIGS_DIR / "agent_pipeline.example.json"
    return json.loads(config_path.read_text(encoding="utf-8"))


def _has_successful_model_output(results: list[dict[str, Any]]) -> bool:
    for result in results:
        if result.get("master_parsed_ok") is True:
            return True
        for agent_output in result.get("agent_outputs", []):
            if agent_output.get("parsed_ok") is True:
                return True
    return False


def _candidate_ranges(sheets: list[dict[str, Any]]) -> dict[str, tuple[int, int]]:
    return {
        str(sheet["candidate_id"]): (int(sheet["start_frame"]), int(sheet["end_frame"]))
        for sheet in sheets
    }


def _load_existing_results(
    path: Path,
    *,
    expected_ranges: dict[str, tuple[int, int]],
    force: bool,
) -> list[dict[str, Any]]:
    if force or not path.exists():
        return []
    try:
        records = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError:
        logger.warning("Ignoring unreadable existing prediction sidecar: %s", path)
        return []
    if not isinstance(records, list):
        logger.warning("Ignoring non-list existing prediction sidecar: %s", path)
        return []

    kept: list[dict[str, Any]] = []
    stale = 0
    for record in records:
        if not isinstance(record, dict):
            stale += 1
            continue
        candidate_id = str(record.get("candidate_id", ""))
        expected = expected_ranges.get(candidate_id)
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
        logger.warning("Ignored %d stale existing prediction record(s) from %s", stale, path.name)
    if kept:
        logger.info("Loaded %d existing prediction record(s) from %s", len(kept), path.name)
    return kept


def _write_results(path: Path, results: list[dict[str, Any]]) -> None:
    path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


def _load_prompt(path: Path, labels: dict[str, Any]) -> tuple[str, str]:
    raw = path.read_text(encoding="utf-8")
    raw = raw.replace("{{ACTIONS_LIST}}", format_label_list(labels["actions"]))
    raw = raw.replace("{{OUTCOMES_LIST}}", format_label_list(labels["outcomes"]))
    raw = raw.replace("{{POSTURES_LIST}}", format_label_list(labels["postures"]))
    marker = "## User Prompt Template"
    if marker not in raw:
        raise ValueError(f"Prompt template is missing marker: {marker}")
    system_prompt, user_template = raw.split(marker, maxsplit=1)
    return system_prompt.strip(), user_template.strip()


def _load_evidence(video_name: str) -> dict[str, dict[str, Any]]:
    evidence: dict[str, dict[str, Any]] = {}
    for batch_path in sorted(SIDECARS_DIR.glob(f"{video_name}_evidence_batch_*.json")):
        batch = json.loads(batch_path.read_text(encoding="utf-8"))
        for packet in batch:
            evidence[str(packet["candidate_id"])] = packet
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
        "proposal_type": packet.get("proposal_type", "punch"),
        "peak_frame": packet.get("peak_frame"),
        "peak_actionness": packet.get("peak_actionness"),
        "peak_context_actionness": packet.get("peak_context_actionness"),
        "context_frames": packet.get("context_frames"),
        "bbox_summary": summary,
        "pose_summary": packet.get("pose_summary", {"available": False}),
    }


def _candidate_item(
    *,
    video_cfg: dict[str, Any],
    sheet: dict[str, Any],
    evidence: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    candidate_id = str(sheet["candidate_id"])
    return {
        "candidate_id": candidate_id,
        "video_name": video_cfg["video_name"],
        "candidate_range": {
            "start_frame": int(sheet["start_frame"]),
            "end_frame": int(sheet["end_frame"]),
        },
        "context_range": {
            "start_frame": int(sheet.get("context_start_frame", sheet["start_frame"])),
            "end_frame": int(sheet.get("context_end_frame", sheet["end_frame"])),
        },
        "proposal_type": sheet.get("proposal_type", "punch"),
        "sampled_frames": sheet.get("sampled_frames", []),
        "sampled_timestamps": sheet.get("sampled_timestamps", []),
        "sheet_path": sheet.get("sheet_path"),
        "bbox_evidence": _compact_evidence(evidence.get(candidate_id)),
    }


def _video_metadata(video_cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "src": video_cfg.get("video_path", ""),
        "fps": video_cfg.get("fps"),
        "frames": video_cfg.get("total_frames"),
        "duration": video_cfg.get("duration_sec"),
        "height": video_cfg.get("height"),
        "width": video_cfg.get("width"),
    }


def _render_candidate_prompt(
    template: str,
    *,
    video_cfg: dict[str, Any],
    item: dict[str, Any],
) -> str:
    return (
        template
        .replace("{{VIDEO_METADATA_JSON}}", json.dumps(_video_metadata(video_cfg), indent=2, ensure_ascii=False))
        .replace("{{CANDIDATE_EVIDENCE_JSON}}", json.dumps(item, indent=2, ensure_ascii=False))
    )


def _render_consensus_prompt(template: str, consensus_input: dict[str, Any]) -> str:
    return template.replace(
        "{{CONSENSUS_INPUT_JSON}}",
        json.dumps(consensus_input, indent=2, ensure_ascii=False),
    )


def _render_long_video_prompt(template: str, long_video_input: dict[str, Any]) -> str:
    return template.replace(
        "{{LONG_VIDEO_INPUT_JSON}}",
        json.dumps(long_video_input, indent=2, ensure_ascii=False),
    )


def _agent_list(config: dict[str, Any], key: str, fallback: list[str]) -> list[str]:
    agents = config.get("agents", {})
    pipeline = config.get("pipeline", {})
    configured = pipeline.get(key)
    if isinstance(configured, list):
        names = [str(name) for name in configured if str(name) in agents]
    else:
        names = [name for name in fallback if name in agents]
    return list(dict.fromkeys(names))


def _candidate_labeler_names(config: dict[str, Any]) -> list[str]:
    return _agent_list(config, "candidate_labelers", ["cheap_batch_labeler"])


def _optional_verifier_names(config: dict[str, Any]) -> list[str]:
    return _agent_list(config, "optional_verifiers", [])


def _max_output_tokens(agent_cfg: dict[str, Any], default: int = 1800) -> int:
    value = agent_cfg.get("max_output_tokens", agent_cfg.get("max_tokens", default))
    return int(value)


def _temperature(agent_cfg: dict[str, Any]) -> float | None:
    if "temperature" not in agent_cfg:
        return None
    return float(agent_cfg.get("temperature", 0.0))


def _call_vision_agent(
    *,
    client: ProviderClient,
    agent_cfg: dict[str, Any],
    system_prompt: str,
    user_prompt: str,
    image_path: Path,
) -> str:
    model = str(agent_cfg["model"])
    if isinstance(client, GeminiClient):
        return client.vision_generate(
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            image_path=image_path,
            max_output_tokens=_max_output_tokens(agent_cfg),
            temperature=float(agent_cfg.get("temperature", 0.0)),
        )
    if isinstance(client, OpenRouterClient):
        return client.vision_chat(
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            image_path=image_path,
            max_tokens=_max_output_tokens(agent_cfg),
            temperature=float(agent_cfg.get("temperature", 0.0)),
        )
    if isinstance(client, OpenAIResponsesClient):
        return client.vision_chat(
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            image_path=image_path,
            max_tokens=_max_output_tokens(agent_cfg),
            temperature=_temperature(agent_cfg),
            reasoning_effort=agent_cfg.get("reasoning_effort"),
        )
    raise TypeError(f"Unsupported client type: {type(client)!r}")


def _call_master_agent(
    *,
    client: ProviderClient,
    agent_cfg: dict[str, Any],
    system_prompt: str,
    user_prompt: str,
) -> str:
    model = str(agent_cfg["model"])
    if isinstance(client, OpenRouterClient):
        return client.chat(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=float(agent_cfg.get("temperature", 0.0)),
            max_tokens=_max_output_tokens(agent_cfg),
            response_format={"type": "json_object"},
        )
    if isinstance(client, GeminiClient):
        return client.generate_content(
            model=model,
            parts=[{"text": user_prompt}],
            system_prompt=system_prompt,
            temperature=float(agent_cfg.get("temperature", 0.0)),
            max_output_tokens=_max_output_tokens(agent_cfg),
            response_mime_type="application/json",
        )
    if isinstance(client, OpenAIResponsesClient):
        return client.chat(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=_temperature(agent_cfg),
            max_tokens=_max_output_tokens(agent_cfg),
            response_format={"type": "json_object"},
            reasoning_effort=agent_cfg.get("reasoning_effort"),
            text_verbosity=agent_cfg.get("text_verbosity"),
        )
    raise TypeError(f"Unsupported client type: {type(client)!r}")


def _call_text_agent(
    *,
    client: ProviderClient,
    agent_cfg: dict[str, Any],
    system_prompt: str,
    user_prompt: str,
) -> str:
    model = str(agent_cfg["model"])
    if isinstance(client, OpenRouterClient):
        return client.chat(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=float(agent_cfg.get("temperature", 0.0)),
            max_tokens=_max_output_tokens(agent_cfg),
            response_format={"type": "json_object"},
        )
    if isinstance(client, GeminiClient):
        return client.generate_content(
            model=model,
            parts=[{"text": user_prompt}],
            system_prompt=system_prompt,
            temperature=float(agent_cfg.get("temperature", 0.0)),
            max_output_tokens=_max_output_tokens(agent_cfg),
            response_mime_type="application/json",
        )
    if isinstance(client, OpenAIResponsesClient):
        return client.chat(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=_temperature(agent_cfg),
            max_tokens=_max_output_tokens(agent_cfg),
            response_format={"type": "json_object"},
            reasoning_effort=agent_cfg.get("reasoning_effort"),
            text_verbosity=agent_cfg.get("text_verbosity"),
        )
    raise TypeError(f"Unsupported client type: {type(client)!r}")


def _candidate_overview(
    *,
    sheets: list[dict[str, Any]],
    evidence: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    overview = []
    for sheet in sheets:
        candidate_id = str(sheet["candidate_id"])
        packet = evidence.get(candidate_id, {})
        overview.append({
            "candidate_id": candidate_id,
            "start_frame": int(sheet["start_frame"]),
            "end_frame": int(sheet["end_frame"]),
            "context_start_frame": int(sheet.get("context_start_frame", sheet["start_frame"])),
            "context_end_frame": int(sheet.get("context_end_frame", sheet["end_frame"])),
            "proposal_type": sheet.get("proposal_type", "punch"),
            "sampled_timestamps": sheet.get("sampled_timestamps", []),
            "bbox_summary": packet.get("summary", {}),
            "pose_summary": packet.get("pose_summary", {"available": False}),
            "is_background": packet.get("is_background", False),
        })
    return overview


def _load_video_overview(video_name: str) -> dict[str, Any] | None:
    overview_path = SIDECARS_DIR / f"{video_name}_video_overview.json"
    if not overview_path.exists():
        return None
    overview = json.loads(overview_path.read_text(encoding="utf-8"))
    sheet_rel = overview.get("sheet_path")
    if not sheet_rel:
        return None
    sheet_path = PROJECT_ROOT / str(sheet_rel)
    if not sheet_path.exists():
        logger.warning("Video overview manifest exists but image is missing: %s", sheet_path)
        return None
    overview["sheet_abs_path"] = str(sheet_path)
    return overview


def _run_long_video_agent(
    *,
    video_cfg: dict[str, Any],
    config: dict[str, Any],
    labels: dict[str, Any],
    sheets: list[dict[str, Any]],
    evidence: dict[str, dict[str, Any]],
    clients: dict[str, ProviderClient],
    dry_run: bool,
) -> dict[str, Any]:
    del labels
    agents = config["agents"]
    agent_cfg = agents["long_video"]
    system_prompt, user_template = _load_prompt(PROMPTS_DIR / "agent_long_video_planning.md", {
        "actions": {},
        "outcomes": {},
        "postures": {},
    })
    long_video_input = {
        "video_metadata": _video_metadata(video_cfg),
        "candidates": _candidate_overview(sheets=sheets, evidence=evidence),
        "video_overview": _load_video_overview(str(video_cfg["video_name"])),
    }
    if dry_run:
        return {
            "video_name": video_cfg["video_name"],
            "dry_run": True,
            "important_ranges": [],
            "candidate_notes": [],
            "global_notes": "Dry run; long-video agent was not called.",
            "video_overview_available": bool(long_video_input["video_overview"]),
            "warnings": ["dry_run"],
        }

    provider_name = str(agent_cfg["provider"])
    rendered_prompt = _render_long_video_prompt(user_template, long_video_input)
    overview = long_video_input["video_overview"]
    try:
        if overview:
            raw = _call_vision_agent(
                client=clients[provider_name],
                agent_cfg=agent_cfg,
                system_prompt=system_prompt,
                user_prompt=rendered_prompt,
                image_path=Path(str(overview["sheet_abs_path"])),
            )
        else:
            raw = _call_text_agent(
                client=clients[provider_name],
                agent_cfg=agent_cfg,
                system_prompt=system_prompt,
                user_prompt=rendered_prompt,
            )
    except ProviderAPIError as exc:
        logger.warning("long_video failed for %s: %s", video_cfg["video_name"], exc)
        return {
            "video_name": video_cfg["video_name"],
            "important_ranges": [],
            "candidate_notes": [],
            "global_notes": "",
            "warnings": ["long_video_api_error"],
            "provider_status_code": exc.status_code,
            "provider_error": exc.body[:1000],
        }
    parsed, parsed_ok = extract_json_object(raw)
    if parsed is None:
        parsed = {
            "video_name": video_cfg["video_name"],
            "important_ranges": [],
            "candidate_notes": [],
            "global_notes": "",
            "warnings": ["long_video_parse_error"],
        }
    parsed["parsed_ok"] = parsed_ok
    parsed["raw_response"] = raw
    return parsed


def _prediction_annotations(agent_outputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    annotations: list[dict[str, Any]] = []
    for output in agent_outputs:
        prediction = output.get("prediction", {})
        if isinstance(prediction, dict):
            annotations.extend(
                ann
                for ann in prediction.get("annotations", [])
                if isinstance(ann, dict)
            )
    return annotations


def _label_key(ann: dict[str, Any]) -> tuple[int, int, int, int]:
    return (
        int(ann.get("person", -1)),
        int(ann.get("action", -1)),
        int(ann.get("outcome", -1)),
        int(ann.get("posture", -1)),
    )


def _pose_suggests_contact_or_body_mechanics(item: dict[str, Any]) -> bool:
    pose_summary = (
        item
        .get("bbox_evidence", {})
        .get("pose_summary", {})
    )
    if not isinstance(pose_summary, dict):
        return False

    interaction = pose_summary.get("interaction", {})
    if isinstance(interaction, dict):
        for key in (
            "p0_wrist_near_p1_head_frames",
            "p1_wrist_near_p0_head_frames",
            "p0_wrist_near_p1_torso_frames",
            "p1_wrist_near_p0_torso_frames",
        ):
            try:
                if int(interaction.get(key, 0)) > 0:
                    return True
            except (TypeError, ValueError):
                continue

    for person_key in ("person_0", "person_1"):
        person_pose = pose_summary.get(person_key, {})
        if not isinstance(person_pose, dict):
            continue
        cues = person_pose.get("dominant_pose_cues", [])
        if isinstance(cues, list) and any(
            cue in {"wrist_far_from_shoulder", "head_level_changes", "shoulder_rotation_changes"}
            for cue in cues
        ):
            return True
    return False


def _long_context_suggests_action(item: dict[str, Any]) -> bool:
    context = json.dumps(item.get("long_video_context", {}), ensure_ascii=False).lower()
    return any(
        phrase in context
        for phrase in (
            "punch",
            "jab",
            "cross",
            "hook",
            "uppercut",
            "exchange",
            "block",
            "slip",
            "duck",
            "clinch",
            "counter",
            "action",
        )
    )


def _needs_optional_verifier(
    *,
    agent_outputs: list[dict[str, Any]],
    item: dict[str, Any],
    policy: dict[str, Any],
) -> tuple[bool, str]:
    if not policy.get("enabled", True):
        return False, "disabled"

    if policy.get("call_on_parse_error", True) and any(output.get("parsed_ok") is not True for output in agent_outputs):
        return True, "primary_parse_error"

    annotations = _prediction_annotations(agent_outputs)
    if not annotations:
        if policy.get("call_on_pose_visual_conflict", True) and (
            _pose_suggests_contact_or_body_mechanics(item) or _long_context_suggests_action(item)
        ):
            return True, "no_label_but_pose_or_context_suggests_action"
        return False, "primary_found_no_action"

    low_confidence_threshold = float(policy.get("low_confidence_threshold", 0.72))
    if any(float(ann.get("confidence", 0.0)) < low_confidence_threshold for ann in annotations):
        return True, "low_primary_confidence"

    if policy.get("call_on_label_disagreement", True) and len(agent_outputs) > 1:
        labels = {_label_key(ann) for ann in annotations}
        if len(labels) > 1:
            return True, "primary_label_disagreement"

    return False, "primary_confident"


def _dry_run_prediction(
    *,
    agent_name: str,
    candidate_id: str,
    start_frame: int,
    end_frame: int,
) -> dict[str, Any]:
    return {
        "agent": agent_name,
        "parsed_ok": True,
        "raw_response": "[dry-run]",
        "prediction": normalize_agent_prediction(
            {"annotations": [], "warnings": ["dry_run"]},
            candidate_id=candidate_id,
            start_frame=start_frame,
            end_frame=end_frame,
        ),
    }


def process_video(
    *,
    video_cfg: dict[str, Any],
    config: dict[str, Any],
    labels: dict[str, Any],
    dry_run: bool,
    limit: int | None,
    allow_partial_canonical_write: bool,
    resume: bool,
    force: bool,
    skip_master: bool,
    skip_long_video: bool,
) -> int:
    video_name = str(video_cfg["video_name"])
    sheets_path = SIDECARS_DIR / f"{video_name}_frame_sheets.json"
    if not sheets_path.exists():
        logger.error("Frame-sheet manifest missing for %s: %s", video_name, sheets_path)
        return 0
    sheets = json.loads(sheets_path.read_text(encoding="utf-8"))
    if limit is not None:
        sheets = sheets[:limit]
    expected_ranges = _candidate_ranges(sheets)
    partial_run = limit is not None and not allow_partial_canonical_write
    out_path = SIDECARS_DIR / (
        f"{video_name}_agent_predictions_partial.json"
        if partial_run
        else f"{video_name}_agent_predictions.json"
    )
    results: list[dict[str, Any]] = (
        _load_existing_results(out_path, expected_ranges=expected_ranges, force=force)
        if resume and not dry_run
        else []
    )
    seen_candidates = {str(result.get("candidate_id")) for result in results}
    pending_sheets = [
        sheet for sheet in sheets
        if str(sheet["candidate_id"]) not in seen_candidates
    ]
    if not pending_sheets and results and not dry_run:
        logger.info(
            "%s -> all %d requested candidate prediction(s) already exist in %s",
            video_name,
            len(results),
            out_path.name,
        )
        if _has_successful_model_output(results):
            _write_results(out_path, results)
        return len(results)

    evidence = _load_evidence(video_name)
    agents = config["agents"]
    providers = config["providers"]
    pipeline_cfg = config.get("pipeline", {})
    candidate_labelers = _candidate_labeler_names(config)
    optional_verifiers = _optional_verifier_names(config)
    optional_policy = dict(pipeline_cfg.get("optional_verifier_policy", {}))
    if not candidate_labelers:
        logger.error("No candidate labeler agents are configured.")
        return len(results)
    candidate_system, candidate_template = _load_prompt(PROMPTS_DIR / "agent_candidate_labeling.md", labels)
    master_system, master_template = _load_prompt(PROMPTS_DIR / "agent_master_consensus.md", labels)

    clients: dict[str, ProviderClient] = {}

    def client_for(agent_name: str) -> ProviderClient:
        provider_name = str(agents[agent_name]["provider"])
        if provider_name not in clients:
            clients[provider_name] = create_provider_client(provider_name, providers)
        return clients[provider_name]

    if not dry_run and not skip_long_video:
        client_for("long_video")
    if not dry_run and not skip_master:
        client_for("master")

    long_video_context = (
        {
            "video_name": video_name,
            "important_ranges": [],
            "candidate_notes": [],
            "global_notes": "Long-video agent skipped.",
            "warnings": ["skipped"],
        }
        if skip_long_video
        else _run_long_video_agent(
            video_cfg=video_cfg,
            config=config,
            labels=labels,
            sheets=sheets,
            evidence=evidence,
            clients=clients,
            dry_run=dry_run,
        )
    )
    notes_by_candidate = {
        str(note.get("candidate_id")): note
        for note in long_video_context.get("candidate_notes", [])
        if isinstance(note, dict) and note.get("candidate_id") is not None
    }
    if not dry_run:
        context_path = SIDECARS_DIR / f"{video_name}_agent_long_video_context.json"
        context_path.write_text(
            json.dumps(long_video_context, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        logger.info("Saved long-video context to %s", context_path)

    for sheet in sheets:
        candidate_id = str(sheet["candidate_id"])
        start_frame = int(sheet["start_frame"])
        end_frame = int(sheet["end_frame"])
        if candidate_id in seen_candidates:
            logger.info("%s candidate %s -> reused existing prediction", video_name, candidate_id)
            continue
        image_path = PROJECT_ROOT / str(sheet["sheet_path"])
        item = _candidate_item(video_cfg=video_cfg, sheet=sheet, evidence=evidence)
        item["long_video_context"] = {
            "global_notes": long_video_context.get("global_notes", ""),
            "candidate_note": notes_by_candidate.get(candidate_id, {}),
        }
        user_prompt = _render_candidate_prompt(candidate_template, video_cfg=video_cfg, item=item)

        agent_outputs: list[dict[str, Any]] = []
        skipped_optional_verifiers: list[dict[str, str]] = []
        for agent_name in candidate_labelers:
            agent_cfg = agents[agent_name]
            if dry_run:
                agent_outputs.append(
                    _dry_run_prediction(
                        agent_name=agent_name,
                        candidate_id=candidate_id,
                        start_frame=start_frame,
                        end_frame=end_frame,
                    )
                )
                continue

            provider_name = str(agent_cfg["provider"])
            try:
                raw = _call_vision_agent(
                    client=client_for(agent_name),
                    agent_cfg=agent_cfg,
                    system_prompt=candidate_system,
                    user_prompt=user_prompt,
                    image_path=image_path,
                )
                parsed, parsed_ok = extract_json_object(raw)
            except ProviderAPIError as exc:
                logger.warning("%s failed for %s: %s", agent_name, candidate_id, exc)
                parsed, parsed_ok, raw = None, False, exc.body

            if parsed is None:
                parsed = {"annotations": [], "warnings": ["parse_or_api_error"]}
            agent_outputs.append({
                "agent": agent_name,
                "parsed_ok": parsed_ok,
                "raw_response": raw,
                "prediction": normalize_agent_prediction(
                    parsed,
                    candidate_id=candidate_id,
                    start_frame=start_frame,
                    end_frame=end_frame,
                ),
            })

        run_optional, optional_reason = _needs_optional_verifier(
            agent_outputs=agent_outputs,
            item=item,
            policy=optional_policy,
        )
        for agent_name in optional_verifiers:
            if not run_optional:
                skipped_optional_verifiers.append({"agent": agent_name, "reason": optional_reason})
                continue
            agent_cfg = agents[agent_name]
            if dry_run:
                agent_outputs.append(
                    _dry_run_prediction(
                        agent_name=agent_name,
                        candidate_id=candidate_id,
                        start_frame=start_frame,
                        end_frame=end_frame,
                    )
                )
                continue

            try:
                raw = _call_vision_agent(
                    client=client_for(agent_name),
                    agent_cfg=agent_cfg,
                    system_prompt=candidate_system,
                    user_prompt=user_prompt,
                    image_path=image_path,
                )
                parsed, parsed_ok = extract_json_object(raw)
            except (ProviderAPIError, ProviderConfigError) as exc:
                logger.warning("%s optional verifier failed for %s: %s", agent_name, candidate_id, exc)
                body = getattr(exc, "body", str(exc))
                parsed, parsed_ok, raw = None, False, body

            if parsed is None:
                parsed = {"annotations": [], "warnings": ["optional_verifier_parse_or_api_error"]}
            agent_outputs.append({
                "agent": agent_name,
                "optional_verifier": True,
                "trigger_reason": optional_reason,
                "parsed_ok": parsed_ok,
                "raw_response": raw,
                "prediction": normalize_agent_prediction(
                    parsed,
                    candidate_id=candidate_id,
                    start_frame=start_frame,
                    end_frame=end_frame,
                ),
            })

        normalized_agent_predictions = [entry["prediction"] for entry in agent_outputs]
        if skip_master or dry_run:
            final_prediction = consensus_without_master(
                candidate_id=candidate_id,
                start_frame=start_frame,
                end_frame=end_frame,
                agent_predictions=normalized_agent_predictions,
            )
        else:
            master_cfg = agents["master"]
            master_input = {
                "video_metadata": _video_metadata(video_cfg),
                "candidate": item,
                "agent_predictions": normalized_agent_predictions,
                "agent_roles": [
                    {
                        "agent": entry.get("agent"),
                        "optional_verifier": bool(entry.get("optional_verifier", False)),
                        "trigger_reason": entry.get("trigger_reason", ""),
                        "parsed_ok": entry.get("parsed_ok"),
                    }
                    for entry in agent_outputs
                ],
                "skipped_optional_verifiers": skipped_optional_verifiers,
                "optional_verifier_policy": optional_policy,
            }
            master_prompt = _render_consensus_prompt(master_template, master_input)
            provider_name = str(master_cfg["provider"])
            try:
                raw_master = _call_master_agent(
                    client=client_for("master"),
                    agent_cfg=master_cfg,
                    system_prompt=master_system,
                    user_prompt=master_prompt,
                )
                parsed_master, parsed_ok = extract_json_object(raw_master)
            except ProviderAPIError as exc:
                logger.warning("master failed for %s: %s", candidate_id, exc)
                parsed_master, parsed_ok, raw_master = None, False, exc.body
            if parsed_master is None:
                final_prediction = consensus_without_master(
                    candidate_id=candidate_id,
                    start_frame=start_frame,
                    end_frame=end_frame,
                    agent_predictions=normalized_agent_predictions,
                )
                final_prediction["warnings"].append("master_parse_or_api_error")
            else:
                final_prediction = normalize_agent_prediction(
                    parsed_master,
                    candidate_id=candidate_id,
                    start_frame=start_frame,
                    end_frame=end_frame,
                )
                final_prediction["consensus_notes"] = str(parsed_master.get("consensus_notes", ""))
                final_prediction["master_parsed_ok"] = parsed_ok
                final_prediction["master_raw_response"] = raw_master

        results.append({
            "candidate_id": candidate_id,
            "candidate_start_frame": start_frame,
            "candidate_end_frame": end_frame,
            "agent_outputs": agent_outputs,
            "annotations": final_prediction["annotations"],
            "consensus_notes": final_prediction.get("consensus_notes", ""),
            "warnings": final_prediction.get("warnings", []),
            "master_parsed_ok": final_prediction.get("master_parsed_ok"),
            "skipped_optional_verifiers": skipped_optional_verifiers,
        })
        seen_candidates.add(candidate_id)
        logger.info(
            "%s candidate %s -> agents=%d final_annotations=%d",
            video_name,
            candidate_id,
            len(agent_outputs),
            len(final_prediction["annotations"]),
        )
        if not dry_run:
            _write_results(out_path, results)

    if not dry_run:
        if not _has_successful_model_output(results):
            if out_path.exists():
                out_path.unlink()
            if not partial_run:
                canonical_path = SIDECARS_DIR / f"{video_name}_agent_predictions.json"
                if canonical_path.exists():
                    canonical_path.unlink()
            error_path = SIDECARS_DIR / (
                f"{video_name}_agent_errors_partial.json"
                if partial_run
                else f"{video_name}_agent_errors.json"
            )
            error_path.write_text(
                json.dumps(
                    {
                        "video_name": video_name,
                        "partial_run": partial_run,
                        "error": "No provider returned a parseable model response.",
                        "results": results,
                    },
                    indent=2,
                    ensure_ascii=False,
                    allow_nan=False,
                ),
                encoding="utf-8",
            )
            logger.error(
                "No provider returned a parseable model response for %s; wrote errors to %s",
                video_name,
                error_path,
            )
            return len(results)
        _write_results(out_path, results)
        logger.info(
            "Saved %d %sagent predictions to %s",
            len(results),
            "partial " if partial_run else "",
            out_path,
        )
    return len(results)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run modular OpenAI/Gemini/Qwen annotation agents.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--videos-config",
        type=Path,
        default=CONFIGS_DIR / "pilot_videos.json",
        help="Path to the video manifest JSON.",
    )
    parser.add_argument("--env", type=Path, default=PROJECT_ROOT / ".env")
    parser.add_argument("--video-name", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--allow-partial-canonical-write",
        action="store_true",
        help=(
            "Allow --limit runs to write the canonical *_agent_predictions.json. "
            "By default limited live runs write *_agent_predictions_partial.json."
        ),
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Do not reuse existing agent prediction sidecars.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute predictions even when matching sidecar records already exist.",
    )
    parser.add_argument("--skip-master", action="store_true")
    parser.add_argument("--skip-long-video", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    load_dotenv(args.env)
    config = _load_config(args.config)
    labels = json.loads((CONFIGS_DIR / "labels.json").read_text(encoding="utf-8"))
    pilot_videos = json.loads(args.videos_config.read_text(encoding="utf-8"))
    if args.video_name:
        pilot_videos = [video for video in pilot_videos if video.get("video_name") == args.video_name]
        if not pilot_videos:
            logger.error("Video '%s' not found in %s", args.video_name, args.videos_config)
            sys.exit(1)

    total = 0
    for video_cfg in pilot_videos:
        total += process_video(
            video_cfg=video_cfg,
            config=config,
            labels=labels,
            dry_run=args.dry_run,
            limit=args.limit,
            allow_partial_canonical_write=args.allow_partial_canonical_write,
            resume=not args.no_resume,
            force=args.force,
            skip_master=args.skip_master,
            skip_long_video=args.skip_long_video,
        )
    logger.info("Done - processed %d candidate(s).", total)


if __name__ == "__main__":
    main()
