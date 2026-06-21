#!/usr/bin/env python3
"""Audit the AI-assisted annotation pipeline against the project goal.

This command makes no provider API calls. It checks the local contract evidence:
provider config shape, labels, inputs, tracking parquet sidecars, candidate and
frame-sheet manifests, agent predictions, and app-compatible exports.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

from provider_adapters import PROJECT_ROOT, load_dotenv
from validate_annotation_outputs import validate_output
from validate_tracking_outputs import validate_tracking_output

CONFIGS_DIR = PROJECT_ROOT / "configs"
SIDECARS_DIR = PROJECT_ROOT / "data" / "sidecars"
OUTPUTS_DIR = PROJECT_ROOT / "data" / "outputs"

EXPECTED_ACTION_IDS = {*range(1, 21), 99}
EXPECTED_OUTCOME_IDS = set(range(0, 6))
EXPECTED_POSTURE_IDS = set(range(0, 6))
EXPECTED_PERSON_IDS = {0, 1}
EXPECTED_AGENTS = {
    "master": ("openrouter", "openai/gpt-5.5"),
    "long_video": ("gemini", "gemini-3.1-pro-preview"),
    "cheap_batch_labeler": ("gemini", "gemini-3.5-flash"),
    "open_vlm_verifier": ("openrouter", "qwen/qwen3-vl-235b-a22b-thinking"),
}
REQUIRED_AGENTS = {"master", "long_video", "cheap_batch_labeler"}


class Audit:
    def __init__(self) -> None:
        self.failures: list[str] = []
        self.warnings: list[str] = []

    def pass_(self, message: str) -> None:
        print(f"[PASS] {message}")

    def warn(self, message: str) -> None:
        self.warnings.append(message)
        print(f"[WARN] {message}")

    def fail(self, message: str) -> None:
        self.failures.append(message)
        print(f"[FAIL] {message}")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _load_agent_config(path: Path | None) -> dict[str, Any]:
    config_path = path or (CONFIGS_DIR / "agent_pipeline.json")
    if not config_path.exists():
        config_path = CONFIGS_DIR / "agent_pipeline.example.json"
    return _load_json(config_path)


def _project_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def _path_exists(path_value: str) -> bool:
    if not path_value:
        return False
    path = Path(path_value)
    if path.is_absolute():
        return path.exists()
    return (PROJECT_ROOT / path).exists() or (Path.cwd() / path).exists()


def _xmem_import_available() -> bool:
    for module_name in ("xmem", "XMem", "inference_core", "model.network"):
        try:
            if importlib.util.find_spec(module_name):
                return True
        except (ImportError, AttributeError, ValueError):
            continue
    return False


def _check_labels(audit: Audit) -> None:
    labels_path = CONFIGS_DIR / "labels.json"
    if not labels_path.exists():
        audit.fail(f"labels config missing: {labels_path}")
        return
    labels = _load_json(labels_path)
    checks = [
        ("actions", EXPECTED_ACTION_IDS),
        ("outcomes", EXPECTED_OUTCOME_IDS),
        ("postures", EXPECTED_POSTURE_IDS),
        ("persons", EXPECTED_PERSON_IDS),
    ]
    for key, expected in checks:
        actual = {int(item) for item in labels.get(key, {}).keys()}
        if actual != expected:
            audit.fail(f"labels.{key} ids mismatch: {sorted(actual)}")
        else:
            audit.pass_(f"labels.{key} ids match the annotation app contract")


def _check_providers(audit: Audit, config: dict[str, Any], env_path: Path) -> None:
    loaded = load_dotenv(env_path)
    if env_path.exists():
        audit.pass_(f".env loaded with {len(loaded)} key name(s)")
    else:
        audit.fail(f".env missing: {env_path}")

    providers = config.get("providers", {})
    expected_provider_envs = {
        "gemini": "GEMINI_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
    }
    pipeline = config.get("pipeline", {})
    optional_verifiers = {
        str(name)
        for name in pipeline.get("optional_verifiers", [])
        if isinstance(name, str)
    }
    required_provider_names = {
        str(config.get("agents", {}).get(agent_name, {}).get("provider"))
        for agent_name in REQUIRED_AGENTS
        if config.get("agents", {}).get(agent_name, {}).get("provider")
    }
    optional_provider_names = {
        str(config.get("agents", {}).get(agent_name, {}).get("provider"))
        for agent_name in optional_verifiers
        if config.get("agents", {}).get(agent_name, {}).get("provider")
    }

    for provider_name, required_env in expected_provider_envs.items():
        provider_cfg = providers.get(provider_name)
        if not provider_cfg:
            if provider_name in required_provider_names:
                audit.fail(f"provider config missing: {provider_name}")
            elif provider_name in optional_provider_names:
                audit.warn(f"optional provider config missing: {provider_name}")
            continue
        env_names = [provider_cfg.get("api_key_env")]
        env_names.extend(provider_cfg.get("api_key_envs", []) if isinstance(provider_cfg.get("api_key_envs"), list) else [])
        if required_env not in env_names:
            audit.fail(f"{provider_name} does not use expected env var {required_env}")
        elif os.environ.get(required_env):
            audit.pass_(f"{provider_name} API key env var is set")
        elif provider_name in required_provider_names:
            audit.fail(f"{provider_name} API key env var is missing: {required_env}")
        else:
            audit.warn(f"{provider_name} API key env var is missing for optional verifier: {required_env}")

    agents = config.get("agents", {})
    for agent_name, (expected_provider, expected_model) in EXPECTED_AGENTS.items():
        agent_cfg = agents.get(agent_name)
        if not agent_cfg:
            if agent_name in REQUIRED_AGENTS:
                audit.fail(f"agent missing: {agent_name}")
            else:
                audit.warn(f"optional agent missing: {agent_name}")
            continue
        provider = agent_cfg.get("provider")
        model = agent_cfg.get("model")
        if provider == expected_provider and model == expected_model:
            prefix = "optional agent" if agent_name not in REQUIRED_AGENTS else "agent"
            audit.pass_(f"{prefix} {agent_name} configured as {provider}/{model}")
        else:
            message = f"agent {agent_name} expected {expected_provider}/{expected_model}, got {provider}/{model}"
            audit.fail(message) if agent_name in REQUIRED_AGENTS else audit.warn(message)

    tracking = config.get("tracking", {})
    if tracking.get("current_source") == "existing_xml_bbox":
        audit.pass_("tracking.current_source uses existing XML/app boxer boxes")
    else:
        audit.fail(f"tracking.current_source must default to existing_xml_bbox, got {tracking.get('current_source')!r}")
    if tracking.get("yolo", {}).get("enabled"):
        audit.fail("tracking.yolo.enabled must be false in the corrected default flow")
    else:
        audit.pass_("YOLO detector/tracker fallback is disabled by default")


def _check_inputs(audit: Audit, videos: list[dict[str, Any]]) -> None:
    if len(videos) != 5:
        audit.warn(f"pilot manifest has {len(videos)} video(s), expected 5 for the current pilot")
    else:
        audit.pass_("pilot manifest contains 5 videos")
    for entry in videos:
        name = entry.get("video_name", "?")
        for key in ("video_path", "xml_path"):
            value = str(entry.get(key, ""))
            path = _project_path(value)
            if path.exists():
                audit.pass_(f"{name}: {key} exists")
            else:
                audit.fail(f"{name}: {key} missing: {value}")
        for key in ("fps", "total_frames", "duration_sec", "height", "width"):
            if entry.get(key):
                continue
            audit.fail(f"{name}: manifest missing/zero metadata field {key}")


def _expected_candidate_ranges(video_name: str) -> dict[str, tuple[int, int]]:
    frame_sheets_path = SIDECARS_DIR / f"{video_name}_frame_sheets.json"
    candidates_path = SIDECARS_DIR / f"{video_name}_candidates.json"
    source_path = frame_sheets_path if frame_sheets_path.exists() else candidates_path
    if not source_path.exists():
        return {}
    rows = _load_json(source_path)
    return {
        str(row["candidate_id"]): (int(row["start_frame"]), int(row["end_frame"]))
        for row in rows
    }


def _check_stage_artifacts(audit: Audit, entry: dict[str, Any], *, pose_required: bool) -> None:
    video_name = str(entry["video_name"])
    required_json_lists = [
        ("candidates", SIDECARS_DIR / f"{video_name}_candidates.json"),
        ("frame_sheets", SIDECARS_DIR / f"{video_name}_frame_sheets.json"),
    ]
    counts: dict[str, int] = {}
    for label, path in required_json_lists:
        if not path.exists():
            audit.fail(f"{video_name}: missing {label}: {path}")
            continue
        rows = _load_json(path)
        if not isinstance(rows, list) or not rows:
            audit.fail(f"{video_name}: {label} must be a non-empty list")
            continue
        counts[label] = len(rows)
        audit.pass_(f"{video_name}: {label} has {len(rows)} row(s)")

    if counts.get("candidates") and counts.get("frame_sheets") and counts["candidates"] != counts["frame_sheets"]:
        audit.fail(
            f"{video_name}: candidate/frame-sheet count mismatch "
            f"{counts['candidates']} != {counts['frame_sheets']}"
        )

    overview_path = SIDECARS_DIR / f"{video_name}_video_overview.json"
    if overview_path.exists():
        overview = _load_json(overview_path)
        sheet_path = PROJECT_ROOT / str(overview.get("sheet_path", ""))
        if sheet_path.exists():
            audit.pass_(f"{video_name}: video overview sheet exists")
        else:
            audit.fail(f"{video_name}: video overview manifest points to missing image")
    else:
        audit.fail(f"{video_name}: missing video overview manifest")

    pose_summary_path = SIDECARS_DIR / f"{video_name}_pose_summary.json"
    pose_keypoints_path = SIDECARS_DIR / f"{video_name}_pose_keypoints.parquet"
    if pose_summary_path.exists() and pose_keypoints_path.exists():
        pose_rows = _load_json(pose_summary_path)
        if isinstance(pose_rows, list) and counts.get("candidates") and len(pose_rows) == counts["candidates"]:
            audit.pass_(f"{video_name}: pose summaries cover {len(pose_rows)} candidate(s)")
        elif isinstance(pose_rows, list):
            audit.fail(
                f"{video_name}: pose summary count {len(pose_rows)} != candidates {counts.get('candidates')}"
            )
        else:
            audit.fail(f"{video_name}: pose summary must be a list")
    else:
        message = f"{video_name}: pose sidecars missing"
        audit.fail(message) if pose_required else audit.warn(message)

    evidence_paths = sorted(SIDECARS_DIR.glob(f"{video_name}_evidence_batch_*.json"))
    if evidence_paths:
        packet_count = 0
        for path in evidence_paths:
            rows = _load_json(path)
            if isinstance(rows, list):
                packet_count += len(rows)
        if counts.get("candidates") and packet_count != counts["candidates"]:
            audit.fail(f"{video_name}: evidence packet count {packet_count} != candidates {counts['candidates']}")
        else:
            audit.pass_(f"{video_name}: evidence packets cover {packet_count} candidate(s)")
    else:
        audit.fail(f"{video_name}: evidence batch files missing")


def _check_agent_predictions(audit: Audit, entry: dict[str, Any], *, require_master: bool) -> None:
    video_name = str(entry["video_name"])
    path = SIDECARS_DIR / f"{video_name}_agent_predictions.json"
    if not path.exists():
        audit.fail(f"{video_name}: canonical agent predictions missing")
        return
    predictions = _load_json(path)
    if not isinstance(predictions, list) or not predictions:
        audit.fail(f"{video_name}: canonical agent predictions must be a non-empty list")
        return

    expected_ranges = _expected_candidate_ranges(video_name)
    predicted_ids = {str(row.get("candidate_id", "")) for row in predictions}
    if set(expected_ranges) != predicted_ids:
        audit.fail(
            f"{video_name}: prediction ids do not match candidates "
            f"missing={sorted(set(expected_ranges) - predicted_ids)} extra={sorted(predicted_ids - set(expected_ranges))}"
        )
        return

    parse_failures = 0
    master_failures = 0
    raw_annotations = 0
    for row in predictions:
        candidate_id = str(row.get("candidate_id", ""))
        observed = (int(row.get("candidate_start_frame", -1)), int(row.get("candidate_end_frame", -1)))
        if observed != expected_ranges[candidate_id]:
            audit.fail(f"{video_name}: stale prediction range for {candidate_id}")
        if require_master and row.get("master_parsed_ok") is not True:
            master_failures += 1
        for agent_output in row.get("agent_outputs", []):
            if agent_output.get("parsed_ok") is not True:
                parse_failures += 1
        raw_annotations += len(row.get("annotations", []))

    if require_master and master_failures:
        audit.fail(f"{video_name}: {master_failures} master output(s) did not parse")
    elif require_master:
        audit.pass_(f"{video_name}: all master consensus outputs parsed")
    if parse_failures:
        audit.fail(f"{video_name}: {parse_failures} subagent output(s) did not parse")
    else:
        audit.pass_(f"{video_name}: all subagent outputs parsed")
    audit.pass_(f"{video_name}: canonical predictions cover {len(predictions)} candidate(s), raw annotations={raw_annotations}")


def _check_tracking_and_exports(audit: Audit, entry: dict[str, Any], *, app_fps: float) -> None:
    video_name = str(entry["video_name"])
    tracking_errors, tracking_warnings = validate_tracking_output(entry, min_present_ratio=0.05)
    for warning in tracking_warnings:
        audit.warn(warning)
    if tracking_errors:
        for error in tracking_errors:
            audit.fail(error)
    else:
        audit.pass_(f"{video_name}: tracking output validates")

    segment_count, export_errors = validate_output(
        manifest_video=entry,
        app_fps=app_fps,
        allow_empty=False,
        allow_neutral=False,
    )
    if export_errors:
        for error in export_errors:
            audit.fail(error)
    else:
        audit.pass_(f"{video_name}: app export validates with {segment_count} segment(s)")


def _check_optional_tracking(audit: Audit, config: dict[str, Any], *, strict_optional: bool) -> None:
    tracking = config.get("tracking", {})
    pose_cfg = config.get("pose", {})
    yolo_cfg = tracking.get("yolo", {})
    xmem_cfg = tracking.get("xmem", {})

    pose_model = str(pose_cfg.get("model_path", ""))
    pose_model_exists = _path_exists(pose_model)
    if pose_cfg.get("enabled", False) and pose_model_exists:
        audit.pass_(f"YOLO pose model path exists: {pose_model}")
    elif pose_cfg.get("enabled", False):
        audit.fail(f"YOLO pose model path missing: {pose_model or '(unset)'}")
    else:
        audit.warn("YOLO pose extraction is disabled")

    yolo_model = str(yolo_cfg.get("model_path", ""))
    if yolo_cfg.get("enabled"):
        message = (
            "YOLO detector/tracker fallback is enabled. The corrected default flow should "
            "use existing XML/app boxes and YOLO pose only."
        )
        audit.fail(message)
    elif _path_exists(yolo_model):
        audit.warn(f"Unused YOLO detector weights are present: {yolo_model}")
    else:
        audit.pass_("YOLO detector/tracker fallback is disabled and not required")

    xmem_checkpoint = str(xmem_cfg.get("checkpoint_path", ""))
    xmem_package = _xmem_import_available()
    xmem_checkpoint_exists = _path_exists(xmem_checkpoint)
    if xmem_package and xmem_checkpoint_exists:
        audit.pass_("XMem package and checkpoint are available")
    else:
        message = (
            "XMem backend is not runnable locally "
            f"(package_available={xmem_package}, checkpoint_exists={xmem_checkpoint_exists})"
        )
        audit.fail(message) if strict_optional else audit.warn(message)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit local pipeline readiness without API calls.")
    parser.add_argument("--videos-config", type=Path, default=CONFIGS_DIR / "pilot_videos.json")
    parser.add_argument("--agent-config", type=Path, default=None)
    parser.add_argument("--env", type=Path, default=PROJECT_ROOT / ".env")
    parser.add_argument("--app-fps", type=float, default=10.0)
    parser.add_argument(
        "--strict-optional",
        action="store_true",
        help="Treat missing optional YOLO/XMem readiness as audit failures.",
    )
    parser.add_argument(
        "--allow-missing-master",
        action="store_true",
        help="Do not require master_parsed_ok=true for every candidate.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    audit = Audit()

    if not args.videos_config.exists():
        raise SystemExit(f"Video manifest not found: {args.videos_config}")

    config = _load_agent_config(args.agent_config)
    videos: list[dict[str, Any]] = _load_json(args.videos_config)
    pose_required = bool(config.get("pose", {}).get("enabled", False))

    print("== Config ==")
    _check_labels(audit)
    _check_providers(audit, config, args.env)

    print("\n== Inputs ==")
    _check_inputs(audit, videos)

    print("\n== Per-Video Artifacts ==")
    for entry in videos:
        _check_stage_artifacts(audit, entry, pose_required=pose_required)
        _check_agent_predictions(audit, entry, require_master=not args.allow_missing_master)
        _check_tracking_and_exports(audit, entry, app_fps=args.app_fps)

    print("\n== Tracking/Pose Backends ==")
    _check_optional_tracking(audit, config, strict_optional=args.strict_optional)

    print("\n== Summary ==")
    print(f"failures={len(audit.failures)} warnings={len(audit.warnings)}")
    if audit.failures:
        for item in audit.failures:
            print(f"  FAIL: {item}")
        sys.exit(1)
    if audit.warnings:
        for item in audit.warnings:
            print(f"  WARN: {item}")
    print("Audit passed.")


if __name__ == "__main__":
    main()
