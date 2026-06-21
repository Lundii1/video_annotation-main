#!/usr/bin/env python3
"""Run the full AI-assisted annotation backend pipeline.

This is a thin orchestration layer around the existing stage scripts. It does
not define a new annotation schema; the final stage still writes the app's
existing ``data/outputs/{video_name}_annotation.json`` format.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

from discover_inputs import _estimate_from_xml, _probe_video, _slug_from_filename
from provider_adapters import ProviderConfigError, api_key_from_env, load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRATCH_DIR = PROJECT_ROOT / "scratch"
CONFIGS_DIR = PROJECT_ROOT / "configs"

logger = logging.getLogger(__name__)


def _run_stage(args: list[str]) -> None:
    logger.info("Running: %s", " ".join(args))
    subprocess.run(
        [sys.executable, *args],
        cwd=PROJECT_ROOT,
        check=True,
    )


def _add_video_arg(command: list[str], video_name: str | None) -> list[str]:
    if video_name:
        return [*command, "--video-name", video_name]
    return command


def _manifest_path_value(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        pass
    try:
        return str(Path("..") / resolved.relative_to(PROJECT_ROOT.parent.resolve())).replace("\\", "/")
    except ValueError:
        return str(resolved).replace("\\", "/")


def _build_direct_manifest(
    *,
    video_path: Path,
    xml_path: Path,
    video_name: str | None,
) -> tuple[Path, str]:
    video_path = video_path.resolve()
    xml_path = xml_path.resolve()
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    if not xml_path.exists():
        raise FileNotFoundError(f"XML file not found: {xml_path}")

    meta = _probe_video(video_path)
    if meta is None:
        logger.info("ffprobe failed or is unavailable; using XML metadata fallback.")
        meta = _estimate_from_xml(xml_path)

    resolved_video_name = video_name or _slug_from_filename(video_path.name)
    entry = {
        "video_path": _manifest_path_value(video_path),
        "xml_path": _manifest_path_value(xml_path),
        "video_name": resolved_video_name,
        "fps": meta["fps"],
        "total_frames": meta["total_frames"],
        "duration_sec": meta["duration_sec"],
        "width": meta["width"],
        "height": meta["height"],
    }

    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = SCRATCH_DIR / f"{resolved_video_name}_videos.json"
    manifest_path.write_text(
        json.dumps([entry], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    logger.info("Wrote direct-ingestion manifest: %s", manifest_path)
    return manifest_path, resolved_video_name


def _load_agent_config(path: Path | None) -> dict:
    config_path = path or (CONFIGS_DIR / "agent_pipeline.json")
    if not config_path.exists():
        config_path = CONFIGS_DIR / "agent_pipeline.example.json"
    return json.loads(config_path.read_text(encoding="utf-8"))


def _agent_list(config: dict, key: str, fallback: list[str]) -> list[str]:
    agents = config.get("agents", {})
    pipeline = config.get("pipeline", {})
    configured = pipeline.get(key)
    if isinstance(configured, list):
        names = [str(name) for name in configured if str(name) in agents]
    else:
        names = [name for name in fallback if name in agents]
    return list(dict.fromkeys(names))


def _required_live_agents(config: dict) -> list[str]:
    agents = config.get("agents", {})
    required = _agent_list(config, "candidate_labelers", ["cheap_batch_labeler"])
    if "long_video" in agents:
        required.append("long_video")
    if "master" in agents:
        required.append("master")

    policy = config.get("pipeline", {}).get("optional_verifier_policy", {})
    if policy.get("preflight_optional_verifiers", False):
        required.extend(_agent_list(config, "optional_verifiers", []))
    return list(dict.fromkeys(required))


def _preflight_provider_keys(*, agent_config: Path | None, env_path: Path) -> None:
    load_dotenv(env_path)
    config = _load_agent_config(agent_config)
    providers = config.get("providers", {})
    agents = config.get("agents", {})
    required_provider_names = {
        str(agents[agent_name].get("provider"))
        for agent_name in _required_live_agents(config)
        if agent_name in agents and agents[agent_name].get("provider")
    }
    missing: list[str] = []
    for provider_name in sorted(required_provider_names):
        provider_cfg = providers.get(provider_name)
        if not provider_cfg:
            missing.append(f"{provider_name}:missing_provider_config")
            continue
        try:
            api_key_from_env(provider_cfg)
        except ProviderConfigError:
            env_names: list[str] = []
            if provider_cfg.get("api_key_env"):
                env_names.append(str(provider_cfg["api_key_env"]))
            if isinstance(provider_cfg.get("api_key_envs"), list):
                env_names.extend(str(name) for name in provider_cfg["api_key_envs"])
            missing.append(f"{provider_name}:{'|'.join(env_names) or 'missing_key_env'}")
    if missing:
        details = ", ".join(missing)
        raise SystemExit(
            f"Missing provider API key(s) for live agent run: {details}. "
            f"Add them to {env_path} or use --dry-run-agents."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the full self-supervised annotation backend pipeline.",
    )
    parser.add_argument("--video-name", type=str, default=None)
    parser.add_argument(
        "--videos-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "pilot_videos.json",
        help="Path to an existing video manifest JSON.",
    )
    parser.add_argument(
        "--video-path",
        type=Path,
        default=None,
        help="Direct video path for one-off ingestion.",
    )
    parser.add_argument(
        "--xml-path",
        type=Path,
        default=None,
        help="Direct XML bbox path for one-off ingestion.",
    )
    parser.add_argument(
        "--dry-run-agents",
        action="store_true",
        help="Build local artifacts but do not call OpenRouter/Gemini.",
    )
    parser.add_argument(
        "--agent-config",
        type=Path,
        default=None,
        help="Path to agent provider/model config. Defaults to configs/agent_pipeline.json or the example.",
    )
    parser.add_argument(
        "--env",
        type=Path,
        default=PROJECT_ROOT / ".env",
        help="Path to local .env containing provider API keys.",
    )
    parser.add_argument(
        "--skip-discover",
        action="store_true",
        help="Reuse configs/pilot_videos.json instead of scanning input files.",
    )
    parser.add_argument(
        "--skip-agent-labeling",
        action="store_true",
        help="Stop after visual evidence generation.",
    )
    parser.add_argument(
        "--force-agent",
        action="store_true",
        help="Regenerate agent predictions even when matching sidecar records already exist.",
    )
    parser.add_argument(
        "--tracking-source",
        choices=["auto", "existing_xml_bbox", "xml", "yolo", "xmem"],
        default=None,
        help="Override tracking.current_source for this run.",
    )
    parser.add_argument(
        "--skip-export",
        action="store_true",
        help="Do not write app-compatible output JSON.",
    )
    parser.add_argument(
        "--force-sheets",
        action="store_true",
        help="Regenerate candidate and overview sheets even when images exist.",
    )
    parser.add_argument(
        "--skip-pose",
        action="store_true",
        help="Skip local pose keypoint extraction from existing bbox crops.",
    )
    parser.add_argument(
        "--force-pose",
        action="store_true",
        help="Regenerate pose keypoint and pose summary sidecars.",
    )
    parser.add_argument(
        "--pose-sample-fps",
        type=float,
        default=12.0,
        help="Dense full-video pose sampling FPS used before punch candidate generation.",
    )
    parser.add_argument("--max-action", type=int, default=48)
    parser.add_argument("--max-background", type=int, default=0)
    parser.add_argument("--frames-per-candidate", type=int, default=12)
    parser.add_argument("--overview-frames", type=int, default=18)
    parser.add_argument(
        "--bbox-width",
        type=int,
        default=1,
        help="BBox outline stroke width for generated contact sheets.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    videos_config = args.videos_config
    video_name = args.video_name

    if args.video_path or args.xml_path:
        if not args.video_path or not args.xml_path:
            raise SystemExit("--video-path and --xml-path must be provided together.")
        videos_config, video_name = _build_direct_manifest(
            video_path=args.video_path,
            xml_path=args.xml_path,
            video_name=args.video_name,
        )
    elif not args.skip_discover:
        _run_stage(["scripts/discover_inputs.py"])

    if not args.skip_agent_labeling and not args.dry_run_agents:
        _preflight_provider_keys(agent_config=args.agent_config, env_path=args.env)

    tracking_cmd = [
        "scripts/run_tracking_layer.py",
        "--videos-config",
        str(videos_config),
    ]
    if args.agent_config:
        tracking_cmd.extend(["--agent-config", str(args.agent_config)])
    if args.tracking_source:
        tracking_cmd.extend(["--source", args.tracking_source])
    _run_stage(_add_video_arg(tracking_cmd, video_name))
    _run_stage(_add_video_arg([
        "scripts/validate_tracking_outputs.py",
        "--videos-config",
        str(videos_config),
    ], video_name))

    if not args.skip_pose:
        dense_pose_cmd = [
            "scripts/extract_pose_keypoints.py",
            "--videos-config",
            str(videos_config),
            "--sample-fps",
            str(args.pose_sample_fps),
            "--keypoints-only",
        ]
        if args.agent_config:
            dense_pose_cmd.extend(["--agent-config", str(args.agent_config)])
        if args.force_pose:
            dense_pose_cmd.append("--force")
        _run_stage(_add_video_arg(dense_pose_cmd, video_name))

    _run_stage(_add_video_arg([
        "scripts/generate_candidates.py",
        "--videos-config",
        str(videos_config),
        "--max-action",
        str(args.max_action),
        "--max-background",
        str(args.max_background),
    ], video_name))

    sheet_cmd = [
        "scripts/generate_frame_sheets.py",
        "--videos-config",
        str(videos_config),
        "--frames-per-candidate",
        str(args.frames_per_candidate),
        "--overview-frames",
        str(args.overview_frames),
        "--bbox-width",
        str(args.bbox_width),
    ]
    if args.force_sheets:
        sheet_cmd.append("--force")
    _run_stage(_add_video_arg(sheet_cmd, video_name))

    if not args.skip_pose:
        pose_cmd = [
            "scripts/extract_pose_keypoints.py",
            "--videos-config",
            str(videos_config),
            "--sample-fps",
            str(args.pose_sample_fps),
        ]
        if args.agent_config:
            pose_cmd.extend(["--agent-config", str(args.agent_config)])
        _run_stage(_add_video_arg(pose_cmd, video_name))

    _run_stage(_add_video_arg([
        "scripts/build_evidence_packets.py",
        "--videos-config",
        str(videos_config),
    ], video_name))

    if args.skip_agent_labeling:
        logger.info("Stopping before agent labeling because --skip-agent-labeling was set.")
        return

    agent_cmd = [
        "scripts/run_agent_pipeline.py",
        "--videos-config",
        str(videos_config),
        "--env",
        str(args.env),
    ]
    if args.agent_config:
        agent_cmd.extend(["--config", str(args.agent_config)])
    if args.dry_run_agents:
        agent_cmd.append("--dry-run")
    if args.force_agent:
        agent_cmd.append("--force")
    _run_stage(_add_video_arg(agent_cmd, video_name))

    if args.skip_export:
        logger.info("Stopping before export because --skip-export was set.")
        return

    _run_stage(_add_video_arg([
        "scripts/export_annotation_json.py",
        "--videos-config",
        str(videos_config),
    ], video_name))
    _run_stage(_add_video_arg([
        "scripts/validate_annotation_outputs.py",
        "--videos-config",
        str(videos_config),
    ], video_name))
    logger.info("Full pipeline finished.")


if __name__ == "__main__":
    main()
