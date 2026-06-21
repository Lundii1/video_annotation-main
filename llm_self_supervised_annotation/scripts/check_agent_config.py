#!/usr/bin/env python3
"""Validate agent/provider configuration without making API calls."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
from typing import Any

from provider_adapters import PROJECT_ROOT, load_dotenv

CONFIGS_DIR = PROJECT_ROOT / "configs"


def _load_config(path: Path | None) -> dict[str, Any]:
    config_path = path or (CONFIGS_DIR / "agent_pipeline.json")
    if not config_path.exists():
        config_path = CONFIGS_DIR / "agent_pipeline.example.json"
    return json.loads(config_path.read_text(encoding="utf-8"))


def _env_status(env_name: str) -> str:
    return "set" if os.environ.get(env_name) else "missing"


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate AI agent provider config.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--env", type=Path, default=PROJECT_ROOT / ".env")
    args = parser.parse_args()

    loaded = load_dotenv(args.env)
    config = _load_config(args.config)
    providers = config.get("providers", {})
    agents = config.get("agents", {})

    print(f"env_file={args.env}")
    print(f"env_file_loaded_keys={','.join(sorted(loaded)) if loaded else '(none)'}")
    print("")
    print("Providers:")
    for provider_name, provider_cfg in providers.items():
        env_names = []
        if provider_cfg.get("api_key_env"):
            env_names.append(str(provider_cfg["api_key_env"]))
        if isinstance(provider_cfg.get("api_key_envs"), list):
            env_names.extend(str(name) for name in provider_cfg["api_key_envs"])
        statuses = ", ".join(f"{name}:{_env_status(name)}" for name in env_names)
        print(f"- {provider_name}: provider={provider_cfg.get('provider')} keys=[{statuses}]")

    print("")
    print("Agents:")
    for agent_name, agent_cfg in agents.items():
        print(
            f"- {agent_name}: provider={agent_cfg.get('provider')} "
            f"model={agent_cfg.get('model')}"
        )

    pipeline = config.get("pipeline", {})
    if pipeline:
        print("")
        print("Pipeline:")
        print(f"- candidate_labelers={pipeline.get('candidate_labelers', [])}")
        print(f"- optional_verifiers={pipeline.get('optional_verifiers', [])}")
        policy = pipeline.get("optional_verifier_policy", {})
        if isinstance(policy, dict):
            print(
                "- optional_verifier_policy="
                f"enabled={policy.get('enabled', True)} "
                f"low_confidence_threshold={policy.get('low_confidence_threshold', '(unset)')} "
                f"preflight_optional_verifiers={policy.get('preflight_optional_verifiers', False)}"
            )

    pose = config.get("pose", {})
    if pose:
        print("")
        print("Pose:")
        enabled = bool(pose.get("enabled", True))
        provider = pose.get("provider", "(unset)")
        model_path = str(pose.get("model_path", ""))
        exists = _path_exists(model_path)
        status = "ready" if enabled and exists else "disabled" if not enabled else "missing_path"
        print(
            f"- enabled={enabled} provider={provider} "
            f"model_path={model_path or '(unset)'} path_exists={exists} status={status}"
        )

    tracking = config.get("tracking", {})
    if tracking:
        print("")
        print("Tracking:")
        print(f"- current_source={tracking.get('current_source', '(unset)')}")
        planned_tools = dict(tracking.get("planned_tools", {}))
        for explicit_name in ("yolo", "xmem"):
            if explicit_name in tracking:
                planned_tools[explicit_name] = tracking[explicit_name]
        for tool_name, tool_cfg in planned_tools.items():
            enabled = bool(tool_cfg.get("enabled", False))
            path_key = "model_path" if tool_name == "yolo" else "checkpoint_path"
            configured_path = str(tool_cfg.get(path_key, ""))
            exists = _path_exists(configured_path)
            if tool_name == "xmem":
                import_status = _xmem_import_available()
                status = (
                    "ready"
                    if enabled and exists and import_status
                    else "disabled"
                    if not enabled
                    else "missing_xmem_package"
                    if not import_status
                    else "missing_path"
                )
                print(
                    f"- {tool_name}: enabled={enabled} {path_key}={configured_path or '(unset)'} "
                    f"package_available={import_status} status={status}"
                )
            else:
                status = "ready" if enabled and exists else "disabled" if not enabled else "missing_path"
                print(
                    f"- {tool_name}: enabled={enabled} {path_key}={configured_path or '(unset)'} "
                    f"path_exists={exists} status={status}"
                )


if __name__ == "__main__":
    main()
