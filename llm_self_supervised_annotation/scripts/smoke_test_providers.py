#!/usr/bin/env python3
"""Smoke-test configured provider adapters without touching annotations.

By default this script only validates local config and key presence. Add
``--live`` plus one or more ``--agent`` values to make tiny text-only API calls.
Responses are written to a smoke-test sidecar and never to prediction files.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from provider_adapters import (
    GeminiClient,
    OpenAIResponsesClient,
    OpenRouterClient,
    PROJECT_ROOT,
    ProviderAPIError,
    ProviderConfigError,
    api_key_from_env,
    create_provider_client,
    extract_json_object,
    load_dotenv,
)

CONFIGS_DIR = PROJECT_ROOT / "configs"
SIDECARS_DIR = PROJECT_ROOT / "data" / "sidecars"

logger = logging.getLogger(__name__)


def _load_config(path: Path | None) -> dict[str, Any]:
    config_path = path or (CONFIGS_DIR / "agent_pipeline.json")
    if not config_path.exists():
        config_path = CONFIGS_DIR / "agent_pipeline.example.json"
    return json.loads(config_path.read_text(encoding="utf-8"))


def _key_status(provider_cfg: dict[str, Any]) -> dict[str, str]:
    env_names: list[str] = []
    if provider_cfg.get("api_key_env"):
        env_names.append(str(provider_cfg["api_key_env"]))
    if isinstance(provider_cfg.get("api_key_envs"), list):
        env_names.extend(str(name) for name in provider_cfg["api_key_envs"])
    try:
        api_key_from_env(provider_cfg)
        status = "set"
    except ProviderConfigError:
        status = "missing"
    return {env_name: status for env_name in env_names}


def _call_agent(
    *,
    client: OpenRouterClient | GeminiClient | OpenAIResponsesClient,
    agent_cfg: dict[str, Any],
    max_tokens: int,
) -> tuple[str, bool]:
    model = str(agent_cfg["model"])
    prompt = (
        "Return only JSON exactly matching this schema: "
        "{\"ok\": true, \"message\": \"provider smoke test\"}"
    )
    if isinstance(client, OpenRouterClient):
        text = client.chat(
            model=model,
            messages=[
                {"role": "system", "content": "You are a JSON-only smoke-test responder."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
    elif isinstance(client, GeminiClient):
        text = client.generate_content(
            model=model,
            parts=[{"text": prompt}],
            system_prompt="You are a JSON-only smoke-test responder.",
            temperature=0.0,
            max_output_tokens=max_tokens,
            response_mime_type="application/json",
        )
    elif isinstance(client, OpenAIResponsesClient):
        text = client.chat(
            model=model,
            messages=[
                {"role": "system", "content": "You are a JSON-only smoke-test responder."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0 if "temperature" in agent_cfg else None,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
            reasoning_effort=agent_cfg.get("reasoning_effort"),
            text_verbosity=agent_cfg.get("text_verbosity"),
        )
    else:
        raise TypeError(f"Unsupported client type: {type(client)!r}")
    parsed, parsed_ok = extract_json_object(text)
    return text, bool(parsed_ok and isinstance(parsed, dict) and parsed.get("ok") is True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test configured AI providers.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--env", type=Path, default=PROJECT_ROOT / ".env")
    parser.add_argument(
        "--agent",
        action="append",
        default=[],
        help="Agent name to live-test. Can be repeated. Requires --live.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Actually call configured provider APIs. Without this, only local config is checked.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Response token budget for each tiny live smoke call. Gemini can fail JSON-only smoke tests with very small caps.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    loaded = load_dotenv(args.env)
    config = _load_config(args.config)
    providers = config.get("providers", {})
    agents = config.get("agents", {})

    report: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "env_file": str(args.env),
        "env_loaded_keys": sorted(loaded.keys()),
        "providers": {
            name: {
                "provider": provider_cfg.get("provider", name),
                "key_status": _key_status(provider_cfg),
            }
            for name, provider_cfg in providers.items()
        },
        "live": bool(args.live),
        "agent_results": [],
    }

    if not args.live:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return
    if not args.agent:
        raise SystemExit("Use --agent AGENT_NAME with --live to avoid accidental broad API calls.")

    clients: dict[str, OpenRouterClient | GeminiClient | OpenAIResponsesClient] = {}
    for agent_name in args.agent:
        if agent_name not in agents:
            raise SystemExit(f"Unknown agent '{agent_name}'. Available: {', '.join(sorted(agents))}")
        agent_cfg = agents[agent_name]
        provider_name = str(agent_cfg["provider"])
        if provider_name not in clients:
            clients[provider_name] = create_provider_client(provider_name, providers)
        try:
            raw, ok = _call_agent(
                client=clients[provider_name],
                agent_cfg=agent_cfg,
                max_tokens=args.max_tokens,
            )
            result = {
                "agent": agent_name,
                "provider": provider_name,
                "model": agent_cfg.get("model"),
                "ok": ok,
                "response_preview": raw[:300],
            }
            logger.info("%s smoke test ok=%s", agent_name, ok)
        except ProviderAPIError as exc:
            result = {
                "agent": agent_name,
                "provider": provider_name,
                "model": agent_cfg.get("model"),
                "ok": False,
                "status_code": exc.status_code,
                "error": exc.body[:1000],
            }
            logger.warning("%s smoke test failed: %s", agent_name, exc)
        report["agent_results"].append(result)

    SIDECARS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = SIDECARS_DIR / f"provider_smoke_{stamp}.json"
    out_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps({"report_path": str(out_path), "results": report["agent_results"]}, indent=2))


if __name__ == "__main__":
    main()
