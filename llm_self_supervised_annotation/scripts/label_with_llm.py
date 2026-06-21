#!/usr/bin/env python3
"""label_with_llm.py — Send evidence batches to an LLM and collect structured predictions.

Architecture:
    LLMProvider (ABC)
      ├── DeepSeekProvider  — OpenAI-compatible chat completions via httpx
      └── LongCatProvider   — stub (not yet implemented)

Workflow:
    1. Load provider config, labels, prompt template, and pilot_videos list.
    2. For each video, iterate over evidence batch files.
    3. Build prompt, call LLM, parse / repair JSON, validate predictions.
    4. Flag low-confidence or contradictory predictions for escalation.
    5. Persist raw responses (.jsonl) and final predictions (.json).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = PROJECT_ROOT / "configs"
PROMPTS_DIR = PROJECT_ROOT / "prompts"
DATA_DIR = PROJECT_ROOT / "data"
SIDECARS_DIR = DATA_DIR / "sidecars"

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# LLM Provider abstraction
# ---------------------------------------------------------------------------

class LLMProvider(ABC):
    """Abstract base class for LLM chat-completion providers."""

    @abstractmethod
    def complete(self, messages: list[dict]) -> str:
        """Send *messages* (OpenAI chat format) and return the assistant text."""
        ...


class DeepSeekProvider(LLMProvider):
    """OpenAI-compatible provider using httpx (synchronous).

    Parameters
    ----------
    base_url : str
        API base URL (e.g. ``https://api.deepseek.com/v1``).
    api_key : str
        Bearer token.
    model : str
        Model name.
    max_tokens : int
        Maximum tokens in the completion.
    temperature : float
        Sampling temperature.
    """

    _MAX_RETRIES = 3
    _BACKOFF_SCHEDULE = [2, 4, 8]  # seconds
    _TIMEOUT = 60.0

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        max_tokens: int = 4096,
        temperature: float = 0.1,
        response_format: dict | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.response_format = response_format

    def complete(self, messages: list[dict]) -> str:
        """Call the chat completions endpoint with retries on transient errors."""
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        if self.response_format:
            payload["response_format"] = self.response_format

        last_exc: Exception | None = None
        for attempt in range(self._MAX_RETRIES):
            try:
                resp = httpx.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=self._TIMEOUT,
                    verify=False,
                )
                if resp.status_code in (429, 500, 503):
                    wait = self._BACKOFF_SCHEDULE[min(attempt, len(self._BACKOFF_SCHEDULE) - 1)]
                    logger.warning(
                        "Retryable HTTP %s from %s – waiting %ss (attempt %d/%d)",
                        resp.status_code,
                        url,
                        wait,
                        attempt + 1,
                        self._MAX_RETRIES,
                    )
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                data = resp.json()
                return data["choices"][0]["message"]["content"]
            except (httpx.TimeoutException, httpx.HTTPStatusError) as exc:
                last_exc = exc
                wait = self._BACKOFF_SCHEDULE[min(attempt, len(self._BACKOFF_SCHEDULE) - 1)]
                logger.warning(
                    "Request error: %s – retrying in %ss (attempt %d/%d)",
                    exc,
                    wait,
                    attempt + 1,
                    self._MAX_RETRIES,
                )
                time.sleep(wait)

        raise RuntimeError(
            f"DeepSeekProvider: all {self._MAX_RETRIES} retries exhausted"
        ) from last_exc


class LongCatProvider(DeepSeekProvider):
    """LongCat provider using the OpenAI-compatible chat completions interface."""
    pass


def create_provider(config: dict) -> LLMProvider:
    """Instantiate the correct :class:`LLMProvider` from a config section.

    Parameters
    ----------
    config : dict
        Must contain at least ``provider``, ``base_url``, ``api_key``, ``model``.
    """
    name = config.get("provider", "").lower()
    api_key = config.get("api_key")
    api_key_env = config.get("api_key_env")
    if not api_key and api_key_env:
        api_key = os.environ.get(api_key_env)
    if not api_key:
        raise ValueError(
            f"Missing API key for provider '{name}'. "
            "Set api_key or api_key_env in the provider config."
        )
    response_format = config.get("response_format")
    if config.get("json_mode") and response_format is None:
        response_format = {"type": "json_object"}
    if name == "deepseek":
        return DeepSeekProvider(
            base_url=config["base_url"],
            api_key=api_key,
            model=config["model"],
            max_tokens=config.get("max_tokens", 4096),
            temperature=config.get("temperature", 0.1),
            response_format=response_format,
        )
    if name == "longcat":
        return LongCatProvider(
            base_url=config["base_url"],
            api_key=api_key,
            model=config["model"],
            max_tokens=config.get("max_tokens", 4096),
            temperature=config.get("temperature", 0.1),
            response_format=response_format,
        )
    raise ValueError(f"Unknown provider '{name}'. Supported: deepseek, longcat")


# ---------------------------------------------------------------------------
# Helpers – prompt building
# ---------------------------------------------------------------------------

def _format_label_list(mapping: dict[str, str]) -> str:
    """Return a markdown-style list like ``- 1: Jab``."""
    return "\n".join(f"- {k}: {v}" for k, v in mapping.items())


def build_prompts(
    labels: dict,
    template_path: Path,
) -> tuple[str, str]:
    """Read the labeling template and return *(system_prompt, user_template)*.

    Replaces ``{{ACTIONS_LIST}}``, ``{{OUTCOMES_LIST}}``, ``{{POSTURES_LIST}}``.
    Splits at ``## User Prompt Template``.
    """
    raw = template_path.read_text(encoding="utf-8")

    raw = raw.replace("{{ACTIONS_LIST}}", _format_label_list(labels["actions"]))
    raw = raw.replace("{{OUTCOMES_LIST}}", _format_label_list(labels["outcomes"]))
    raw = raw.replace("{{POSTURES_LIST}}", _format_label_list(labels["postures"]))

    marker = "## User Prompt Template"
    if marker not in raw:
        raise ValueError(f"Prompt template is missing the '{marker}' marker")

    parts = raw.split(marker, maxsplit=1)
    system_prompt = parts[0].strip()
    user_template = parts[1].strip()
    return system_prompt, user_template


def build_user_message(
    user_template: str,
    *,
    batch_size: int,
    video_name: str,
    fps: float,
    total_frames: int,
    duration_sec: float,
    evidence_packets_json: str,
) -> str:
    """Fill in the user-prompt placeholders."""
    msg = user_template
    msg = msg.replace("{{BATCH_SIZE}}", str(batch_size))
    msg = msg.replace("{{VIDEO_NAME}}", video_name)
    msg = msg.replace("{{FPS}}", str(fps))
    msg = msg.replace("{{TOTAL_FRAMES}}", str(total_frames))
    msg = msg.replace("{{DURATION_SEC}}", str(duration_sec))
    msg = msg.replace("{{EVIDENCE_PACKETS_JSON}}", evidence_packets_json)
    return msg


# ---------------------------------------------------------------------------
# Helpers – JSON parsing, repair, validation
# ---------------------------------------------------------------------------

def _coerce_candidate_list(data: Any) -> list[dict] | None:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("candidates", "predictions", "results", "observations"):
            value = data.get(key)
            if isinstance(value, list):
                return value
    return None


def _try_parse_json_array(text: str) -> list[dict] | None:
    """Attempt to parse *text* as JSON and coerce to a candidate list."""
    try:
        data = json.loads(text)
        return _coerce_candidate_list(data)
    except (json.JSONDecodeError, TypeError):
        pass
    return None


def _try_regex_extract(text: str) -> list[dict] | None:
    """Attempt to extract a JSON array with a regex."""
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match:
        return _try_parse_json_array(match.group(0))
    return None


def _build_repair_prompt(raw_output: str) -> list[dict]:
    """Build a chat prompt from the json_repair.md template."""
    repair_path = PROMPTS_DIR / "json_repair.md"
    raw = repair_path.read_text(encoding="utf-8")

    marker = "## User Prompt Template"
    parts = raw.split(marker, maxsplit=1)
    system_prompt = parts[0].strip()
    user_prompt = parts[1].strip().replace("{{RAW_LLM_OUTPUT}}", raw_output)

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def parse_llm_response(
    raw: str,
    provider: LLMProvider,
    *,
    dry_run: bool = False,
) -> tuple[list[dict] | None, bool]:
    """Parse the LLM response, repairing if needed.

    Returns
    -------
    (parsed_list_or_None, parsed_ok)
    """
    # Attempt 1 – direct parse
    result = _try_parse_json_array(raw)
    if result is not None:
        return result, True

    # Attempt 2 – regex extraction
    result = _try_regex_extract(raw)
    if result is not None:
        return result, True

    # Attempt 3 – JSON repair via LLM
    if not dry_run:
        logger.info("Direct parse failed – attempting JSON repair via LLM")
        repair_messages = _build_repair_prompt(raw)
        try:
            repaired = provider.complete(repair_messages)
            result = _try_parse_json_array(repaired)
            if result is not None:
                return result, True
            result = _try_regex_extract(repaired)
            if result is not None:
                return result, True
        except Exception:
            logger.exception("JSON repair LLM call failed")

    logger.error("All JSON parsing attempts failed")
    return None, False


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def validate_prediction(annotation: dict) -> bool:
    """Validate a single annotation dict; clamp confidence in place.

    Returns ``True`` if valid.
    """
    try:
        action = int(annotation.get("action", -1))
        outcome = int(annotation.get("outcome", -1))
        posture = int(annotation.get("posture", -1))
        person = int(annotation.get("person", -1))
        confidence = float(annotation.get("confidence", -1))
    except (ValueError, TypeError):
        return False

    if action not in {*range(1, 21), 99}:
        return False
    if not (0 <= outcome <= 5):
        return False
    if not (0 <= posture <= 5):
        return False
    if person not in (0, 1):
        return False

    # Clamp confidence into [0, 1]
    annotation["confidence"] = _clamp(confidence, 0.0, 1.0)
    return True


def needs_escalation(annotations: list[dict]) -> bool:
    """Return ``True`` if any annotation should be escalated.

    Criteria:
      - confidence < 0.40
      - contradictory: same candidate has the same person with different
        action interpretations.
    """
    for ann in annotations:
        if ann.get("confidence", 1.0) < 0.40:
            return True

    # Check for contradictions: same person appearing more than once
    persons_seen: dict[int, int] = {}
    for ann in annotations:
        p = ann.get("person")
        a = ann.get("action")
        if p in persons_seen and persons_seen[p] != a:
            return True
        if p is not None:
            persons_seen[p] = a  # type: ignore[assignment]

    return False


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def process_video(
    video_cfg: dict,
    *,
    system_prompt: str,
    user_template: str,
    default_provider: LLMProvider,
    escalation_provider: LLMProvider | None,
    dry_run: bool,
) -> None:
    """Run the labelling pipeline for a single video."""
    video_name: str = video_cfg["video_name"]
    fps: float = video_cfg["fps"]
    total_frames: int = video_cfg["total_frames"]
    duration_sec: float = video_cfg["duration_sec"]

    logger.info("=== Processing video: %s ===", video_name)

    # Discover evidence batches
    batch_files = sorted(SIDECARS_DIR.glob(f"{video_name}_evidence_batch_*.json"))
    if not batch_files:
        logger.warning("No evidence batches found for '%s' – skipping", video_name)
        return

    response_log_path = SIDECARS_DIR / f"{video_name}_llm_responses.jsonl"
    all_predictions: list[dict] = []
    escalation_queue: list[dict] = []

    for batch_idx, batch_file in enumerate(batch_files):
        logger.info("  Batch %d: %s", batch_idx, batch_file.name)
        batch_data = json.loads(batch_file.read_text(encoding="utf-8"))
        if not isinstance(batch_data, list):
            batch_data = [batch_data]

        evidence_json = json.dumps(batch_data, indent=2)

        user_msg = build_user_message(
            user_template,
            batch_size=len(batch_data),
            video_name=video_name,
            fps=fps,
            total_frames=total_frames,
            duration_sec=duration_sec,
            evidence_packets_json=evidence_json,
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ]

        if dry_run:
            logger.info("  [DRY-RUN] System prompt length: %d chars", len(system_prompt))
            logger.info("  [DRY-RUN] User message length: %d chars", len(user_msg))
            # Log a stub response
            _append_jsonl(response_log_path, {
                "batch_index": batch_idx,
                "raw_response": "[dry-run: no API call]",
                "parsed_ok": False,
                "timestamp": _utcnow_iso(),
            })
            continue

        # Call LLM
        try:
            raw_response = default_provider.complete(messages)
        except Exception:
            logger.exception("  LLM call failed for batch %d", batch_idx)
            _append_jsonl(response_log_path, {
                "batch_index": batch_idx,
                "raw_response": None,
                "parsed_ok": False,
                "timestamp": _utcnow_iso(),
            })
            continue

        # Parse
        parsed, parsed_ok = parse_llm_response(
            raw_response, default_provider, dry_run=dry_run
        )

        # Log raw response
        _append_jsonl(response_log_path, {
            "batch_index": batch_idx,
            "raw_response": raw_response,
            "parsed_ok": parsed_ok,
            "timestamp": _utcnow_iso(),
        })

        if parsed is None:
            logger.error("  Batch %d: parse_error", batch_idx)
            continue

        # Validate each prediction
        for candidate in parsed:
            annotations = candidate.get("annotations", [])
            valid_annotations = [a for a in annotations if validate_prediction(a)]
            if not valid_annotations:
                continue

            candidate["annotations"] = valid_annotations

            # Escalation check
            if needs_escalation(valid_annotations):
                escalation_queue.append(candidate)
            else:
                all_predictions.append(candidate)

    # ---- Escalation pass ----
    if escalation_queue and escalation_provider and not dry_run:
        logger.info("  Escalating %d candidates", len(escalation_queue))
        for cand in escalation_queue:
            cand_json = json.dumps([cand], indent=2)
            user_msg = build_user_message(
                user_template,
                batch_size=1,
                video_name=video_name,
                fps=fps,
                total_frames=total_frames,
                duration_sec=duration_sec,
                evidence_packets_json=cand_json,
            )
            esc_messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg},
            ]
            try:
                esc_raw = escalation_provider.complete(esc_messages)
                esc_parsed, esc_ok = parse_llm_response(
                    esc_raw, escalation_provider, dry_run=False
                )
                if esc_ok and esc_parsed:
                    for esc_cand in esc_parsed:
                        anns = [a for a in esc_cand.get("annotations", []) if validate_prediction(a)]
                        if anns:
                            esc_cand["annotations"] = anns
                            all_predictions.append(esc_cand)
                else:
                    # Keep original despite escalation failure
                    all_predictions.append(cand)
            except Exception:
                logger.exception("  Escalation call failed for candidate %s", cand.get("candidate_id"))
                all_predictions.append(cand)
    else:
        # No escalation provider or dry-run – keep originals
        all_predictions.extend(escalation_queue)

    # ---- Save predictions ----
    predictions_path = SIDECARS_DIR / f"{video_name}_predictions.json"
    predictions_path.write_text(
        json.dumps(all_predictions, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info(
        "  Saved %d predictions → %s", len(all_predictions), predictions_path
    )


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _append_jsonl(path: Path, record: dict) -> None:
    """Append a single JSON line to *path*."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Send evidence batches to an LLM and collect boxing-action predictions.",
    )
    parser.add_argument(
        "--provider-config",
        type=Path,
        default=CONFIGS_DIR / "provider.json",
        help="Path to the provider config JSON (default: configs/provider.json)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print prompts without calling the API.",
    )
    parser.add_argument(
        "--legacy-bbox-baseline",
        action="store_true",
        help=(
            "Explicitly run the old bbox-only baseline. Its *_predictions.json "
            "outputs are ignored by export_annotation_json.py."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    args = parse_args(argv)
    if not args.legacy_bbox_baseline:
        logger.error(
            "label_with_llm.py is a legacy bbox-only baseline and is disabled by default. "
            "Use describe_frame_sheets.py -> fusion_label_with_llm.py -> "
            "export_annotation_json.py for app annotations. To run this baseline "
            "for research only, pass --legacy-bbox-baseline."
        )
        sys.exit(2)

    # 1. Provider config
    provider_config_path: Path = args.provider_config
    if not provider_config_path.exists():
        logger.error(
            "Provider config not found at '%s'. "
            "Copy configs/provider.example.json to configs/provider.json and fill in your API keys.",
            provider_config_path,
        )
        sys.exit(1)

    provider_cfg = json.loads(provider_config_path.read_text(encoding="utf-8"))
    default_provider = create_provider(provider_cfg["default"])

    escalation_provider: LLMProvider | None = None
    if "escalation" in provider_cfg:
        try:
            escalation_provider = create_provider(provider_cfg["escalation"])
        except Exception:
            logger.warning("Could not create escalation provider – skipping escalation")

    # 2. Labels
    labels_path = CONFIGS_DIR / "labels.json"
    labels = json.loads(labels_path.read_text(encoding="utf-8"))

    # 3. Prompt template
    template_path = PROMPTS_DIR / "candidate_labeling.md"
    system_prompt, user_template = build_prompts(labels, template_path)

    # 4. Pilot videos
    pilot_path = CONFIGS_DIR / "pilot_videos.json"
    pilot_videos: list[dict] = json.loads(pilot_path.read_text(encoding="utf-8"))
    if not pilot_videos:
        logger.warning("pilot_videos.json is empty – nothing to process")
        return

    # 5. Process each video
    for video_cfg in pilot_videos:
        process_video(
            video_cfg,
            system_prompt=system_prompt,
            user_template=user_template,
            default_provider=default_provider,
            escalation_provider=escalation_provider,
            dry_run=args.dry_run,
        )

    logger.info("Done.")


if __name__ == "__main__":
    main()
