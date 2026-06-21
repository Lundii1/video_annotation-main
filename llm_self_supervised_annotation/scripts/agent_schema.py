"""Schema helpers for AI-assisted annotation predictions."""

from __future__ import annotations

from typing import Any

VALID_ACTION_IDS = {*range(1, 21), 99}
NEUTRAL_ACTION_ID = 8


def format_label_list(mapping: dict[str, str]) -> str:
    return "\n".join(f"- {key}: {value}" for key, value in mapping.items())


def valid_export_action(action: int) -> bool:
    return action in VALID_ACTION_IDS and action != NEUTRAL_ACTION_ID


def as_int(value: Any, fallback: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return fallback


def as_float(value: Any, fallback: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def clamp_int(value: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, value))


def normalize_agent_prediction(
    parsed: dict[str, Any],
    *,
    candidate_id: str,
    start_frame: int,
    end_frame: int,
) -> dict[str, Any]:
    """Normalize one agent JSON object into the common prediction shape."""
    annotations: list[dict[str, Any]] = []
    for raw_ann in parsed.get("annotations", []):
        if not isinstance(raw_ann, dict):
            continue
        person = as_int(raw_ann.get("person"), -1)
        action = as_int(raw_ann.get("action"), -1)
        outcome = as_int(raw_ann.get("outcome"), -1)
        posture = as_int(raw_ann.get("posture"), -1)
        confidence = max(0.0, min(1.0, as_float(raw_ann.get("confidence"), 0.0)))

        if person not in (0, 1):
            continue
        if not valid_export_action(action):
            continue
        if not (0 <= outcome <= 5):
            continue
        if not (0 <= posture <= 5):
            continue

        ann_start = clamp_int(as_int(raw_ann.get("start_frame"), start_frame), start_frame, end_frame)
        ann_end = clamp_int(as_int(raw_ann.get("end_frame"), end_frame), start_frame, end_frame)
        if ann_end < ann_start:
            ann_start, ann_end = ann_end, ann_start

        cleaned = {
            "person": person,
            "action": action,
            "outcome": outcome,
            "posture": posture,
            "start_frame": ann_start,
            "end_frame": ann_end,
            "confidence": confidence,
            "reasoning": str(raw_ann.get("reasoning", "")),
        }
        annotations.append(cleaned)

    return {
        "candidate_id": candidate_id,
        "candidate_start_frame": start_frame,
        "candidate_end_frame": end_frame,
        "annotations": sorted(
            annotations,
            key=lambda ann: (ann["start_frame"], ann["person"], ann["action"]),
        ),
        "no_action_reason": str(parsed.get("no_action_reason", "")),
        "warnings": [
            str(warning)
            for warning in parsed.get("warnings", [])
            if isinstance(warning, (str, int, float))
        ],
    }


def _temporal_iou(ann_a: dict[str, Any], ann_b: dict[str, Any]) -> float:
    start_a = as_int(ann_a.get("start_frame"), 0)
    end_a = as_int(ann_a.get("end_frame"), start_a)
    start_b = as_int(ann_b.get("start_frame"), 0)
    end_b = as_int(ann_b.get("end_frame"), start_b)
    inter_start = max(start_a, start_b)
    inter_end = min(end_a, end_b)
    intersection = max(0, inter_end - inter_start + 1)
    len_a = max(1, end_a - start_a + 1)
    len_b = max(1, end_b - start_b + 1)
    union = len_a + len_b - intersection
    return intersection / union if union > 0 else 0.0


def consensus_without_master(
    *,
    candidate_id: str,
    start_frame: int,
    end_frame: int,
    agent_predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Deterministic fallback consensus when the master agent is skipped.

    Prefer labels that multiple agents agree on. If there is no agreement, keep
    only high-confidence single-agent labels.
    """
    grouped: dict[tuple[int, int, int, int], list[list[dict[str, Any]]]] = {}
    for prediction in agent_predictions:
        for ann in prediction.get("annotations", []):
            key = (
                as_int(ann.get("person"), -1),
                as_int(ann.get("action"), -1),
                as_int(ann.get("outcome"), -1),
                as_int(ann.get("posture"), -1),
            )
            clusters = grouped.setdefault(key, [])
            for cluster in clusters:
                if any(_temporal_iou(ann, existing) >= 0.5 for existing in cluster):
                    cluster.append(ann)
                    break
            else:
                clusters.append([ann])

    final_annotations: list[dict[str, Any]] = []
    for (person, action, outcome, posture), clusters in grouped.items():
        if person not in (0, 1) or not valid_export_action(action):
            continue
        for anns in clusters:
            avg_conf = sum(as_float(ann.get("confidence"), 0.0) for ann in anns) / len(anns)
            if len(anns) < 2 and avg_conf < 0.80:
                continue
            starts = [as_int(ann.get("start_frame"), start_frame) for ann in anns]
            ends = [as_int(ann.get("end_frame"), end_frame) for ann in anns]
            final_annotations.append({
                "person": person,
                "action": action,
                "outcome": outcome,
                "posture": posture,
                "start_frame": clamp_int(round(sum(starts) / len(starts)), start_frame, end_frame),
                "end_frame": clamp_int(round(sum(ends) / len(ends)), start_frame, end_frame),
                "confidence": round(avg_conf, 3),
                "reasoning": f"Deterministic consensus from {len(anns)} overlapping agent prediction(s).",
            })

    normalized = normalize_agent_prediction(
        {"annotations": final_annotations},
        candidate_id=candidate_id,
        start_frame=start_frame,
        end_frame=end_frame,
    )
    normalized["consensus_notes"] = "Master agent skipped; deterministic consensus used."
    return normalized
