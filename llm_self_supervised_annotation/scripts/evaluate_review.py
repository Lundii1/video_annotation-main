#!/usr/bin/env python3
"""evaluate_review.py — Compare LLM annotations against human-reviewed corrections.

Uses temporal IoU with the Hungarian algorithm (``scipy.optimize.linear_sum_assignment``)
to match LLM segments to review segments, then computes:
    - Accept rate
    - Per-attribute accuracy (action, outcome, posture)
    - Person mixup rate
    - False-positive rate
    - Average boundary correction
    - Boundary success rate
    - Pilot pass/fail judgement
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = DATA_DIR / "outputs"
REVIEWS_DIR = DATA_DIR / "reviews"
SIDECARS_DIR = DATA_DIR / "sidecars"

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Temporal IoU
# ---------------------------------------------------------------------------

def temporal_iou(seg_a: dict, seg_b: dict) -> float:
    """Compute frame-level Intersection-over-Union for two segments.

    Each segment must have ``start`` and ``end`` keys (inclusive frame indices).
    """
    start_a, end_a = seg_a["start"], seg_a["end"]
    start_b, end_b = seg_b["start"], seg_b["end"]

    inter_start = max(start_a, start_b)
    inter_end = min(end_a, end_b)
    intersection = max(0, inter_end - inter_start + 1)

    len_a = end_a - start_a + 1
    len_b = end_b - start_b + 1
    union = len_a + len_b - intersection

    if union <= 0:
        return 0.0
    return intersection / union


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

_IOU_THRESHOLD = 0.1
PUNCH_ACTION_IDS = {1, 2, 3, 4, 5, 6, 7, 99}
EXACT_PUNCH_ACTION_IDS = {1, 2, 3, 4, 5, 6, 7}


def match_segments(
    llm_segs: list[dict],
    review_segs: list[dict],
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Match LLM segments to review segments using the Hungarian algorithm.

    Returns
    -------
    matched : list of (llm_idx, review_idx) pairs
    unmatched_llm : list of llm indices with no match
    unmatched_review : list of review indices with no match
    """
    n_llm = len(llm_segs)
    n_rev = len(review_segs)

    if n_llm == 0 or n_rev == 0:
        return [], list(range(n_llm)), list(range(n_rev))

    # Cost matrix: 1 - IoU  (lower cost = better match)
    cost = np.ones((n_llm, n_rev), dtype=np.float64)
    for i, ls in enumerate(llm_segs):
        for j, rs in enumerate(review_segs):
            cost[i, j] = 1.0 - temporal_iou(ls, rs)

    row_ind, col_ind = linear_sum_assignment(cost)

    matched: list[tuple[int, int]] = []
    matched_llm: set[int] = set()
    matched_rev: set[int] = set()

    for r, c in zip(row_ind, col_ind):
        iou_val = 1.0 - cost[r, c]
        if iou_val >= _IOU_THRESHOLD:
            matched.append((r, c))
            matched_llm.add(r)
            matched_rev.add(c)

    unmatched_llm = [i for i in range(n_llm) if i not in matched_llm]
    unmatched_review = [j for j in range(n_rev) if j not in matched_rev]

    return matched, unmatched_llm, unmatched_review


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    llm_segs: list[dict],
    review_segs: list[dict],
    matched: list[tuple[int, int]],
    unmatched_llm: list[int],
) -> dict:
    """Compute all evaluation metrics for one video."""
    total_matched = len(matched)
    total_llm = len(llm_segs)
    total_llm_punches = sum(1 for seg in llm_segs if seg.get("action") in PUNCH_ACTION_IDS)
    total_review_punches = sum(1 for seg in review_segs if seg.get("action") in PUNCH_ACTION_IDS)
    uncertain_punch_count = sum(1 for seg in llm_segs if seg.get("action") == 99)
    uncertain_punch_ratio = uncertain_punch_count / total_llm_punches if total_llm_punches else 0.0

    if total_matched == 0:
        return {
            "total_llm_segments": total_llm,
            "total_review_segments": len(review_segs),
            "total_matched": 0,
            "accept_rate": 0.0,
            "action_accuracy": 0.0,
            "outcome_accuracy": 0.0,
            "posture_accuracy": 0.0,
            "person_mixup_rate": 0.0,
            "false_positive_rate": 1.0 if total_llm > 0 else 0.0,
            "avg_boundary_correction": 0.0,
            "boundary_success_rate": 0.0,
            "pilot_usable_rate": 0.0,
            "pilot_pass": False,
            "total_llm_punches": total_llm_punches,
            "total_review_punches": total_review_punches,
            "punch_precision": 0.0,
            "punch_recall": 0.0,
            "exact_punch_subtype_accuracy_excluding_99": 0.0,
            "exact_punch_subtype_evaluated": 0,
            "uncertain_punch_count": uncertain_punch_count,
            "uncertain_punch_ratio": round(uncertain_punch_ratio, 4),
        }

    accept = 0
    action_correct = 0
    outcome_correct = 0
    posture_correct = 0
    person_mismatch = 0
    boundary_deltas: list[int] = []
    boundary_success = 0
    punch_true_positive = 0
    exact_subtype_correct = 0
    exact_subtype_evaluated = 0

    for li, ri in matched:
        ls = llm_segs[li]
        rs = review_segs[ri]

        a_match = ls["action"] == rs["action"]
        o_match = ls["outcome"] == rs["outcome"]
        p_match = ls["posture"] == rs["posture"]
        per_match = ls["person"] == rs["person"]

        if a_match:
            action_correct += 1
        if o_match:
            outcome_correct += 1
        if p_match:
            posture_correct += 1
        if not per_match:
            person_mismatch += 1
        if a_match and o_match and p_match and per_match:
            accept += 1

        delta_start = abs(ls["start"] - rs["start"])
        delta_end = abs(ls["end"] - rs["end"])
        boundary_deltas.append(delta_start + delta_end)

        iou_val = temporal_iou(ls, rs)
        if (delta_start <= 5 and delta_end <= 5) or iou_val >= 0.5:
            boundary_success += 1

        llm_is_punch = ls["action"] in PUNCH_ACTION_IDS
        review_is_punch = rs["action"] in PUNCH_ACTION_IDS
        if llm_is_punch and review_is_punch and per_match:
            punch_true_positive += 1
            if ls["action"] in EXACT_PUNCH_ACTION_IDS and rs["action"] in EXACT_PUNCH_ACTION_IDS:
                exact_subtype_evaluated += 1
                if ls["action"] == rs["action"]:
                    exact_subtype_correct += 1

    accept_rate = accept / total_matched
    action_accuracy = action_correct / total_matched
    outcome_accuracy = outcome_correct / total_matched
    posture_accuracy = posture_correct / total_matched
    person_mixup_rate = person_mismatch / total_matched
    false_positive_rate = len(unmatched_llm) / total_llm if total_llm > 0 else 0.0
    avg_boundary_correction = float(np.mean(boundary_deltas)) if boundary_deltas else 0.0
    bsr = boundary_success / total_matched
    punch_precision = punch_true_positive / total_llm_punches if total_llm_punches else 0.0
    punch_recall = punch_true_positive / total_review_punches if total_review_punches else 0.0
    exact_subtype_accuracy = (
        exact_subtype_correct / exact_subtype_evaluated
        if exact_subtype_evaluated
        else 0.0
    )

    # Pilot usable: matched segments that are either fully accepted OR have
    # successful boundaries.
    usable_count = 0
    for li, ri in matched:
        ls = llm_segs[li]
        rs = review_segs[ri]
        fully_accepted = (
            ls["action"] == rs["action"]
            and ls["outcome"] == rs["outcome"]
            and ls["posture"] == rs["posture"]
            and ls["person"] == rs["person"]
        )
        delta_s = abs(ls["start"] - rs["start"])
        delta_e = abs(ls["end"] - rs["end"])
        iou_val = temporal_iou(ls, rs)
        boundary_ok = (delta_s <= 5 and delta_e <= 5) or iou_val >= 0.5
        if fully_accepted or boundary_ok:
            usable_count += 1

    pilot_usable_rate = usable_count / total_matched

    # Pass conditions
    pilot_pass = (
        pilot_usable_rate >= 0.70
        and person_mixup_rate < 0.10
    )

    return {
        "total_llm_segments": total_llm,
        "total_review_segments": len(review_segs),
        "total_matched": total_matched,
        "accept_rate": round(accept_rate, 4),
        "action_accuracy": round(action_accuracy, 4),
        "outcome_accuracy": round(outcome_accuracy, 4),
        "posture_accuracy": round(posture_accuracy, 4),
        "person_mixup_rate": round(person_mixup_rate, 4),
        "false_positive_rate": round(false_positive_rate, 4),
        "avg_boundary_correction": round(avg_boundary_correction, 2),
        "boundary_success_rate": round(bsr, 4),
        "pilot_usable_rate": round(pilot_usable_rate, 4),
        "pilot_pass": pilot_pass,
        "total_llm_punches": total_llm_punches,
        "total_review_punches": total_review_punches,
        "punch_precision": round(punch_precision, 4),
        "punch_recall": round(punch_recall, 4),
        "exact_punch_subtype_accuracy_excluding_99": round(exact_subtype_accuracy, 4),
        "exact_punch_subtype_evaluated": exact_subtype_evaluated,
        "uncertain_punch_count": uncertain_punch_count,
        "uncertain_punch_ratio": round(uncertain_punch_ratio, 4),
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def print_report(video_name: str, metrics: dict) -> None:
    """Print a formatted metrics table for one video."""
    logger.info("")
    logger.info("╔══════════════════════════════════════════════════════╗")
    logger.info("║  Evaluation Report: %-33s║", video_name)
    logger.info("╠══════════════════════════════════════════════════════╣")
    logger.info("║  LLM segments:            %6d                    ║", metrics["total_llm_segments"])
    logger.info("║  Review segments:          %6d                    ║", metrics["total_review_segments"])
    logger.info("║  Matched pairs:            %6d                    ║", metrics["total_matched"])
    logger.info("╠══════════════════════════════════════════════════════╣")
    logger.info("║  Accept rate:             %6.1f%%                    ║", metrics["accept_rate"] * 100)
    logger.info("║  Action accuracy:         %6.1f%%                    ║", metrics["action_accuracy"] * 100)
    logger.info("║  Outcome accuracy:        %6.1f%%                    ║", metrics["outcome_accuracy"] * 100)
    logger.info("║  Posture accuracy:        %6.1f%%                    ║", metrics["posture_accuracy"] * 100)
    logger.info("║  Person mixup rate:       %6.1f%%                    ║", metrics["person_mixup_rate"] * 100)
    logger.info("║  False-positive rate:     %6.1f%%                    ║", metrics["false_positive_rate"] * 100)
    logger.info("║  Avg boundary correction: %6.1f frames              ║", metrics["avg_boundary_correction"])
    logger.info("║  Boundary success rate:   %6.1f%%                    ║", metrics["boundary_success_rate"] * 100)
    logger.info("║  Punch precision:         %6.1f%%                    ║", metrics["punch_precision"] * 100)
    logger.info("║  Punch recall:            %6.1f%%                    ║", metrics["punch_recall"] * 100)
    logger.info(
        "║  Exact subtype excl 99:   %6.1f%%  n=%-6d           ║",
        metrics["exact_punch_subtype_accuracy_excluding_99"] * 100,
        metrics["exact_punch_subtype_evaluated"],
    )
    logger.info(
        "║  Uncertain Punch 99:      %6d  %6.1f%%             ║",
        metrics["uncertain_punch_count"],
        metrics["uncertain_punch_ratio"] * 100,
    )
    logger.info("╠══════════════════════════════════════════════════════╣")
    logger.info("║  Pilot usable rate:       %6.1f%%                    ║", metrics["pilot_usable_rate"] * 100)
    status = "✓ PASS" if metrics["pilot_pass"] else "✗ FAIL"
    logger.info("║  Pilot status:            %-8s                   ║", status)
    logger.info("╚══════════════════════════════════════════════════════╝")


def print_aggregate(all_metrics: list[dict]) -> None:
    """Print aggregate metrics across all videos."""
    if not all_metrics:
        return

    keys = [
        "accept_rate",
        "action_accuracy",
        "outcome_accuracy",
        "posture_accuracy",
        "person_mixup_rate",
        "false_positive_rate",
        "avg_boundary_correction",
        "boundary_success_rate",
        "pilot_usable_rate",
        "punch_precision",
        "punch_recall",
        "exact_punch_subtype_accuracy_excluding_99",
        "uncertain_punch_ratio",
    ]

    logger.info("")
    logger.info("═══════════════ AGGREGATE ═══════════════")
    for k in keys:
        vals = [m[k] for m in all_metrics]
        avg = sum(vals) / len(vals)
        if k == "avg_boundary_correction":
            logger.info("  %-28s %8.1f frames", k, avg)
        else:
            logger.info("  %-28s %8.1f%%", k, avg * 100)

    any_fail = any(not m["pilot_pass"] for m in all_metrics)
    logger.info("  %-28s %s", "overall_pilot", "✗ FAIL" if any_fail else "✓ PASS")
    logger.info("═════════════════════════════════════════")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def _identical_review_metrics(video_name: str, llm_count: int, review_count: int) -> dict:
    return {
        "total_llm_segments": llm_count,
        "total_review_segments": review_count,
        "total_matched": 0,
        "accept_rate": 0.0,
        "action_accuracy": 0.0,
        "outcome_accuracy": 0.0,
        "posture_accuracy": 0.0,
        "person_mixup_rate": 0.0,
        "false_positive_rate": 1.0 if llm_count else 0.0,
        "avg_boundary_correction": 0.0,
        "boundary_success_rate": 0.0,
        "pilot_usable_rate": 0.0,
        "pilot_pass": False,
        "total_llm_punches": 0,
        "total_review_punches": 0,
        "punch_precision": 0.0,
        "punch_recall": 0.0,
        "exact_punch_subtype_accuracy_excluding_99": 0.0,
        "exact_punch_subtype_evaluated": 0,
        "uncertain_punch_count": 0,
        "uncertain_punch_ratio": 0.0,
        "rejected_identical_review": True,
        "video": video_name,
    }


def evaluate_video(video_cfg: dict, *, allow_identical_review: bool) -> dict | None:
    """Run evaluation for a single video. Returns metrics dict or ``None``."""
    video_name: str = video_cfg["video_name"]

    gen_path = OUTPUTS_DIR / f"{video_name}_annotation.json"
    rev_path = REVIEWS_DIR / f"{video_name}_annotation.json"

    if not gen_path.exists():
        logger.warning("Generated annotation not found for '%s' – skipping", video_name)
        return None

    if not rev_path.exists():
        logger.warning("Review annotation not found for '%s' – skipping", video_name)
        return None

    gen_text = gen_path.read_text(encoding="utf-8")
    rev_text = rev_path.read_text(encoding="utf-8")
    gen_data = json.loads(gen_text)
    rev_data = json.loads(rev_text)

    llm_segs = gen_data.get("annotation", {}).get("skillAnnotationList", [])
    review_segs = rev_data.get("annotation", {}).get("skillAnnotationList", [])

    if gen_text == rev_text and not allow_identical_review:
        logger.error(
            "Review file for '%s' is byte-identical to generated output. "
            "Rejecting evaluation; pass --allow-identical-review only for explicit smoke tests.",
            video_name,
        )
        metrics = _identical_review_metrics(video_name, len(llm_segs), len(review_segs))
        SIDECARS_DIR.mkdir(parents=True, exist_ok=True)
        metrics_path = SIDECARS_DIR / f"{video_name}_eval_metrics.json"
        metrics_path.write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return metrics

    if not llm_segs and not review_segs:
        logger.info("Both annotation lists empty for '%s' – nothing to compare", video_name)
        return None

    matched, unmatched_llm, _unmatched_review = match_segments(llm_segs, review_segs)

    metrics = compute_metrics(llm_segs, review_segs, matched, unmatched_llm)
    metrics["video"] = video_name

    print_report(video_name, metrics)

    # Save metrics sidecar
    SIDECARS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = SIDECARS_DIR / f"{video_name}_eval_metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info("  Metrics saved → %s", metrics_path)

    return metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate LLM-generated annotations against human-reviewed corrections.",
    )
    parser.add_argument(
        "--allow-identical-review",
        action="store_true",
        help="Allow generated and reviewed files to be byte-identical for smoke tests.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    args = parse_args(argv)

    pilot_path = CONFIGS_DIR / "pilot_videos.json"
    if not pilot_path.exists():
        logger.error("pilot_videos.json not found at %s", pilot_path)
        sys.exit(1)

    pilot_videos: list[dict] = json.loads(
        pilot_path.read_text(encoding="utf-8")
    )
    if not pilot_videos:
        logger.warning("pilot_videos.json is empty – nothing to evaluate")
        return

    all_metrics: list[dict] = []
    for video_cfg in pilot_videos:
        result = evaluate_video(video_cfg, allow_identical_review=args.allow_identical_review)
        if result is not None:
            all_metrics.append(result)

    print_aggregate(all_metrics)
    logger.info("Done.")


if __name__ == "__main__":
    main()
