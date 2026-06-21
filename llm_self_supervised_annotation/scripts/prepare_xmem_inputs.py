#!/usr/bin/env python3
"""Prepare XMem generic-data inputs from existing videos and bbox tracks.

XMem's generic inference expects:

    input_root/
      JPEGImages/{video_name}/00000.jpg ...
      Annotations/{video_name}/00000.png ...

The annotation mask can be sparse. This script creates one coarse first-mask
annotation from the current P0/P1 boxes so an external XMem run can propagate
masks through the video. The propagated masks can then be imported by
``run_tracking_layer.py --source xmem``.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = PROJECT_ROOT / "configs"
SIDECARS_DIR = PROJECT_ROOT / "data" / "sidecars"

logger = logging.getLogger(__name__)


def _resolve_project_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def _load_agent_config(path: Path | None) -> dict[str, Any]:
    config_path = path or (CONFIGS_DIR / "agent_pipeline.json")
    if not config_path.exists():
        config_path = CONFIGS_DIR / "agent_pipeline.example.json"
    return json.loads(config_path.read_text(encoding="utf-8"))


def _xmem_config(agent_config: dict[str, Any]) -> dict[str, Any]:
    return dict(agent_config.get("tracking", {}).get("xmem", {}))


def _ffmpeg_executable() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _extract_frames_ffmpeg(video_path: Path, out_dir: Path, fps: float | None) -> None:
    ffmpeg = _ffmpeg_executable()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg or imageio-ffmpeg is required for XMem frame extraction.")
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(out_dir / "%05d.jpg")
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video_path),
    ]
    if fps and fps > 0:
        cmd.extend(["-vf", f"fps={fps}"])
    cmd.extend(["-q:v", "2", pattern])
    subprocess.run(cmd, check=True, timeout=1800)


def _first_usable_track_row(tracks: pd.DataFrame) -> pd.Series:
    required = ["p0_x1", "p0_y1", "p0_x2", "p0_y2", "p1_x1", "p1_y1", "p1_x2", "p1_y2"]
    usable = tracks.dropna(subset=required)
    if usable.empty:
        raise RuntimeError("Could not find a frame with both P0/P1 boxes for XMem seed mask.")
    return usable.iloc[0]


def _draw_seed_mask(
    *,
    row: pd.Series,
    width: int,
    height: int,
    object_labels: dict[str, int],
) -> Image.Image:
    mask = np.zeros((height, width), dtype=np.uint8)
    for person_id in (0, 1):
        label = int(object_labels.get(str(person_id), person_id + 1))
        x1 = max(0, min(width - 1, int(round(float(row[f"p{person_id}_x1"])))))
        y1 = max(0, min(height - 1, int(round(float(row[f"p{person_id}_y1"])))))
        x2 = max(0, min(width, int(round(float(row[f"p{person_id}_x2"])))))
        y2 = max(0, min(height, int(round(float(row[f"p{person_id}_y2"])))))
        if x2 <= x1 or y2 <= y1:
            continue
        mask[y1:y2, x1:x2] = label
    return Image.fromarray(mask, mode="P")


def _write_xmem_command(
    *,
    xmem_cfg: dict[str, Any],
    input_root: Path,
    output_root: Path,
    command_path: Path,
) -> None:
    repo_path = str(xmem_cfg.get("repo_path", "")).strip()
    checkpoint_path = str(xmem_cfg.get("checkpoint_path", "")).strip()
    model_arg = f" --model \"{checkpoint_path}\"" if checkpoint_path else ""
    command = (
        "python eval.py"
        f"{model_arg}"
        f" --generic_path \"{input_root}\""
        " --dataset G"
        f" --output \"{output_root}\""
    )
    if repo_path:
        command = f"cd /d \"{repo_path}\" && {command}"
    command_path.write_text(command + "\n", encoding="utf-8")


def process_video(
    entry: dict[str, Any],
    *,
    xmem_cfg: dict[str, Any],
    force: bool,
    extract_fps: float | None,
) -> None:
    video_name = str(entry["video_name"])
    video_path = _resolve_project_path(str(entry["video_path"]))
    tracks_path = SIDECARS_DIR / f"{video_name}_tracks.parquet"
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not tracks_path.exists():
        raise FileNotFoundError(f"Tracking parquet not found: {tracks_path}")

    input_root = _resolve_project_path(str(xmem_cfg.get("input_root", "data/xmem_inputs")))
    output_root = _resolve_project_path(str(xmem_cfg.get("output_root", "data/xmem_outputs")))
    jpeg_dir = input_root / "JPEGImages" / video_name
    ann_dir = input_root / "Annotations" / video_name
    if force and jpeg_dir.exists():
        shutil.rmtree(jpeg_dir)
    if force and ann_dir.exists():
        shutil.rmtree(ann_dir)

    if not any(jpeg_dir.glob("*.jpg")):
        logger.info("Extracting frames for %s to %s", video_name, jpeg_dir)
        _extract_frames_ffmpeg(video_path, jpeg_dir, extract_fps)
    else:
        logger.info("Reusing existing XMem frames for %s", video_name)

    tracks = pd.read_parquet(tracks_path)
    row = _first_usable_track_row(tracks)
    seed_frame = int(row["frame"])
    width = int(entry["width"])
    height = int(entry["height"])
    object_labels = {
        str(k): int(v)
        for k, v in dict(xmem_cfg.get("object_labels", {"0": 1, "1": 2})).items()
    }
    ann_dir.mkdir(parents=True, exist_ok=True)
    # ffmpeg's %05d starts at 1 by default, so use seed_frame + 1 for matching
    # extracted image names when full-rate extraction is used.
    mask_name = f"{seed_frame + 1:05d}.png"
    mask_path = ann_dir / mask_name
    seed_mask = _draw_seed_mask(row=row, width=width, height=height, object_labels=object_labels)
    seed_mask.save(mask_path)

    manifest = {
        "video_name": video_name,
        "input_root": str(input_root.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "jpeg_dir": str(jpeg_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "annotation_dir": str(ann_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "seed_frame": seed_frame,
        "seed_mask": str(mask_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "output_root": str(output_root.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "object_labels": object_labels,
    }
    manifest_path = SIDECARS_DIR / f"{video_name}_xmem_input_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_xmem_command(
        xmem_cfg=xmem_cfg,
        input_root=input_root,
        output_root=output_root,
        command_path=SIDECARS_DIR / f"{video_name}_xmem_command.txt",
    )
    logger.info("Prepared XMem generic input for %s; seed mask=%s", video_name, mask_path.name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare XMem generic dataset inputs.")
    parser.add_argument("--videos-config", type=Path, default=CONFIGS_DIR / "pilot_videos.json")
    parser.add_argument("--agent-config", type=Path, default=None)
    parser.add_argument("--video-name", type=str, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--extract-fps",
        type=float,
        default=None,
        help="Optional FPS for extracted XMem frames. Defaults to source frame rate.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    if not args.videos_config.exists():
        raise SystemExit(f"Video manifest not found: {args.videos_config}")
    videos: list[dict[str, Any]] = json.loads(args.videos_config.read_text(encoding="utf-8"))
    if args.video_name:
        videos = [video for video in videos if video.get("video_name") == args.video_name]
        if not videos:
            raise SystemExit(f"Video '{args.video_name}' not found in {args.videos_config}")
    xmem_cfg = _xmem_config(_load_agent_config(args.agent_config))
    for entry in videos:
        process_video(entry, xmem_cfg=xmem_cfg, force=args.force, extract_fps=args.extract_fps)
    logger.info("Done.")


if __name__ == "__main__":
    main()
