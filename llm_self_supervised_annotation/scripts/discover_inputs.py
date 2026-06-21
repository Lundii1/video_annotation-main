#!/usr/bin/env python3
"""discover_inputs.py – Scan input directory and build pilot_videos.json.

Globs ``*.mp4`` from the input directory, runs ``ffprobe`` on each to extract
video metadata, pairs each video with its same-stem ``.xml`` annotation file,
and writes the manifest to ``configs/pilot_videos.json``.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Path anchors
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR: Path = PROJECT_ROOT.parent / "xml_and_videos_for_selfsupervising"
OUTPUT_CONFIG: Path = PROJECT_ROOT / "configs" / "pilot_videos.json"

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _slug_from_filename(filename: str) -> str:
    """Derive a short, filesystem-safe slug from a video filename.

    Strips the extension, lowercases, collapses non-alphanumeric runs to ``_``,
    and trims leading/trailing underscores.

    >>> _slug_from_filename("new_01_April_2023_10_28_18_00_01_08_00_01_49_videos_1.mp4")
    'new_01_april_2023_10_28_18_00_01_08_00_01_49_videos_1'
    """
    stem = Path(filename).stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")
    return slug


def _parse_frame_rate(r_frame_rate: str) -> float:
    """Convert an ffprobe ``r_frame_rate`` fraction string to a float.

    Parameters
    ----------
    r_frame_rate:
        A string like ``"30000/1001"`` or ``"25/1"``.

    Returns
    -------
    float
        The evaluated frame rate.  Returns ``0.0`` on parse failure.
    """
    try:
        num, den = r_frame_rate.split("/")
        return float(num) / float(den)
    except (ValueError, ZeroDivisionError):
        try:
            return float(r_frame_rate)
        except ValueError:
            return 0.0


def _probe_video(video_path: Path) -> dict[str, Any] | None:
    """Run ``ffprobe`` and return a dict of extracted metadata.

    Returns ``None`` when ffprobe is missing or fails.

    Keys returned
    -------------
    fps : float
    total_frames : int
    width : int
    height : int
    duration_sec : float
    """
    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-print_format", "json",
        "-show_streams",
        "-show_format",
        str(video_path),
    ]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
    except FileNotFoundError:
        logger.warning(
            "ffprobe not found on PATH – install FFmpeg to enable "
            "automatic video probing."
        )
        return None
    except subprocess.CalledProcessError as exc:
        logger.warning("ffprobe failed for %s: %s", video_path.name, exc.stderr)
        return None
    except subprocess.TimeoutExpired:
        logger.warning("ffprobe timed out for %s", video_path.name)
        return None

    try:
        probe: dict[str, Any] = json.loads(result.stdout)
    except json.JSONDecodeError:
        logger.warning("Could not parse ffprobe JSON output for %s", video_path.name)
        return None

    # Find the first video stream
    video_stream: dict[str, Any] | None = None
    for stream in probe.get("streams", []):
        if stream.get("codec_type") == "video":
            video_stream = stream
            break

    if video_stream is None:
        logger.warning("No video stream found in %s", video_path.name)
        return None

    fps = _parse_frame_rate(video_stream.get("r_frame_rate", "0/1"))
    width = int(video_stream.get("width", 0))
    height = int(video_stream.get("height", 0))

    # nb_frames may be absent in some containers; fall back to format duration * fps
    nb_frames_raw = video_stream.get("nb_frames")
    duration_raw = (
        video_stream.get("duration")
        or probe.get("format", {}).get("duration")
    )
    duration_sec = float(duration_raw) if duration_raw else 0.0

    if nb_frames_raw and nb_frames_raw != "N/A":
        total_frames = int(nb_frames_raw)
    elif duration_sec > 0 and fps > 0:
        total_frames = int(round(duration_sec * fps))
        logger.info(
            "nb_frames unavailable for %s – estimated %d from duration × fps",
            video_path.name,
            total_frames,
        )
    else:
        total_frames = 0

    return {
        "fps": round(fps, 4),
        "total_frames": total_frames,
        "width": width,
        "height": height,
        "duration_sec": round(duration_sec, 4),
    }


# ---------------------------------------------------------------------------
# Main logic
# ---------------------------------------------------------------------------

def _estimate_from_xml(xml_path: Path) -> dict[str, Any]:
    """Estimate video metadata from its corresponding XML file as a fallback."""
    import xml.etree.ElementTree as ET
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        keyframes = root.findall("keyframe")
        keys = []
        for kf in keyframes:
            k = kf.get("key")
            if k is not None:
                keys.append(int(k))
        max_frame = max(keys) if keys else 0
        total_frames = max_frame + 1
        fps = 60.0
        return {
            "fps": fps,
            "total_frames": total_frames,
            "width": 1920,
            "height": 1080,
            "duration_sec": round(total_frames / fps, 4),
        }
    except Exception as e:
        logger.warning("Failed to parse XML for metadata fallback for %s: %s", xml_path.name, e)
        return {
            "fps": 60.0,
            "total_frames": 2460,
            "width": 1920,
            "height": 1080,
            "duration_sec": 41.0,
        }


def discover(input_dir: Path) -> list[dict[str, Any]]:
    """Scan *input_dir* for ``*.mp4`` videos and build a manifest list.

    Parameters
    ----------
    input_dir:
        Directory containing ``.mp4`` and matching ``.xml`` files.

    Returns
    -------
    list[dict[str, Any]]
        One dict per successfully-probed video, ready for JSON serialisation.
    """
    videos = sorted(input_dir.glob("*.mp4"))
    if not videos:
        logger.warning("No .mp4 files found in %s", input_dir)
        return []

    logger.info("Found %d .mp4 file(s) in %s", len(videos), input_dir)

    entries: list[dict[str, Any]] = []
    for vpath in videos:
        xml_path = vpath.with_suffix(".xml")
        if not xml_path.exists():
            logger.warning("No matching XML for %s – skipping", vpath.name)
            continue

        meta = _probe_video(vpath)
        if meta is None:
            logger.info("ffprobe failed or missing for %s – using XML-based estimation fallback", vpath.name)
            meta = _estimate_from_xml(xml_path)

        # Build paths relative to PROJECT_ROOT using "../" prefix so they
        # resolve correctly from inside the llm_self_supervised_annotation tree.
        try:
            rel_video = vpath.resolve().relative_to(PROJECT_ROOT.resolve())
        except ValueError:
            # Input dir is outside PROJECT_ROOT – use ../ prefix
            rel_video = Path("..") / vpath.relative_to(PROJECT_ROOT.parent.resolve())

        try:
            rel_xml = xml_path.resolve().relative_to(PROJECT_ROOT.resolve())
        except ValueError:
            rel_xml = Path("..") / xml_path.relative_to(PROJECT_ROOT.parent.resolve())

        entry: dict[str, Any] = {
            "video_path": str(rel_video).replace("\\", "/"),
            "xml_path": str(rel_xml).replace("\\", "/"),
            "video_name": _slug_from_filename(vpath.name),
            "fps": meta["fps"],
            "total_frames": meta["total_frames"],
            "duration_sec": meta["duration_sec"],
            "width": meta["width"],
            "height": meta["height"],
        }
        entries.append(entry)
        logger.debug("  ✓ %s  (%dx%d, %.1f fps, %d frames)",
                      vpath.name, meta["width"], meta["height"],
                      meta["fps"], meta["total_frames"])


    return entries


def main() -> None:
    """CLI entry-point."""
    parser = argparse.ArgumentParser(
        description="Discover input videos and build configs/pilot_videos.json",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=(
            "Directory containing .mp4 and .xml files. "
            f"Default: {DEFAULT_INPUT_DIR}"
        ),
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable DEBUG-level logging.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    input_dir: Path = args.input_dir.resolve()
    if not input_dir.is_dir():
        logger.error("Input directory does not exist: %s", input_dir)
        sys.exit(1)

    entries = discover(input_dir)

    # Ensure output directory exists
    OUTPUT_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_CONFIG.write_text(
        json.dumps(entries, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    logger.info(
        "Wrote %d video(s) to %s",
        len(entries),
        OUTPUT_CONFIG.relative_to(PROJECT_ROOT),
    )


if __name__ == "__main__":
    main()
