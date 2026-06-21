# Self-Supervised LLM Annotation Pipeline

Generate draft boxing action annotations from XML bbox tracks and video frames,
then review them in the existing annotation app.

## AI Agent Provider Plan

The target backend uses provider adapters and agent roles, not hardcoded model
calls scattered through scripts.

Credentials are loaded from local `.env`:

```powershell
GEMINI_API_KEY=...
OPENROUTER_API_KEY=...
QWEN_API_KEY=...
```

The example agent config is:

```text
configs/agent_pipeline.example.json
```

Current agent roles:

| Role | Provider | Model |
| --- | --- | --- |
| master | OpenRouter | openai/gpt-5.5 |
| long_video | Google AI Studio | gemini-3.1-pro-preview |
| cheap_batch_labeler | Google AI Studio | gemini-3.5-flash |
| open_vlm_verifier | OpenRouter | qwen/qwen3-vl-235b-a22b-thinking, optional only |

Tracking config in `configs/agent_pipeline.example.json` currently uses the
existing XML/app boxer bbox tracks as the active source. YOLO's default role is
pose/keypoint extraction inside those P0/P1 boxes. It adds joint cues for body
mechanics; it does not detect, track, replace identities, or write final
annotations.

Validate local config without making API calls:

```powershell
python scripts\check_agent_config.py
python scripts\smoke_test_providers.py
```

Run a tiny live provider check only when you explicitly want to spend a minimal
API call. This writes a `provider_smoke_*.json` sidecar and does not touch
prediction or annotation files:

```powershell
python scripts\smoke_test_providers.py --live --agent cheap_batch_labeler
python scripts\smoke_test_providers.py --live --agent master
```

Run a no-API readiness audit after local changes:

```powershell
python scripts\audit_pipeline_status.py
```

Use strict optional mode when you want missing optional tracking backends to
fail the audit instead of appearing as warnings:

```powershell
python scripts\audit_pipeline_status.py --strict-optional
```

The final export format remains the existing annotation JSON schema. Provider
adapters must produce intermediate predictions that can be converted into:

```text
data/outputs/{video_name}_annotation.json
```

## Main Agent Pipeline

The current modular path is:

```text
XML + video
-> bbox/tracking evidence
-> candidate windows
-> candidate contact sheets + video overview sheet
-> local pose keypoints inside existing P0/P1 boxes
-> bbox + pose evidence packets
-> Gemini 3.1 Pro long-video visual context
-> Gemini 3.5 Flash short-clip label proposals
-> optional Qwen3-VL verifier only for uncertain/disputed cases
-> GPT-5.5 master final decisions
-> app annotation JSON
```

Run the full agent pipeline in this order:

```powershell
python scripts\run_full_pipeline.py
```

For a single video/XML pair without editing `configs/pilot_videos.json`:

```powershell
python scripts\run_full_pipeline.py `
  --video-path "..\xml_and_videos_for_selfsupervising\old_04_March_2023_09_31_09_00_01_20_00_02_50_videos_1.mp4" `
  --xml-path "..\xml_and_videos_for_selfsupervising\old_04_March_2023_09_31_09_00_01_20_00_02_50_videos_1.xml" `
  --dry-run-agents `
  --skip-export
```

Or run the stages manually:

```powershell
python scripts\discover_inputs.py
python scripts\run_tracking_layer.py
python scripts\validate_tracking_outputs.py
python scripts\generate_candidates.py
python scripts\generate_frame_sheets.py --force
python scripts\extract_pose_keypoints.py --force
python scripts\build_evidence_packets.py
python scripts\run_agent_pipeline.py
python scripts\export_annotation_json.py
python scripts\validate_annotation_outputs.py
```

To test one video at a time:

```powershell
$video = "old_04_march_2023_09_31_09_00_01_20_00_02_50_videos_1"

python scripts\run_tracking_layer.py --video-name $video
python scripts\validate_tracking_outputs.py --video-name $video
python scripts\generate_candidates.py --video-name $video
python scripts\generate_frame_sheets.py --video-name $video --force
python scripts\extract_pose_keypoints.py --video-name $video --force
python scripts\build_evidence_packets.py --video-name $video
python scripts\run_agent_pipeline.py --video-name $video
python scripts\export_annotation_json.py --video-name $video
python scripts\validate_annotation_outputs.py --video-name $video
```

Use `--dry-run --limit 1` on `run_agent_pipeline.py` to validate local wiring
without API calls:

```powershell
python scripts\run_agent_pipeline.py --video-name $video --limit 1 --dry-run
```

Limited live agent runs write `{video_name}_agent_predictions_partial.json` by
default, so they cannot poison the canonical full-video
`{video_name}_agent_predictions.json` used by export.

Use `run_full_pipeline.py --dry-run-agents` to build all local artifacts and
exercise the full command chain without spending model tokens:

```powershell
python scripts\run_full_pipeline.py --video-name $video --skip-discover --dry-run-agents --skip-export
```

Frame-sheet bbox outlines default to a thin 1 px stroke so they do not obscure
the fighters in zoom crops. Override this only when the boxes are too hard to
see:

```powershell
python scripts\generate_frame_sheets.py --video-name $video --force --bbox-width 2
python scripts\run_full_pipeline.py --video-name $video --skip-discover --bbox-width 2
```

## Legacy Qwen Experimental Path

The previous experimental path can still create app-compatible annotation JSON:

```text
XML + video
-> coarse bbox candidate windows
-> visual contact sheets
-> Qwen direct vision labels
-> app annotation JSON
```

The exporter defaults to the GPT-master agent sidecar. Direct Qwen sidecars are
legacy research outputs and must be selected explicitly:

```powershell
python scripts\export_annotation_json.py --source qwen --video-name $video
```

Normal exports should omit `--source` or use `--source agent`:

```powershell
python scripts\export_annotation_json.py --video-name $video
```

The bbox scripts still exist because the Qwen prompt uses bbox-derived motion
features as supporting evidence. They are not allowed to produce final app
annotations by themselves.

## Inputs

All XML/video inputs are read from:

```text
xml_and_videos_for_selfsupervising/
```

The pilot is configured for 5 videos through:

```text
configs/pilot_videos.json
```

## Setup

```powershell
cd "D:\Machines virtueles\video_annotation-main\llm_self_supervised_annotation"
pip install -r requirements.txt

$env:GEMINI_API_KEY="..."
$env:OPENROUTER_API_KEY="..."
$env:QWEN_API_KEY="..."
```

Do not store API keys in config files. Put local secrets in `.env`, which is
ignored by git.

YOLO pose/keypoint backend:

```powershell
pip install ultralytics
```

Pose extraction uses existing P0/P1 boxes and expects local weights at:

```text
data/models/yolov8n-pose.pt
```

It writes raw keypoints and compact per-candidate pose summaries. Use
`run_full_pipeline.py --skip-pose` only for debugging bbox-only behavior.

Optional YOLO detector/tracker fallback is disabled in the corrected default
flow. Do not enable `tracking.yolo.enabled` unless the XML/app boxer boxes are
missing and you explicitly want a fallback detector experiment.

```powershell
python scripts\check_agent_config.py
```

If Python cannot verify your local TLS certificates, prefer setting a CA bundle
path instead of disabling verification:

```powershell
$env:SSL_CERT_FILE="C:\path\to\company-or-certifi-ca-bundle.pem"
```

`configs/agent_pipeline.example.json` also supports `ca_bundle_env`,
`ca_bundle_path`, `verify_ssl`, and `max_retries`. Keep `verify_ssl: true`
unless you are doing temporary local debugging.

## Qwen Models

The default model list is:

```text
qwen3.5-omni-plus
qwen3.5-omni-plus-2026-03-15
qwen3-omni-flash-realtime
```

The batch labeler calls DashScope's OpenAI-compatible `chat/completions`
endpoint with image data URLs and streamed text output. If a model returns HTTP
403, the script tries the next configured model. If all configured models fail,
the run stops.

Note: Qwen's realtime models are documented as WebSocket models. They remain in
the configured fallback list because requested, but the normal batch script uses
the OpenAI-compatible chat endpoint.

## Generated Artifacts

```text
data/frames/{video_name}/{candidate_id}_sheet.jpg
data/frames/{video_name}/{video_name}_overview.jpg
data/sidecars/{video_name}_tracks.parquet
data/sidecars/{video_name}_tracking_source.json
data/sidecars/{video_name}_candidates.json
data/sidecars/{video_name}_pose_keypoints.parquet
data/sidecars/{video_name}_pose_summary.json
data/sidecars/{video_name}_evidence_batch_*.json
data/sidecars/{video_name}_video_overview.json
data/sidecars/{video_name}_agent_long_video_context.json
data/sidecars/{video_name}_agent_predictions.json
data/sidecars/{video_name}_agent_errors.json
data/outputs/{video_name}_annotation.json
```

`data/outputs/*_annotation.json` is the only file intended for import into the
annotation app.

## Export Validation

The annotation app extracts/caches frames at its preference FPS, which defaults
to 10 fps. The exporter therefore writes app-frame indices by default:

```text
source FPS/source frames -> min(source FPS, 10)/app frames
```

For example, a 60 fps, 90 second source video exports as `fps: 10` and
`frames: 900`, while `originalFrames` records the source frame count. Override
this only if the app is launched with a different extraction FPS:

```powershell
python scripts\export_annotation_json.py --video-name $video --output-fps 30
python scripts\validate_annotation_outputs.py --video-name $video --app-fps 30
```

`validate_annotation_outputs.py` checks that exported files match the app JSON
contract: version `0.1`, required video metadata, integer frame ranges, valid
person/action/outcome/posture IDs, no exported Neutral rows, non-empty segment
lists, and frame counts that match the app timeline. `run_full_pipeline.py`
runs this validation automatically after export.

`validate_tracking_outputs.py` checks the tracking parquet contract before
candidate generation: expected row count, contiguous frame indices, required
P0/P1 bbox and derived feature columns, valid bbox ordering, valid IoU range,
tracking provenance metadata, and non-null contact flags. Low raw detector
coverage is reported as a warning because sparse YOLO smoke runs are
interpolated into dense tracks.

`audit_pipeline_status.py` is the top-level no-API audit. It checks labels,
provider key presence, configured agent models, pilot inputs, tracking outputs,
candidate/frame/evidence coverage, parsed agent sidecars, app-compatible
exports, YOLO pose readiness, disabled detector fallback status, and XMem
availability.

## How The Code Works

`discover_inputs.py` scans `xml_and_videos_for_selfsupervising/`, probes video
metadata, and writes the 5-video pilot config.

`run_tracking_layer.py` writes the standard
`data/sidecars/{video_name}_tracks.parquet` contract. The default backend is
the existing XML/app bbox parser, and those P0/P1 boxes remain authoritative.
The optional YOLO detector backend exists only as an explicit fallback
experiment for missing XML boxes. XMem is disabled and is not part of the
default pipeline.

`parse_bbox_tracks.py` remains the XML bbox implementation used by the tracking
layer.

`generate_candidates.py` turns bbox motion, acceleration, distance, overlap, and
near-contact signals into fewer coarse candidate windows. These are proposals,
not labels.

`build_evidence_packets.py` writes compact bbox evidence for each candidate.

`generate_frame_sheets.py` samples 8-12 frames per candidate and writes contact
sheet JPEGs with timestamps, frame numbers, and P0/P1 boxes. It also writes one
video-level overview sheet so the long-video Gemini agent has visual context
before short-window labeling starts.

`extract_pose_keypoints.py` reads the sampled frame list plus the existing bbox
tracks, crops around P0/P1, runs a local YOLO-pose model inside each crop, and
writes both raw keypoints and compact pose summaries. It does not alter person
identity or produce final app labels.

`build_evidence_packets.py` writes compact bbox plus pose evidence for each
candidate.

`run_agent_pipeline.py` first asks Gemini 3.1 Pro for video-level context using
the overview sheet when available, then sends each contact sheet plus compact
bbox/pose evidence to Gemini 3.5 Flash for short-window label proposals. Qwen3-VL
is called only when the configured uncertainty policy is triggered. GPT-5.5 then
reviews all evidence and writes final structured app-label predictions. If every
provider call fails or returns unparseable output, it writes
`{video_name}_agent_errors.json` and removes stale agent predictions instead of
exporting a complete-looking empty annotation set.

`run_full_pipeline.py` is the one-command backend entry point. It orchestrates
input discovery, XML track parsing, candidate generation, evidence packets,
frame/overview sheets, agent labeling, final export, and export validation
while leaving each stage as an independently testable script.

`export_annotation_json.py` converts model predictions into app JSON. By default
it reads only the canonical GPT-master agent sidecar. Use `--source qwen`
explicitly for old direct-Qwen experiments. It suppresses Neutral (`action: 8`),
filters labels below the default confidence threshold of 0.50, merges nearby
same-person/same-label segments, applies temporal NMS, converts source-frame
predictions into the annotation app's default 10 fps frame timeline, and writes
`data/outputs/{video_name}_annotation.json`.

## Human Review

1. Open the annotation app in `video_annotation-main/`.
2. Load a video from `xml_and_videos_for_selfsupervising/`.
3. Import `data/outputs/{video_name}_annotation.json`.
4. Correct the draft annotations.
5. Save the corrected file to `data/reviews/{video_name}_annotation.json`.

## Evaluation

```powershell
python scripts\evaluate_review.py
```

`evaluate_review.py` rejects byte-identical draft/review files unless explicitly
allowed with `--allow-identical-review`.

Pilot pass targets:

| Metric | Threshold |
| --- | --- |
| Usable draft segments | >= 70% |
| Invalid schema | 0% |
| Person mixup rate | < 10% |
| Export density | < 15 segments per minute unless action-dense |

## Legacy Research Utilities

`label_frame_sheets_with_openai.py`, `label_with_llm.py`,
`describe_frame_sheets.py`, `fusion_label_with_llm.py`,
`prompts/openai_vision_labeling.md`, `prompts/candidate_labeling.md`, and
`prompts/fusion_labeling.md` are retained only as research/baseline utilities.
They are not part of the supported export path and their outputs are ignored by
`export_annotation_json.py`. The legacy CLI scripts require explicit legacy
flags before they will run.
