# violence-vision

Cross-accelerator 2-stage edge violence detection reference application for **Rockchip RK3576 / RK3588 (RKNN Lite)**, **NVIDIA Jetson Orin (TensorRT)**, and **CPU (ONNX Runtime)**.

> **Commercial & Safety Notice**:
> 1. This software is **not** a certified security or life-safety product.
> 2. **PoC Weights & Sample Clips Restriction**: Reference training scripts (`tools/prepare_data.py`, `tools/train.py`, `tools/train_clip_classifier.py`) use **Bus Violence** (Zenodo `10.5281/zenodo.7044203`, **CC BY-NC 4.0**), **RWF-2000** (**non-commercial research**), and **Ultralytics YOLO11n** (**AGPL-3.0**). Bundled demo clips (`samples/VIOLENCE_58.mp4`, `samples/NONVIOLENCE_100.mp4`) originate from the Bus Violence CC BY-NC 4.0 dataset. **Do NOT distribute PoC weights or sample clips for commercial use**—replace them with commercially licensed models/data before any commercial deployment.

## Architecture

| Directory | Responsibility |
|---|---|
| `contracts/` | `alert.v1.schema.json` (`violence.alert/1`) + zero-dependency validator `validate_payload.py` |
| `violence_core/` | Multi-person proximity interaction filter, sliding-window debouncer, 1 Hz payload builder, and MQTT publisher (pure Python) |
| `backends/` | Frame sampling (`sources.py`), the shared clip model input (`clip_preprocess.py`), the per-stream pipeline (`pipeline.py`), Stage-1 YOLO detector (`onnx_yolo`, `rknn_yolo`, `trt_yolo`), and Stage-2 clip classifier (`onnx_clip`, `rknn_clip`, `trt_clip`) |
| `ui/` | SenseCraft Web Showcase runner (`server.py` + `manifest.json`) with live overlay and RTSP configuration |
| `sensecraft_showcase/` | Lightweight SenseCraft Web Showcase UI server (`zh` / `en`) |
| `boards/` | Reference board configs and Docker Compose files (`rk3576`, `rk3588`, `orin-nx`) |
| `tools/` | Dataset preparation, Stage-1/Stage-2 training, static ONNX/RKNN export, and headless CLI runner |
| `tests/` | Contract, proximity gate, debouncer, clip preprocessing, MQTT publisher, and RTSP tests |

## Quick Start

### Local Tests (CPU / ONNX)

```bash
uv sync --extra onnx --extra mqtt
uv run pytest -q
python3 contracts/validate_payload.py tests/fixtures/valid_alerts.jsonl
```

### Run Web Showcase with RTSP & MQTT

```bash
RTSP_URL="rtsp://user:pass@192.0.2.50:554/media/video1" \
python3 ui/server.py \
  --board boards/rk3576/config.yaml \
  --mqtt 127.0.0.1 \
  --port 8081
```

- `RTSP_URL` overrides bundled sample clips on startup. Credentials in RTSP URLs are redacted in logs and HTTP API responses.
- You can also enter or clear an `rtsp://` / `rtsps://` URL in the Web UI (`http://<host>:8081/`); when `RTSP_URL` is unset, the saved URL is persisted to `RTSP_STATE_PATH` (default `data/rtsp_source.json`, mode `0600`).
- MQTT broker settings resolve in order: `--mqtt` CLI flag -> `MQTT_HOST` env var -> `mqtt.host` in `config.yaml`. Set `MQTT_HOST=none` to disable MQTT.
- On RK3576 / RK3588, `_resolve_model_path` auto-selects matching `*.rk3576.rknn` or `*.rk3588.rknn` weights based on `/proc/device-tree/compatible` (or `RK_SOC` env override).

## Clip Model Settings

Every clip model has one settings file next to its weights, shared by all formats: `violence_clip_mbv3.json` describes `violence_clip_mbv3.onnx`, `.engine`, `.rk3576.rknn` and `.rk3588.rknn`. Training, RKNN export, evaluation and all three boards read it, so a new model is installed by copying its weights and its `.json`, without code changes. The service checks the file first and does not start when it is missing, broken or asks for something unsupported, or when the model rejects an empty clip of the described size. A wrong `mean` or `std` cannot be detected; compare the sha256 of the file after copying it.

| Key | Meaning |
|---|---|
| `input.frames`, `input.interval_s` | Number of frames in one clip and seconds between them |
| `input.size`, `input.resize` | Input width and height; `stretch` or `letterbox` |
| `input.view` | `full_frame`: the whole picture, as in training |
| `input.mean`, `input.std` | Normalization on the 0-255 scale; baked into RKNN models by `tools/export_model.py --clip-spec` |
| `decision.min_fight_confidence`, `window_size`, `min_hits` | Alarm when `min_hits` of the last `window_size` clips reach the threshold |
| `decision.require_close_interaction` | Optional, `true` or `false`. `true`: the clip model runs only when two people were close to each other in the clip; `false`: it always runs. When left out, `analyzer.require_close_interaction` of the board config applies (default `true`). The log at start names the source |

Model contract: input `(1, frames*3, size, size)` RGB, output logits `[non_fight, fight]`. The same keys in the `analyzer` section of `config.yaml` are ignored; that section keeps the scene settings (`max_dist_pct`, `min_person_confidence`, `require_close_interaction`, `cooldown_s`).

`tests/test_train_deploy_parity.py` checks that training and deployment build identical inputs from the same video.

## Live Video

- RTSP is read by `retail_core.native` from [retail-vision](https://github.com/Seeed-Solution/retail-vision): it always returns the newest frame and reconnects by itself. Frames are sampled every `interval_s` of real time, also while inference is running. `frame_age_ms` in `/api/state` shows how old the displayed result is.
- Without frames for 2 s (`lost`), or with a black or single-color picture (`blank`), detection pauses, a running alarm ends, and the page shows "No video". Detection resumes after a full new clip.

## Evaluation

See [tools/eval](tools/eval): `fetch.py` downloads everyday-scene videos with known licenses, `evaluate.py` runs them and the held-out RWF-2000 clips through the deployed pipeline and reports missed fights, false alarms and time to alarm, plus a table of other thresholds.

- `rwf_clips.csv` and `videos.json` are test data. When training, leave out every clip whose source video (file name without the trailing `_<n>`) appears in `rwf_clips.csv`.

## MQTT Alert Schema (`violence.alert/1`)

Published at `publish_hz` (default `1.0` Hz) to `<topic_prefix>/<device_id>/<stream_id>` (default `vision/violence/<device_id>/<stream_id>`). See [contracts/alert.v1.schema.json](contracts/alert.v1.schema.json) for the full JSON schema.

`video_status` is `ok`, `lost` or `blank`. Unless it is `ok`, `alarm.active: false` means "unknown", not "normal".

## Licensing & Third-Party Notices

- **Application source code**: Apache License 2.0 (see [LICENSE](LICENSE)).
- **Third-party weights, datasets, and sample videos**: Excluded from Apache-2.0 commercial grant; see the Commercial & Safety Notice above. Before commercial release, replace Stage-1 YOLO11n (AGPL-3.0) with an Apache-2.0 person detector (e.g., YOLOX-Nano/Tiny or RT-DETR) and retrain Stage-2 on commercially licensed or self-collected data.
