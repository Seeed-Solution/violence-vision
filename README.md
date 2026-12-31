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
| `backends/` | Single-threaded frame reader (`sources.py`), Stage-1 YOLO detector (`onnx_yolo`, `rknn_yolo`, `trt_yolo`), and Stage-2 8-frame clip classifier (`onnx_clip`, `rknn_clip`, `trt_clip`) |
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

## MQTT Alert Schema (`violence.alert/1`)

Published at `publish_hz` (default `1.0` Hz) to `<topic_prefix>/<device_id>/<stream_id>` (default `vision/violence/<device_id>/<stream_id>`). See [contracts/alert.v1.schema.json](contracts/alert.v1.schema.json) for the full JSON schema.

## Licensing & Third-Party Notices

- **Application source code**: Apache License 2.0 (see [LICENSE](LICENSE)).
- **Third-party weights, datasets, and sample videos**: Excluded from Apache-2.0 commercial grant; see the Commercial & Safety Notice above. Before commercial release, replace Stage-1 YOLO11n (AGPL-3.0) with an Apache-2.0 person detector (e.g., YOLOX-Nano/Tiny or RT-DETR) and retrain Stage-2 on commercially licensed or self-collected data.
