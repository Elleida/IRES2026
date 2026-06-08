# LocateAnything — FastAPI Server

REST API server for **[nvidia/LocateAnything-3B](https://huggingface.co/nvidia/LocateAnything-3B)**, a vision-language model that performs fast, high-quality visual grounding and object detection via Parallel Box Decoding (PBD).

Supported tasks: open-set object detection · phrase grounding · scene text detection · document layout analysis · GUI element grounding · pointing.

---

## Files

| File | Description |
|------|-------------|
| `locate_anything_server.py` | FastAPI server — loads the model and exposes REST endpoints |
| `locate_anything_client.py` | Example client — calls every endpoint and saves annotated images |
| `requirements_locate_anything.txt` | Python dependencies |

---

## Requirements

- Python 3.10+
- CUDA-capable GPU (recommended — 3B parameter model in BF16)
- ~8 GB GPU VRAM (A100 / H100 / L40 / RTX 4090)

---

## Installation

### 1. Install PyTorch for your CUDA version

See [pytorch.org/get-started](https://pytorch.org/get-started/locally/). Example for CUDA 12.1:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 2. Install remaining dependencies

```bash
pip install -r requirements_locate_anything.txt
```

---

## Running the server

```bash
python locate_anything_server.py
```

The server downloads `nvidia/LocateAnything-3B` on first run (≈ 8 GB) and then listens on `http://0.0.0.0:8100`.

### Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_ID` | `nvidia/LocateAnything-3B` | HuggingFace model ID |
| `DEVICE` | `cuda` (or `cpu` if no GPU) | Inference device |
| `HOST` | `0.0.0.0` | Bind address |
| `PORT` | `8100` | Bind port |
| `GPU_IDLE_TIMEOUT` | `240` | Seconds of inactivity before the model is unloaded from GPU |

Example — run on CPU with a different model:

```bash
MODEL_ID=nvidia/LocateAnything-3B DEVICE=cpu PORT=9000 python locate_anything_server.py
```

---

## GPU idle-unload

To avoid occupying GPU VRAM when the server is not in use, the model is automatically offloaded from the GPU after `GPU_IDLE_TIMEOUT` seconds (default **4 minutes**) of inactivity. The next incoming request reloads it transparently from the local HuggingFace cache — no re-download required.

```
Startup  →  model loaded on GPU
   ⋮
[no requests for 4 min]  →  model unloaded, VRAM freed
   ⋮
[new request arrives]  →  model reloaded automatically  →  response returned
```

To change the timeout:

```bash
GPU_IDLE_TIMEOUT=120 python locate_anything_server.py   # 2 minutes
GPU_IDLE_TIMEOUT=0   python locate_anything_server.py   # disable (never unload)
```

The `/health` endpoint reports the current idle time and timeout:

```json
{
  "status": "ok",
  "model": "nvidia/LocateAnything-3B",
  "device": "cuda",
  "model_loaded": true,
  "idle_seconds": 47.3,
  "gpu_idle_timeout": 240
}
```

---

## API Endpoints

Interactive docs are available at `http://localhost:8100/docs` once the server is running.

### `GET /health`

Check that the server is up and the model is loaded.

```bash
curl http://localhost:8100/health
```

```json
{"status": "ok", "model": "nvidia/LocateAnything-3B", "device": "cuda", "model_loaded": true}
```

---

### Common request fields

All `POST` endpoints share these fields:

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `image_b64` | `string` | **required** | Base64-encoded PNG or JPEG |
| `generation_mode` | `string` | `"hybrid"` | `"fast"` · `"slow"` · `"hybrid"` |
| `max_new_tokens` | `int` | `2048` | Max tokens to generate (1–8192) |
| `temperature` | `float` | `0.7` | Sampling temperature (0–2) |

### Common response fields

```json
{
  "answer": "<raw model text output>",
  "boxes": [{"x1": 42.0, "y1": 10.5, "x2": 320.0, "y2": 280.3}],
  "points": [{"x": 181.0, "y": 145.2}],
  "image_width": 640,
  "image_height": 480
}
```

Coordinates are in **pixel space** (derived from the model's normalised [0, 1000] integers).

---

### `POST /detect` — Object Detection

Detect all instances of the specified categories.

```bash
curl -X POST http://localhost:8100/detect \
  -H "Content-Type: application/json" \
  -d '{
    "image_b64": "<base64>",
    "categories": ["person", "car", "bicycle"]
  }'
```

---

### `POST /ground/multi` — Phrase Grounding (multiple)

Locate all instances matching a free-form phrase.

```bash
curl -X POST http://localhost:8100/ground/multi \
  -H "Content-Type: application/json" \
  -d '{"image_b64": "<base64>", "phrase": "people wearing red shirts"}'
```

---

### `POST /ground/single` — Phrase Grounding (single)

Locate a single best-matching instance.

```bash
curl -X POST http://localhost:8100/ground/single \
  -H "Content-Type: application/json" \
  -d '{"image_b64": "<base64>", "phrase": "the dog on the left"}'
```

---

### `POST /detect/text` — Scene Text Detection

Detect all text regions in the image.

```bash
curl -X POST http://localhost:8100/detect/text \
  -H "Content-Type: application/json" \
  -d '{"image_b64": "<base64>"}'
```

---

### `POST /ground/text` — Text Grounding

Locate the bounding box of a specific text string.

```bash
curl -X POST http://localhost:8100/ground/text \
  -H "Content-Type: application/json" \
  -d '{"image_b64": "<base64>", "phrase": "Hello World"}'
```

---

### `POST /ground/gui` — GUI Element Grounding

Locate a GUI element by description. Use `output_type` `"box"` (default) or `"point"`.

```bash
curl -X POST http://localhost:8100/ground/gui \
  -H "Content-Type: application/json" \
  -d '{"image_b64": "<base64>", "phrase": "the search button", "output_type": "point"}'
```

---

### `POST /point` — Pointing

Return the centre point of the described object.

```bash
curl -X POST http://localhost:8100/point \
  -H "Content-Type: application/json" \
  -d '{"image_b64": "<base64>", "phrase": "the traffic light"}'
```

---

### `POST /predict` — Custom Prompt

Send any prompt directly to the model.

```bash
curl -X POST http://localhost:8100/predict \
  -H "Content-Type: application/json" \
  -d '{"image_b64": "<base64>", "prompt": "Locate all the instances that matches the following description: cat</c>dog."}'
```

---

## Example client

Run all demos against a synthetic test image (no real image needed):

```bash
python locate_anything_client.py
```

Run against a real image:

```bash
python locate_anything_client.py --image path/to/photo.jpg
```

Point to a remote server and save results elsewhere:

```bash
python locate_anything_client.py \
  --image photo.jpg \
  --server http://192.168.1.10:8100 \
  --output-dir ./results
```

Annotated PNG files are saved for each task and a `results_summary.json` is written to the output directory.

---

## Generation modes

| Mode | Strategy | Speed | Best for |
|------|----------|-------|----------|
| `fast` | Parallel box decoding (MTP) only | Fastest | Simple / uncluttered scenes |
| `slow` | Pure auto-regressive decoding | Slowest | Maximum robustness |
| `hybrid` *(default)* | MTP → falls back to AR on ambiguous boxes | Balanced | General use |

---

## License

The model is released under the [NVIDIA License](https://huggingface.co/nvidia/LocateAnything-3B/blob/main/LICENSE) for **non-commercial research use only**.  
Commercial use is not permitted except by NVIDIA and its affiliates.

- Language model backbone: [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) — Qwen Research License  
- Vision encoder: [MoonViT-SO-400M](https://huggingface.co/moonshotai/MoonViT-SO-400M) — MIT License

---

## References

- Wang et al., *LocateAnything: Fast and High-Quality Vision-Language Grounding with Parallel Box Decoding*, NVIDIA Tech Report 2026. [arXiv:2605.27365](https://arxiv.org/abs/2605.27365)
- Project page: [research.nvidia.com/labs/lpr/locate-anything](https://research.nvidia.com/labs/lpr/locate-anything/)
- HuggingFace model: [nvidia/LocateAnything-3B](https://huggingface.co/nvidia/LocateAnything-3B)
- Live demo: [huggingface.co/spaces/nvidia/LocateAnything](https://huggingface.co/spaces/nvidia/LocateAnything)
