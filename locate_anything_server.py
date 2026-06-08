"""
FastAPI server for nvidia/LocateAnything-3B
Visual grounding and object detection API.

Usage:
    python locate_anything_server.py

Environment variables:
    MODEL_ID   HuggingFace model ID (default: nvidia/LocateAnything-3B)
    DEVICE     'cuda' | 'cpu'          (default: cuda if available, else cpu)
    HOST       bind host               (default: 0.0.0.0)
    PORT       bind port               (default: 8100)
"""

import asyncio
import base64
import io
import logging
import os
import re
import time
from contextlib import asynccontextmanager
from typing import Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, status
from PIL import Image
from pydantic import BaseModel, Field
from transformers import AutoModel, AutoProcessor, AutoTokenizer

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("locate_anything_server")

# ── Configuration ─────────────────────────────────────────────────────────────
MODEL_ID = os.getenv("MODEL_ID", "nvidia/LocateAnything-3B")
DEVICE = os.getenv("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8100"))
# Unload model from GPU after this many seconds of inactivity (default: 4 min)
GPU_IDLE_TIMEOUT = int(os.getenv("GPU_IDLE_TIMEOUT", "240"))

# ── Model worker (singleton) ──────────────────────────────────────────────────
_worker: Optional["LocateAnythingWorker"] = None
_last_used: float = 0.0          # monotonic timestamp of last inference call
_load_lock: asyncio.Lock = asyncio.Lock()
_watcher_task: Optional[asyncio.Task] = None


class LocateAnythingWorker:
    """Loads the model once and serves perception queries."""

    def __init__(self, model_path: str, device: str = "cuda", dtype=torch.bfloat16):
        self.device = device
        self.dtype = dtype
        logger.info("Loading tokenizer/processor from %s …", model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True
        )
        self.processor = AutoProcessor.from_pretrained(
            model_path, trust_remote_code=True
        )
        logger.info("Loading model weights …")
        self.model = AutoModel.from_pretrained(
            model_path,
            torch_dtype=dtype,
            trust_remote_code=True,
        ).to(device).eval()
        logger.info("LocateAnything-3B ready on %s.", device)

    @torch.no_grad()
    def predict(
        self,
        image: Image.Image,
        question: str,
        generation_mode: str = "hybrid",
        max_new_tokens: int = 2048,
        temperature: float = 0.7,
        verbose: bool = False,
    ) -> dict:
        """Run inference and return the raw model answer."""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": question},
                ],
            }
        ]

        text = self.processor.py_apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        images, videos = self.processor.process_vision_info(messages)
        inputs = self.processor(
            text=[text], images=images, videos=videos, return_tensors="pt"
        ).to(self.device)

        pixel_values = inputs["pixel_values"].to(self.dtype)

        response = self.model.generate(
            pixel_values=pixel_values,
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            image_grid_hws=inputs.get("image_grid_hws", None),
            tokenizer=self.tokenizer,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            generation_mode=generation_mode,
            temperature=temperature,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.1,
            verbose=verbose,
        )

        answer = response[0] if isinstance(response, tuple) else response
        return {"answer": answer}

    @staticmethod
    def parse_boxes(answer: str, image_width: int, image_height: int) -> list[dict]:
        """Parse <box><x1><y1><x2><y2></box> tokens → pixel-coordinate dicts.

        Coordinates in model output are normalised integers in [0, 1000].
        """
        boxes = []
        for m in re.finditer(r"<box><(\d+)><(\d+)><(\d+)><(\d+)></box>", answer):
            x1, y1, x2, y2 = (int(g) for g in m.groups())
            boxes.append(
                {
                    "x1": round(x1 / 1000 * image_width, 2),
                    "y1": round(y1 / 1000 * image_height, 2),
                    "x2": round(x2 / 1000 * image_width, 2),
                    "y2": round(y2 / 1000 * image_height, 2),
                }
            )
        return boxes

    @staticmethod
    def parse_points(answer: str, image_width: int, image_height: int) -> list[dict]:
        """Parse <box><x><y></box> tokens → pixel-coordinate dicts."""
        points = []
        for m in re.finditer(r"<box><(\d+)><(\d+)></box>", answer):
            x, y = int(m.group(1)), int(m.group(2))
            points.append(
                {
                    "x": round(x / 1000 * image_width, 2),
                    "y": round(y / 1000 * image_height, 2),
                }
            )
        return points


# ── Pydantic schemas ──────────────────────────────────────────────────────────


class BaseImageRequest(BaseModel):
    """Base request with common inference parameters."""

    image_b64: str = Field(..., description="Base64-encoded image (PNG or JPEG).")
    generation_mode: str = Field(
        "hybrid",
        description="Inference mode: 'fast' (MTP only) | 'slow' (autoregressive) | 'hybrid' (default).",
    )
    max_new_tokens: int = Field(2048, ge=1, le=8192)
    temperature: float = Field(0.7, ge=0.0, le=2.0)


class DetectRequest(BaseImageRequest):
    """Request body for the /detect endpoint."""

    categories: list[str] = Field(
        ..., min_length=1, description="Object categories to detect."
    )


class PhraseRequest(BaseImageRequest):
    """Request body for phrase-grounding and pointing endpoints."""

    phrase: str = Field(..., description="Free-form natural-language phrase.")


class GUIRequest(BaseImageRequest):
    """Request body for the /ground/gui endpoint."""

    phrase: str = Field(..., description="GUI element description.")
    output_type: str = Field("box", description="Output format: 'box' | 'point'.")


class PredictRequest(BaseImageRequest):
    """Request body for the raw /predict endpoint."""

    prompt: str = Field(..., description="Custom prompt sent directly to the model.")


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class PointCoord(BaseModel):
    x: float
    y: float


class PredictionResponse(BaseModel):
    answer: str = Field(..., description="Raw model text output.")
    boxes: list[BoundingBox] = Field(
        default_factory=list,
        description="Parsed bounding boxes in pixel coordinates.",
    )
    points: list[PointCoord] = Field(
        default_factory=list,
        description="Parsed point coordinates in pixels.",
    )
    image_width: int
    image_height: int


# ── Helpers ───────────────────────────────────────────────────────────────────


def decode_image(image_b64: str) -> Image.Image:
    """Decode a base64 string into a PIL Image (RGB)."""
    try:
        image_bytes = base64.b64decode(image_b64)
        return Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid image_b64: {exc}",
        ) from exc


def _unload_worker() -> None:
    """Remove the model from GPU memory and free VRAM."""
    global _worker
    if _worker is not None:
        logger.info(
            "Idle timeout (%ds) reached — unloading model from GPU.",
            GPU_IDLE_TIMEOUT,
        )
        del _worker
        _worker = None
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
            logger.info("GPU memory released.")


async def _load_worker() -> "LocateAnythingWorker":
    """Load (or reload) the model, serialised by a lock so concurrent
    requests don't trigger a double-load."""
    global _worker, _last_used
    async with _load_lock:
        if _worker is None:  # re-check after acquiring the lock
            logger.info("Loading model on %s …", DEVICE)
            dtype = torch.bfloat16 if DEVICE == "cuda" else torch.float32
            loop = asyncio.get_event_loop()
            _worker = await loop.run_in_executor(
                None,
                lambda: LocateAnythingWorker(MODEL_ID, device=DEVICE, dtype=dtype),
            )
        _last_used = time.monotonic()
    return _worker


async def _idle_watcher() -> None:
    """Background task: unload the model after GPU_IDLE_TIMEOUT seconds
    of inactivity. Checks every 30 seconds."""
    while True:
        await asyncio.sleep(30)
        if _worker is not None and _last_used > 0:
            idle = time.monotonic() - _last_used
            if idle >= GPU_IDLE_TIMEOUT:
                async with _load_lock:
                    # Re-check inside the lock to avoid a race with a
                    # request that just touched _last_used.
                    if _worker is not None and (
                        time.monotonic() - _last_used
                    ) >= GPU_IDLE_TIMEOUT:
                        _unload_worker()


async def get_worker() -> "LocateAnythingWorker":
    """Return the active worker, reloading the model if it was unloaded."""
    global _last_used
    if _worker is None:
        return await _load_worker()
    _last_used = time.monotonic()
    return _worker


def build_response(result: dict, image: Image.Image) -> PredictionResponse:
    """Build a structured response with parsed boxes and points."""
    w, h = image.size
    answer = result["answer"]
    return PredictionResponse(
        answer=answer,
        boxes=[
            BoundingBox(**b)
            for b in LocateAnythingWorker.parse_boxes(answer, w, h)
        ],
        points=[
            PointCoord(**p)
            for p in LocateAnythingWorker.parse_points(answer, w, h)
        ],
        image_width=w,
        image_height=h,
    )


# ── Lifespan: load / unload model ─────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _watcher_task
    logger.info("Starting up — device=%s, model=%s", DEVICE, MODEL_ID)
    logger.info("GPU idle timeout: %d seconds.", GPU_IDLE_TIMEOUT)
    await _load_worker()  # eager load at startup
    _watcher_task = asyncio.create_task(_idle_watcher())
    yield
    logger.info("Shutting down …")
    if _watcher_task is not None:
        _watcher_task.cancel()
    _unload_worker()


# ── FastAPI application ───────────────────────────────────────────────────────

app = FastAPI(
    title="LocateAnything API",
    description=(
        "REST API for **nvidia/LocateAnything-3B** — a vision-language model for "
        "fast, high-quality visual grounding and object detection.\n\n"
        "All endpoints accept a base64-encoded image (`image_b64`) and return "
        "the raw model answer together with parsed pixel-coordinate bounding boxes "
        "and / or points."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ── Meta ──────────────────────────────────────────────────────────────────────


@app.get("/health", tags=["Meta"])
async def health():
    """Check server and model status."""
    idle = round(time.monotonic() - _last_used, 1) if _last_used > 0 else None
    return {
        "status": "ok",
        "model": MODEL_ID,
        "device": DEVICE,
        "model_loaded": _worker is not None,
        "idle_seconds": idle,
        "gpu_idle_timeout": GPU_IDLE_TIMEOUT,
    }


# ── Inference endpoints ────────────────────────────────────────────────────────


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
async def predict(req: PredictRequest):
    """Run a **custom prompt** against the model (free-form)."""
    w = await get_worker()
    image = decode_image(req.image_b64)
    try:
        result = w.predict(
            image,
            req.prompt,
            generation_mode=req.generation_mode,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
        )
    except Exception as exc:
        logger.exception("Inference error")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return build_response(result, image)


@app.post("/detect", response_model=PredictionResponse, tags=["Inference"])
async def detect(req: DetectRequest):
    """Detect **all instances** of the specified object categories.

    Supported tasks: open-set object detection, dense multi-object detection,
    document layout analysis.
    """
    w = await get_worker()
    image = decode_image(req.image_b64)
    cats = "</c>".join(req.categories)
    prompt = f"Locate all the instances that matches the following description: {cats}."
    try:
        result = w.predict(
            image,
            prompt,
            generation_mode=req.generation_mode,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
        )
    except Exception as exc:
        logger.exception("Inference error")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return build_response(result, image)


@app.post("/ground/single", response_model=PredictionResponse, tags=["Inference"])
async def ground_single(req: PhraseRequest):
    """Phrase grounding — locate a **single** instance matching the phrase."""
    w = await get_worker()
    image = decode_image(req.image_b64)
    prompt = (
        f"Locate a single instance that matches the following description: {req.phrase}."
    )
    try:
        result = w.predict(
            image,
            prompt,
            generation_mode=req.generation_mode,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
        )
    except Exception as exc:
        logger.exception("Inference error")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return build_response(result, image)


@app.post("/ground/multi", response_model=PredictionResponse, tags=["Inference"])
async def ground_multi(req: PhraseRequest):
    """Phrase grounding — locate **all** instances matching the phrase."""
    w = await get_worker()
    image = decode_image(req.image_b64)
    prompt = (
        f"Locate all the instances that match the following description: {req.phrase}."
    )
    try:
        result = w.predict(
            image,
            prompt,
            generation_mode=req.generation_mode,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
        )
    except Exception as exc:
        logger.exception("Inference error")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return build_response(result, image)


@app.post("/ground/text", response_model=PredictionResponse, tags=["Inference"])
async def ground_text(req: PhraseRequest):
    """Text grounding — locate the bounding box of a specific text string."""
    w = await get_worker()
    image = decode_image(req.image_b64)
    prompt = f"Please locate the text referred as {req.phrase}."
    try:
        result = w.predict(
            image,
            prompt,
            generation_mode=req.generation_mode,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
        )
    except Exception as exc:
        logger.exception("Inference error")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return build_response(result, image)


@app.post("/detect/text", response_model=PredictionResponse, tags=["Inference"])
async def detect_text(req: BaseImageRequest):
    """Scene text detection — detect **all text** in the image."""
    w = await get_worker()
    image = decode_image(req.image_b64)
    prompt = "Detect all the text in box format."
    try:
        result = w.predict(
            image,
            prompt,
            generation_mode=req.generation_mode,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
        )
    except Exception as exc:
        logger.exception("Inference error")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return build_response(result, image)


@app.post("/ground/gui", response_model=PredictionResponse, tags=["Inference"])
async def ground_gui(req: GUIRequest):
    """GUI element grounding — locate a GUI element by description.

    Set `output_type='point'` for a centre-point prediction instead of a box.
    """
    w = await get_worker()
    image = decode_image(req.image_b64)
    if req.output_type == "point":
        prompt = f"Point to: {req.phrase}."
    else:
        prompt = f"Locate the region that matches the following description: {req.phrase}."
    try:
        result = w.predict(
            image,
            prompt,
            generation_mode=req.generation_mode,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
        )
    except Exception as exc:
        logger.exception("Inference error")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return build_response(result, image)


@app.post("/point", response_model=PredictionResponse, tags=["Inference"])
async def point(req: PhraseRequest):
    """Pointing — return the centre point of the described object."""
    w = await get_worker()
    image = decode_image(req.image_b64)
    prompt = f"Point to: {req.phrase}."
    try:
        result = w.predict(
            image,
            prompt,
            generation_mode=req.generation_mode,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
        )
    except Exception as exc:
        logger.exception("Inference error")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return build_response(result, image)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(
        "locate_anything_server:app",
        host=HOST,
        port=PORT,
        reload=False,
    )
