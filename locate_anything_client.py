"""
Example client for the LocateAnything FastAPI server.

Demonstrates every inference endpoint, visualises the results by drawing
bounding boxes / points on the image, and saves annotated output images.

Usage:
    # Against a real image:
    python locate_anything_client.py --image path/to/image.jpg

    # Generate a synthetic test image automatically:
    python locate_anything_client.py

    # Point to a custom server:
    python locate_anything_client.py --image photo.jpg --server http://192.168.1.10:8000

    # Save annotated images to a specific folder:
    python locate_anything_client.py --image photo.jpg --output-dir ./results
"""

import argparse
import base64
import io
import json
import sys
from pathlib import Path
from typing import Union

import requests
from PIL import Image, ImageDraw

# ── Default server URL ────────────────────────────────────────────────────────
DEFAULT_SERVER = "http://signal4.cps.unizar.es:8100"

# ── Colour palette for drawing (cycles if more boxes than colours) ─────────────
BOX_COLOURS = [
    "#FF4444",  # red
    "#44BB44",  # green
    "#4488FF",  # blue
    "#FF8800",  # orange
    "#AA44FF",  # purple
    "#00CCCC",  # cyan
    "#FF44AA",  # pink
]
POINT_COLOUR = "#0055FF"


# ── Encoding helpers ──────────────────────────────────────────────────────────


def encode_image(source: Union[str, Path, Image.Image]) -> str:
    """Return a base64-encoded PNG string from a file path or PIL Image."""
    if isinstance(source, (str, Path)):
        with open(source, "rb") as fh:
            return base64.b64encode(fh.read()).decode("utf-8")
    buf = io.BytesIO()
    source.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ── HTTP helpers ──────────────────────────────────────────────────────────────


def check_health(server: str) -> bool:
    """Return True if the server is up and the model is loaded."""
    try:
        resp = requests.get(f"{server}/health", timeout=10)
        resp.raise_for_status()
        data = resp.json()
        print(f"[health] {data}")
        return data.get("model_loaded", False)
    except requests.RequestException as exc:
        print(f"[health] Could not reach server: {exc}")
        return False


def call(endpoint: str, payload: dict, server: str, timeout: int = 180) -> dict:
    """POST to *endpoint* and return the parsed JSON response."""
    url = f"{server}{endpoint}"
    resp = requests.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


# ── Visualisation ─────────────────────────────────────────────────────────────


def draw_results(image: Image.Image, response: dict) -> Image.Image:
    """Draw bounding boxes (red) and points (blue crosshair) on a copy of *image*."""
    img = image.copy()
    draw = ImageDraw.Draw(img)

    boxes = response.get("boxes", [])
    points = response.get("points", [])

    for idx, box in enumerate(boxes):
        colour = BOX_COLOURS[idx % len(BOX_COLOURS)]
        x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
        draw.rectangle([x1, y1, x2, y2], outline=colour, width=3)
        label = str(idx + 1)
        # Small label badge
        draw.rectangle([x1, y1 - 18, x1 + len(label) * 10 + 4, y1], fill=colour)
        draw.text((x1 + 2, y1 - 17), label, fill="white")

    for pt in points:
        x, y = pt["x"], pt["y"]
        r = 10
        draw.ellipse([x - r, y - r, x + r, y + r], outline=POINT_COLOUR, width=3)
        draw.line([x - r * 2, y, x + r * 2, y], fill=POINT_COLOUR, width=2)
        draw.line([x, y - r * 2, x, y + r * 2], fill=POINT_COLOUR, width=2)

    return img


# ── Synthetic test image ──────────────────────────────────────────────────────


def create_test_image() -> Image.Image:
    """Generate a simple coloured-shapes image for offline testing."""
    img = Image.new("RGB", (640, 480), color=(220, 220, 220))
    draw = ImageDraw.Draw(img)

    # Red rectangle (simulates a car / object)
    draw.rectangle([40, 40, 200, 180], fill=(220, 70, 70), outline="black", width=2)
    draw.text((80, 100), "Object A", fill="white")

    # Blue ellipse
    draw.ellipse([280, 80, 450, 220], fill=(70, 70, 220), outline="black", width=2)
    draw.text((330, 140), "Object B", fill="white")

    # Green rectangle
    draw.rectangle([100, 280, 540, 420], fill=(70, 200, 70), outline="black", width=2)
    draw.text((270, 340), "Hello World", fill="black")

    # Small rectangle (simulates a button / GUI element)
    draw.rectangle([460, 30, 610, 70], fill=(200, 200, 50), outline="black", width=2)
    draw.text((480, 42), "BUTTON", fill="black")

    return img


# ── Demo runner ───────────────────────────────────────────────────────────────


def run_demo(image: Image.Image, server: str, output_dir: Path) -> None:
    """Exercise every API endpoint and save annotated output images."""
    image_b64 = encode_image(image)
    w, h = image.size
    print(f"\nImage size: {w} × {h} px\n")

    demos = [
        # ── Object detection ──────────────────────────────────────────────────
        {
            "name": "detect",
            "endpoint": "/detect",
            "description": "Object detection (person, car, chair …)",
            "payload": {
                "image_b64": image_b64,
                "categories": ["person", "car", "bicycle", "chair", "table", "button"],
            },
        },
        # ── Phrase grounding (multi) ──────────────────────────────────────────
        {
            "name": "ground_multi",
            "endpoint": "/ground/multi",
            "description": "Phrase grounding – all coloured rectangular regions",
            "payload": {
                "image_b64": image_b64,
                "phrase": "any coloured rectangular region",
            },
        },
        # ── Phrase grounding (single) ─────────────────────────────────────────
        {
            "name": "ground_single",
            "endpoint": "/ground/single",
            "description": "Phrase grounding – single blue ellipse",
            "payload": {
                "image_b64": image_b64,
                "phrase": "the blue ellipse or circular shape",
            },
        },
        # ── Scene text detection ──────────────────────────────────────────────
        {
            "name": "detect_text",
            "endpoint": "/detect/text",
            "description": "Scene text detection",
            "payload": {"image_b64": image_b64},
        },
        # ── Text grounding ────────────────────────────────────────────────────
        {
            "name": "ground_text",
            "endpoint": "/ground/text",
            "description": "Text grounding – 'Hello World'",
            "payload": {
                "image_b64": image_b64,
                "phrase": "Hello World",
            },
        },
        # ── GUI grounding (box) ───────────────────────────────────────────────
        {
            "name": "gui_box",
            "endpoint": "/ground/gui",
            "description": "GUI grounding – BUTTON element (box)",
            "payload": {
                "image_b64": image_b64,
                "phrase": "the BUTTON element",
                "output_type": "box",
            },
        },
        # ── GUI grounding (point) ─────────────────────────────────────────────
        {
            "name": "gui_point",
            "endpoint": "/ground/gui",
            "description": "GUI grounding – BUTTON element (point)",
            "payload": {
                "image_b64": image_b64,
                "phrase": "the BUTTON element",
                "output_type": "point",
            },
        },
        # ── Pointing ──────────────────────────────────────────────────────────
        {
            "name": "point",
            "endpoint": "/point",
            "description": "Pointing – centre of the blue shape",
            "payload": {
                "image_b64": image_b64,
                "phrase": "the blue circular shape",
            },
        },
        # ── Custom prompt ─────────────────────────────────────────────────────
        {
            "name": "custom_prompt",
            "endpoint": "/predict",
            "description": "Custom prompt – list all visible objects",
            "payload": {
                "image_b64": image_b64,
                "prompt": "Locate all the instances that matches the following description: red rectangle</c>blue ellipse</c>green rectangle</c>yellow button.",
            },
        },
    ]

    results_summary = {}

    for demo in demos:
        sep = "─" * 60
        print(sep)
        print(f"Task : {demo['name']}")
        print(f"Desc : {demo['description']}")
        print(f"URL  : {server}{demo['endpoint']}")
        try:
            resp = call(demo["endpoint"], demo["payload"], server)

            answer_preview = resp["answer"][:300]
            if len(resp["answer"]) > 300:
                answer_preview += " …"
            print(f"Answer: {answer_preview}")
            print(f"Boxes : {len(resp['boxes'])}")
            for i, box in enumerate(resp["boxes"]):
                print(
                    f"  [{i + 1}] x1={box['x1']:.1f}  y1={box['y1']:.1f}  "
                    f"x2={box['x2']:.1f}  y2={box['y2']:.1f}"
                )
            print(f"Points: {len(resp['points'])}")
            for i, pt in enumerate(resp["points"]):
                print(f"  [{i + 1}] x={pt['x']:.1f}  y={pt['y']:.1f}")

            # Save annotated image
            annotated = draw_results(image, resp)
            out_path = output_dir / f"result_{demo['name']}.png"
            annotated.save(out_path)
            print(f"Saved : {out_path}")

            results_summary[demo["name"]] = {
                "boxes": len(resp["boxes"]),
                "points": len(resp["points"]),
                "output_image": str(out_path),
            }

        except requests.HTTPError as exc:
            print(f"HTTP {exc.response.status_code}: {exc.response.text[:300]}")
            results_summary[demo["name"]] = {"error": str(exc)}
        except requests.RequestException as exc:
            print(f"Request error: {exc}")
            results_summary[demo["name"]] = {"error": str(exc)}

    # Write summary JSON
    summary_path = output_dir / "results_summary.json"
    summary_path.write_text(json.dumps(results_summary, indent=2))
    print(f"\n{'═' * 60}")
    print(f"Summary written to: {summary_path}")


# ── CLI ───────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LocateAnything API — example client",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to an input image file. If omitted, a synthetic image is generated.",
    )
    parser.add_argument(
        "--server",
        type=str,
        default=DEFAULT_SERVER,
        help="Base URL of the LocateAnything FastAPI server.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./locate_results",
        help="Directory to save annotated output images.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Server : {args.server}")
    print(f"Output : {output_dir.resolve()}")

    healthy = check_health(args.server)
    if not healthy:
        print(
            "\nWarning: server reported model_loaded=False. "
            "The model may still be loading — proceeding anyway.\n"
        )

    if args.image:
        image = Image.open(args.image).convert("RGB")
        print(f"Image  : {args.image}")
    else:
        print("No --image provided. Generating a synthetic test image.")
        image = create_test_image()
        test_path = output_dir / "test_input.png"
        image.save(test_path)
        print(f"Saved test image: {test_path}")

    run_demo(image, server=args.server, output_dir=output_dir)
    print("Done.")


if __name__ == "__main__":
    main()
