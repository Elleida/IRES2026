# Ollama Vision — Image & Video Processing

A Streamlit app that uses a remote [Ollama](https://ollama.com) server to analyse images and videos with vision-capable models (default: `gemma4:12b`).

## Features

- **Image analysis** — upload PNG, JPG, JPEG, or WEBP files and chat with the model about them.
- **Video analysis** — upload MP4, AVI, or MOV files; key frames are extracted with OpenCV, described individually, and then synthesised into a unified answer.
- **Dynamic model selection** — the sidebar queries the server and lists only models that report vision capability. A refresh button invalidates the cache.
- **Streaming responses** — answers are streamed token-by-token for both image and video queries.
- **Configurable settings** — temperature and maximum number of extracted frames are adjustable from the sidebar.

## Requirements

- Python 3.10+
- Access to the Ollama server at `http://155.210.153.36:11434`

## Installation

```bash
pip install -r requirements.txt
```

| Package | Purpose |
|---------|---------|
| `ollama` | Ollama Python client |
| `streamlit` | Web UI framework |
| `Pillow` | Image loading and conversion |
| `opencv-python` | Video frame extraction |
| `numpy` | Frame index computation |

## Usage

```bash
streamlit run ollama_vision.py
```

Then open the URL printed in the terminal (default `http://localhost:8501`).

## How it works

### Image tab

1. Upload an image.
2. Type a question in the chat input.
3. The image is base64-encoded and sent to the selected vision model via `ollama.generate`.
4. The response streams back in real time.

### Video tab

1. Upload a video.
2. OpenCV extracts up to **N key frames** (configurable, 4–16) distributed evenly across the duration.
3. Each frame is sent to the model for a brief individual description.
4. A final prompt combines all frame descriptions and asks the model to answer the user's question.

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_HOST` | `http://155.210.153.36:11434` | Ollama server URL |
| `DEFAULT_MODEL` | `gemma4:12b` | Model pre-selected in the sidebar |

Both can be changed directly in `ollama_vision.py`.
