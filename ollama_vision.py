"""
Example usage of Ollama with vision models for processing images and videos.
Ollama server: http://155.210.153.36:11434
"""

import streamlit as st
import ollama
import base64
import os
import tempfile
from PIL import Image
from io import BytesIO
import cv2
import numpy as np

# ── Configuration ──────────────────────────────────────────────────────────────
OLLAMA_HOST = "http://155.210.153.36:11434"
DEFAULT_MODEL = "gemma4:12b"

st.set_page_config(
    page_title="Gemma4 Vision",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Helpers ─────────────────────────────────────────────────────────────────────

@st.cache_data(ttl=60, show_spinner=False)
def get_vision_models(host: str) -> list[str]:
    """Returns the models available on the server that have vision capability."""
    client = ollama.Client(host=host)
    models_info = client.list()
    vision = []
    for m in models_info.get("models", []):
        name = m["model"]
        try:
            info = client.show(name)
            caps = info.get("capabilities") or []
            if "vision" in caps:
                vision.append(name)
        except Exception:
            pass
    return vision


def pil_to_bytes(image: Image.Image) -> bytes:
    buf = BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def extract_video_frames(video_bytes: bytes, max_frames: int = 8) -> list[Image.Image]:
    """Extracts representative frames from a video using OpenCV."""
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(video_bytes)
        tmp_path = tmp.name

    try:
        cap = cv2.VideoCapture(tmp_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = total_frames / fps if fps > 0 else 0

        if total_frames <= 0:
            st.error("Could not read frames from the video.")
            return []

        # Distribute frames evenly across the video
        indices = np.linspace(0, total_frames - 1, min(max_frames, total_frames), dtype=int)
        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(Image.fromarray(frame_rgb))

        cap.release()
        return frames, duration, total_frames
    finally:
        os.unlink(tmp_path)


def query_image(client: ollama.Client, prompt: str, image_bytes: bytes) -> str:
    """Sends an image to the selected model and returns the response via streaming."""
    image_b64 = base64.b64encode(image_bytes).decode("utf-8")
    response_text = ""
    placeholder = st.empty()

    for chunk in client.generate(
        model=MODEL,
        prompt=prompt,
        images=[image_b64],
        stream=True,
        options={"temperature": st.session_state.get("temperature", 0.3)},
    ):
        delta = chunk.get("response", "")
        response_text += delta
        placeholder.markdown(response_text + "▌")

    placeholder.markdown(response_text)
    return response_text


def query_video_frames(
    client: ollama.Client,
    prompt: str,
    frames: list[Image.Image],
    duration: float,
    total_frames: int,
) -> str:
    """Analyses the extracted video frames and generates a unified summary."""
    st.info(
        f"Video: {duration:.1f}s · {total_frames} total frames · "
        f"Analysing {len(frames)} key frames"
    )

    frame_descriptions = []
    progress = st.progress(0, text="Analysing frames…")

    for i, frame in enumerate(frames):
        progress.progress((i + 1) / len(frames), text=f"Frame {i + 1}/{len(frames)}")
        frame_bytes = pil_to_bytes(frame)
        frame_b64 = base64.b64encode(frame_bytes).decode("utf-8")

        resp = client.generate(
            model=MODEL,
            prompt=f"Briefly describe what you see in this video frame (frame {i + 1}/{len(frames)}). Be concise.",
            images=[frame_b64],
            stream=False,
            options={"temperature": 0.2},
        )
        frame_descriptions.append(f"Frame {i + 1}: {resp['response'].strip()}")

    progress.empty()

    # Final synthesis using the user prompt
    synthesis_prompt = (
        f"Below are descriptions of {len(frames)} frames extracted "
        f"from a {duration:.1f}-second video:\n\n"
        + "\n".join(frame_descriptions)
        + f"\n\nBased on these descriptions, answer the following question: {prompt}"
    )

    placeholder = st.empty()
    response_text = ""
    for chunk in client.generate(
        model=MODEL,
        prompt=synthesis_prompt,
        stream=True,
        options={"temperature": st.session_state.get("temperature", 0.3)},
    ):
        delta = chunk.get("response", "")
        response_text += delta
        placeholder.markdown(response_text + "▌")

    placeholder.markdown(response_text)
    return response_text


# ── UI ──────────────────────────────────────────────────────────────────────────

st.title("👁️ Ollama Vision — Image and Video Processing")
st.caption(f"Ollama server: `{OLLAMA_HOST}`")

# Connect to the Ollama client (required before the sidebar to list models)
try:
    client = ollama.Client(host=OLLAMA_HOST)
    # Verify connectivity
    client.list()
except Exception as e:
    st.error(f"Cannot connect to Ollama server at `{OLLAMA_HOST}`: {e}")
    st.stop()

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")

    # ── Vision model selection ──────────────────────────────────────────────────
    with st.spinner("Loading vision models…"):
        vision_models = get_vision_models(OLLAMA_HOST)

    if not vision_models:
        st.warning("⚠️ No vision-capable models were found on the server.")
        # Fall back to listing all models
        all_models = [m["model"] for m in client.list().get("models", [])]
        vision_models = all_models

    default_idx = vision_models.index(DEFAULT_MODEL) if DEFAULT_MODEL in vision_models else 0
    MODEL = st.selectbox(
        "Vision model",
        options=vision_models,
        index=default_idx,
        key="selected_model",
        help="Only models with vision capability detected on the server are listed.",
    )
    if st.button("🔄 Refresh models", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    temperature = st.slider("Temperature", 0.0, 1.0, 0.3, 0.05, key="temperature")
    max_frames = st.slider("Max frames (video)", 4, 16, 8, key="max_frames")
    st.divider()
    st.markdown("**Supported formats:**\n- Images: PNG, JPG, JPEG, WEBP\n- Videos: MP4, AVI, MOV")

st.caption(f"Selected model: `{MODEL}`")

# ── Tabs: Images / Videos ───────────────────────────────────────────────────────
tab_img, tab_vid = st.tabs(["🖼️ Image", "🎬 Video"])

# ── Image tab ───────────────────────────────────────────────────────────────────
with tab_img:
    uploaded_img = st.file_uploader(
        "Upload an image", type=["png", "jpg", "jpeg", "webp"], key="img_uploader"
    )

    if uploaded_img:
        img_bytes = uploaded_img.read()
        image = Image.open(BytesIO(img_bytes))

        col_left, col_right = st.columns([1, 1])
        with col_right:
            st.image(image, caption=uploaded_img.name, use_container_width=True)

        with col_left:
            if "img_history" not in st.session_state:
                st.session_state.img_history = []

            # Display chat history
            chat_container = st.container(height=400, border=True)
            with chat_container:
                for msg in st.session_state.img_history:
                    avatar = "👁️" if msg["role"] == "assistant" else "🙋"
                    with st.chat_message(msg["role"], avatar=avatar):
                        st.markdown(msg["content"])

            prompt_img = st.chat_input("Ask a question about the image…", key="img_input")
            if prompt_img:
                st.session_state.img_history.append({"role": "user", "content": prompt_img})
                with chat_container:
                    with st.chat_message("user", avatar="🙋"):
                        st.markdown(prompt_img)
                    with st.chat_message("assistant", avatar="👁️"):
                        with st.spinner("Analysing…"):
                            response = query_image(client, prompt_img, img_bytes)
                st.session_state.img_history.append({"role": "assistant", "content": response})

            if st.button("🗑️ Clear history", key="clear_img"):
                st.session_state.img_history = []
                st.rerun()

# ── Video tab ───────────────────────────────────────────────────────────────────
with tab_vid:
    uploaded_vid = st.file_uploader(
        "Upload a video", type=["mp4", "avi", "mov"], key="vid_uploader"
    )

    if uploaded_vid:
        vid_bytes = uploaded_vid.read()

        col_left, col_right = st.columns([1, 1])
        with col_right:
            st.video(vid_bytes)

            with st.expander("🔍 Extracted frames preview"):
                with st.spinner("Extracting frames…"):
                    result = extract_video_frames(vid_bytes, max_frames=st.session_state.max_frames)
                if result:
                    preview_frames, dur, n_frames = result
                    st.caption(
                        f"{n_frames} total frames · {dur:.1f}s · "
                        f"Showing {len(preview_frames)} key frames"
                    )
                    cols = st.columns(min(4, len(preview_frames)))
                    for i, (col, frame) in enumerate(zip(cols * 4, preview_frames)):
                        col.image(frame, caption=f"Frame {i + 1}", use_container_width=True)

        with col_left:
            if "vid_history" not in st.session_state:
                st.session_state.vid_history = []

            chat_container_v = st.container(height=400, border=True)
            with chat_container_v:
                for msg in st.session_state.vid_history:
                    avatar = "👁️" if msg["role"] == "assistant" else "🙋"
                    with st.chat_message(msg["role"], avatar=avatar):
                        st.markdown(msg["content"])

            prompt_vid = st.chat_input("Ask a question about the video…", key="vid_input")
            if prompt_vid:
                st.session_state.vid_history.append({"role": "user", "content": prompt_vid})
                with chat_container_v:
                    with st.chat_message("user", avatar="🙋"):
                        st.markdown(prompt_vid)
                    with st.chat_message("assistant", avatar="👁️"):
                        with st.spinner("Extracting and analysing frames…"):
                            frames_result = extract_video_frames(
                                vid_bytes, max_frames=st.session_state.max_frames
                            )
                        if frames_result:
                            frames, duration, total_f = frames_result
                            response = query_video_frames(
                                client, prompt_vid, frames, duration, total_f
                            )
                            st.session_state.vid_history.append(
                                {"role": "assistant", "content": response}
                            )

            if st.button("🗑️ Clear history", key="clear_vid"):
                st.session_state.vid_history = []
                st.rerun()
