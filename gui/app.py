"""Gradio frontend for the image classifier API."""

import io
import os

import gradio as gr
from PIL import Image
import requests

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
REQUEST_TIMEOUT_SECONDS = 90


def predict_image(image: Image.Image | None) -> str:
    """Send an uploaded PIL image to the backend /predict endpoint."""
    if image is None:
        return "Please upload an image."

    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG")
    buffer.seek(0)

    try:
        response = requests.post(
            f"{API_URL}/predict",
            files={"file": ("image.jpg", buffer, "image/jpeg")},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        payload = response.json()
        return str(payload.get("class", "Unknown"))
    except requests.RequestException as exc:
        return f"Error contacting API: {exc}"
    except ValueError as exc:
        return f"Invalid response from API: {exc}"


demo = gr.Interface(
    fn=predict_image,
    inputs=gr.Image(type="pil", label="Input Image"),
    outputs=gr.Textbox(label="Predicted Class"),
    title="Image Classifier",
    description="Upload an image to predict its class using the FastAPI backend.",
)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
    )
