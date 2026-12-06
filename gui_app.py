"""Modal application that serves the Gradio frontend."""

import os

import modal

API_URL = os.environ.get("API_URL") or os.environ.get(
    "BACKEND_API_URL", "http://localhost:8000"
)

image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install_from_requirements("gui/requirements.txt")
    .env({"PYTHONPATH": "/app", "API_URL": API_URL})
    .add_local_dir("gui", remote_path="/app/gui")
)

app = modal.App("mlops-image-classifier-gui")


@app.function(image=image, max_containers=1)
@modal.asgi_app()
def ui():
    """Mount and return the Gradio ASGI application."""
    # pylint: disable=import-outside-toplevel
    from fastapi import FastAPI
    import gradio as gr

    from gui.app import demo

    return gr.mount_gradio_app(FastAPI(), demo, path="/")

