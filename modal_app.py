"""Modal application that serves the FastAPI backend from the Docker Hub image."""

import os

import modal

DOCKER_IMAGE = os.environ.get(
    "DOCKER_IMAGE", "altamirano146080/mlops-image-classifier:latest"
)

image = modal.Image.from_registry(DOCKER_IMAGE).env({"PYTHONPATH": "/app"})

app = modal.App("mlops-image-classifier-api")


@app.function(image=image)
@modal.asgi_app()
def serve():
    """Return the FastAPI ASGI application."""
    from api.api import app as fastapi_app  # pylint: disable=import-outside-toplevel

    return fastapi_app

