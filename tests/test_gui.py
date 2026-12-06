"""Unit and integration tests for the Gradio GUI."""

from unittest.mock import MagicMock

import gradio as gr
from PIL import Image
import requests

from gui.app import REQUEST_TIMEOUT_SECONDS, demo, predict_image


def test_demo_is_gradio_interface():
    """Verify that the Gradio interface object is constructed."""
    assert isinstance(demo, gr.Interface)


def test_predict_image_none():
    """Verify that calling predict_image with None returns a prompt message."""
    assert predict_image(None) == "Please upload an image."


def test_predict_image_success(monkeypatch):
    """Verify that predict_image posts the image to /predict and returns the class."""
    mock_response = MagicMock()
    mock_response.json.return_value = {"class": "cat"}
    mock_response.raise_for_status.return_value = None

    captured = {}

    def fake_post(url, files, timeout):
        captured["url"] = url
        captured["files"] = files
        captured["timeout"] = timeout
        return mock_response

    monkeypatch.setattr("gui.app.requests.post", fake_post)

    img = Image.new("RGB", (32, 32), color=(10, 20, 30))
    result = predict_image(img)

    assert result == "cat"
    assert captured["url"].endswith("/predict")
    assert "file" in captured["files"]
    assert captured["timeout"] == REQUEST_TIMEOUT_SECONDS


def test_predict_image_request_error(monkeypatch):
    """Verify that HTTP/connection errors are returned as readable error text."""

    def fake_post(*_args, **_kwargs):
        raise requests.RequestException("connection refused")

    monkeypatch.setattr("gui.app.requests.post", fake_post)

    img = Image.new("RGB", (32, 32), color=(10, 20, 30))
    result = predict_image(img)

    assert result.startswith("Error contacting API:")


def test_predict_image_invalid_json(monkeypatch):
    """Verify that invalid JSON responses are handled gracefully."""
    mock_response = MagicMock()
    mock_response.raise_for_status.return_value = None
    mock_response.json.side_effect = ValueError("bad json")

    monkeypatch.setattr("gui.app.requests.post", lambda *_a, **_kw: mock_response)

    img = Image.new("RGB", (32, 32), color=(10, 20, 30))
    result = predict_image(img)

    assert result.startswith("Invalid response from API:")


def test_gui_main_entrypoint(monkeypatch):
    """Verify that running gui.app as __main__ launches the Gradio demo."""
    import runpy

    called = {}

    def fake_launch(_self, server_name, server_port):
        called["args"] = (server_name, server_port)

    monkeypatch.setattr("gradio.Interface.launch", fake_launch)
    runpy.run_module("gui.app", run_name="__main__")
    assert called["args"] == ("0.0.0.0", 7860)
