"""
Image classifier library: the business logic shared by the CLI and the API.
"""

import json
from pathlib import Path
import random
from typing import Union

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

DEFAULT_CLASSES: tuple[str, ...] = ("cat", "dog", "bird")
ImageInput = Union[Image.Image, str, Path]


def _load_rgb_image(image: ImageInput) -> Image.Image:
    """Load an image from a path or return a copy converted to RGB."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        with Image.open(path) as img:
            return img.convert("RGB")
    raise TypeError(
        f"Unsupported image type: {type(image).__name__}. "
        "Expected a PIL Image, str, or pathlib.Path."
    )


def save_image(image: Image.Image, output_path: Union[str, Path]) -> Path:
    """Save a PIL image to disk and return the resolved output path."""
    path = Path(output_path)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path


def predict(
    image: ImageInput,
    classes: tuple[str, ...] = DEFAULT_CLASSES,
    seed: int | None = None,
) -> str:
    """Return a randomly chosen class name for a given image."""
    _load_rgb_image(image)
    if not classes:
        raise ValueError("classes must not be empty.")
    rng = random.Random(seed) if seed is not None else random
    return rng.choice(list(classes))


def resize(image: ImageInput, width: int, height: int) -> Image.Image:
    """Return a resized copy of the input image with dimensions (width, height)."""
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive integers.")
    rgb_image = _load_rgb_image(image)
    return rgb_image.resize((width, height), Image.Resampling.LANCZOS)


## Image preprocessing methods


def normalize_orientation(image: ImageInput) -> Image.Image:
    """Apply EXIF orientation metadata so the image is upright in RGB."""
    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        with Image.open(path) as raw_img:
            return ImageOps.exif_transpose(raw_img).convert("RGB")
    rgb_image = _load_rgb_image(image)
    return ImageOps.exif_transpose(rgb_image).convert("RGB")


def adjust_contrast(image: ImageInput, factor: float = 1.2) -> Image.Image:
    """Adjust image contrast by a positive factor and return RGB."""
    if factor <= 0:
        raise ValueError("factor must be greater than 0.")
    rgb_image = _load_rgb_image(image)
    return ImageEnhance.Contrast(rgb_image).enhance(factor)


def adjust_brightness(image: ImageInput, factor: float = 1.1) -> Image.Image:
    """Adjust image brightness by a positive factor and return RGB."""
    if factor <= 0:
        raise ValueError("factor must be greater than 0.")
    rgb_image = _load_rgb_image(image)
    return ImageEnhance.Brightness(rgb_image).enhance(factor)


def equalize_histogram(image: ImageInput) -> Image.Image:
    """Equalize RGB image histogram to balance lighting and contrast."""
    rgb_image = _load_rgb_image(image)
    return ImageOps.equalize(rgb_image)


def apply_gaussian_blur(image: ImageInput, radius: float = 1.5) -> Image.Image:
    """Apply Gaussian blur with a non-negative radius and return RGB."""
    if radius < 0:
        raise ValueError("radius must be greater than or equal to 0.")
    rgb_image = _load_rgb_image(image)
    return rgb_image.filter(ImageFilter.GaussianBlur(radius=radius))


def to_grayscale_rgb(image: ImageInput) -> Image.Image:
    """Convert image to grayscale and back to 3-channel RGB."""
    rgb_image = _load_rgb_image(image)
    return ImageOps.grayscale(rgb_image).convert("RGB")


class ONNXImageClassifier:
    """ONNX Runtime image classifier loaded once at service startup."""

    def __init__(
        self,
        model_path: Union[str, Path] = "model/model.onnx",
        labels_path: Union[str, Path] = "model/class_labels.json",
        metadata_path: Union[str, Path] = "model/metadata.json",
        intra_op_num_threads: int = 2,
    ) -> None:
        with open(labels_path, "r", encoding="utf-8") as f:
            self.classes: list[str] = json.load(f)["classes"]

        meta_file = Path(metadata_path)
        if meta_file.is_file():
            with open(meta_file, "r", encoding="utf-8") as f:
                self.metadata: dict = json.load(f)
        else:
            self.metadata = {}

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = intra_op_num_threads

        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def preprocess(self, image: ImageInput) -> np.ndarray:
        """Preprocess an image to (1, 3, 224, 224) float32 in [0, 1]."""
        rgb_image = _load_rgb_image(image).resize((224, 224), Image.Resampling.BILINEAR)
        arr = np.asarray(rgb_image, dtype=np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))
        return np.expand_dims(arr, axis=0)

    def predict(self, image: ImageInput) -> str:
        """Run ONNX inference and return the predicted class label."""
        inputs = {self.input_name: self.preprocess(image)}
        outputs = self.session.run(None, inputs)
        logits = outputs[0][0]
        return self.classes[int(np.argmax(logits))]
