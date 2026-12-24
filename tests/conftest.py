from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from prepsleuth.search import search

MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


@pytest.fixture(scope="session")
def photo():
    """A small real photo, 180x120, so that one search takes a fraction of a second."""
    path = Path(__file__).parent.parent / "examples" / "coffee.png"
    return np.asarray(Image.open(path).convert("RGB").resize((180, 120), Image.Resampling.LANCZOS))


def imagenet(pixels):
    return ((np.asarray(pixels, np.float64) / 255 - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)


def sleuth(image, tensor):
    return search([("as stored", image)], tensor)
