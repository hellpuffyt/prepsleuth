"""Two pipelines that should feed a model the same thing, and do not.

training.npy  what the model was trained on: Pillow, shorter side to 256, crop, RGB
deployed.npy  what the app sends: OpenCV, stretched, still BGR, with the mean and std of RGB
"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PHOTO = Path(__file__).with_name("coffee.png")
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def tensor(pixels):
    return ((np.asarray(pixels) / 255 - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)


photo = Image.open(PHOTO).convert("RGB")
resized = photo.resize((384, 256), Image.Resampling.BILINEAR)
np.save("training.npy", tensor(resized.crop((80, 16, 304, 240))))

np.save("deployed.npy", tensor(cv2.resize(cv2.imread(str(PHOTO)), (224, 224))))
