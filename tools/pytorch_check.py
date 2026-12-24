"""Let PyTorch and torchvision make the tensors, and see whether prepsleuth finds what they did.

pip install torch torchvision
python tools/pytorch_check.py examples/coffee.png [more images]
"""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image
from torchvision import transforms

from prepsleuth.recipes import RESIZERS
from prepsleuth.search import search

MODES = {
    "float bilinear, antialias=True": {"mode": "bilinear", "antialias": True},
    "float bicubic, antialias=True": {"mode": "bicubic", "antialias": True},
    "float bilinear, align_corners=True": {"mode": "bilinear", "align_corners": True},
    "float bicubic, align_corners=True": {"mode": "bicubic", "align_corners": True},
    "OpenCV INTER_LINEAR on float32": {"mode": "bilinear"},
    "OpenCV INTER_CUBIC on float32": {"mode": "bicubic"},
    "PyTorch nearest": {"mode": "nearest"},
    "PyTorch nearest-exact": {"mode": "nearest-exact"},
    "PyTorch area": {"mode": "area"},
}
METHODS = [getattr(transforms.InterpolationMode, name) for name in ("NEAREST", "BILINEAR", "BICUBIC")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--sizes", type=int, default=300, help="random sizes to try for each image")
    args = parser.parse_args()
    print(f"PyTorch {torch.__version__}, torchvision {torchvision.__version__}")
    pick, missed, inexact = random.Random(0), 0, 0
    for path in args.images:
        photo = Image.open(path).convert("RGB")
        pixels = np.array(photo)
        batch = torch.from_numpy(pixels).permute(2, 0, 1)[None].float()
        for name, options in MODES.items():
            theirs = torch.nn.functional.interpolate(batch, (224, 224), **options)[0].permute(1, 2, 0).numpy()
            error = np.abs(theirs - RESIZERS[name](pixels, 224, 224).astype(float)).max()
            print(f"{path.name}  {name:<36} largest difference {error:.4f} gray levels")
        for _ in range(args.sizes):
            size = pick.randint(110, 260), pick.randint(110, 260)
            image, side, method = photo.resize(size), pick.randint(64, 120), pick.choice(METHODS)
            steps = [
                transforms.Resize(side, method),
                transforms.CenterCrop(64),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
            result = search([("as stored", np.asarray(image))], transforms.Compose(steps)(image).numpy())
            done = "no resize" if side == min(size) else f"Pillow {method.name}"
            right = [f for f in result.fits if f.resize == done and side in f.geometry.size]
            inexact += bool(right) and not result.exact
            if not right:
                missed += 1
                print(f"MISS {path.name} {size} Resize({side}, {method.name}), CenterCrop(64)")
    total = args.sizes * len(args.images)
    print(f"torchvision pipelines at random sizes: {total}, missed {missed}, inexact {inexact}")


if __name__ == "__main__":
    main()
