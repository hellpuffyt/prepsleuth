"""Hide a known recipe in a tensor, ask prepsleuth for it, and count right, tied, missed and false answers.

python tools/benchmark.py examples/coffee.png [more images]

The tensors come from the same Pillow and OpenCV that the search uses. This measures whether the search tells
recipes apart, not how far another version of these libraries would be off; see tests/test_torch.py for that.
"""

import argparse
import random
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from prepsleuth.recipes import RESIZERS, crop_geometries, fixed_geometries
from prepsleuth.search import search

SIZE = 224
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def tensor(pixels, dtype=np.float32):
    return ((pixels / 255 - MEAN) / STD).transpose(2, 0, 1)[None].astype(dtype)


def saved_again(image, quality):
    data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def outside(image, resize, others):
    """Tensors that no recipe in the list made. A name for any of them is a false answer."""
    pixels = resize(image, SIZE, SIZE).astype(np.float64)
    noise = np.random.default_rng(0).normal(0, 1, pixels.shape)
    yield "JPEG quality 95 first", resize(saved_again(image, 95), SIZE, SIZE)
    yield "JPEG quality 75 first", resize(saved_again(image, 75), SIZE, SIZE)
    yield "blur first", resize(cv2.GaussianBlur(image, (0, 0), 1), SIZE, SIZE)
    yield "gamma 1.8", 255 * (np.clip(pixels, 0, 255) / 255) ** (1 / 1.8)
    yield "mirrored", pixels[:, ::-1]
    yield "noise of 1 gray level", pixels + noise
    yield "crop 2 pixels off", resize(image, SIZE + 32, SIZE + 32)[18:242, 16:240]
    yield "resized twice", resize(resize(image, 300, 300).clip(0, 255).astype(np.uint8), SIZE, SIZE)
    for other in others:
        yield "another image", resize(other, SIZE, SIZE)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+", type=Path)
    paths = parser.parse_args().images
    images = [np.asarray(Image.open(path).convert("RGB")) for path in paths]
    pick, start = random.Random(0), time.time()
    total = unique = tied = missed = 0
    right, wrong = 0.0, 999.0
    false = asked = 0
    for path, image in zip(paths, images, strict=True):
        h, w = image.shape[:2]
        places = list(fixed_geometries(w, h, SIZE, SIZE))
        for side in (224, 232, 248, 256):
            places += crop_geometries(w, h, SIZE, SIZE, side)
        for name, resize in RESIZERS.items():
            place = pick.choice(places)
            left, top, bw, bh = place.box
            resized = resize(image[top : top + bh, left : left + bw], *place.size)
            pixels, (rows, columns) = place.place(resized, SIZE, SIZE)
            canvas = np.full((SIZE, SIZE, 3), 114.0)
            canvas[rows, columns] = pixels
            result = search([("as stored", image)], tensor(canvas[:, :, :: pick.choice((1, -1))]))
            hits = [
                fit
                for fit in result.fits
                if fit.resize == name
                and (fit.geometry.box, fit.geometry.size, fit.geometry.offset)
                == (place.box, place.size, place.offset)
            ]
            total += 1
            unique += bool(hits) and len(result.fits) == 1
            tied += bool(hits) and len(result.fits) > 1
            if hits:
                right = max(right, hits[0].max_error)
                wrong = min(wrong, result.nearest_error or wrong)
                if len(result.fits) > 1:
                    print(f"tie   {path.name}: {', '.join(sorted({fit.resize for fit in result.fits}))}")
            else:
                missed += 1
                print(f"MISS  {path.name}: {name}, {place}")
        name = pick.choice(["Pillow BILINEAR", "OpenCV INTER_LINEAR on uint8", "OpenCV INTER_AREA on uint8"])
        others = [other for other in images if other is not image]
        for step, pixels in outside(image, RESIZERS[name], others):
            result = search([("as stored", image)], tensor(pixels))
            asked += 1
            if result.fits:
                false += 1
                print(f"FALSE {path.name}: {step} with {name} was explained as {result.fits[0].resize}")
    print(f"\nhidden recipes: {total}; the only answer {unique}, in a tie {tied}, missed {missed}")
    print(f"largest error of a right recipe {right:.4f}, smallest of a wrong one {wrong:.3f} gray levels")
    print(f"tensors made another way: {asked}; explained anyway {false}")
    print(f"{(time.time() - start) / (total + asked):.1f} seconds for each search")


if __name__ == "__main__":
    main()
