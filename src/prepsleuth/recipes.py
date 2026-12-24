"""The preprocessing steps that are tried: where the pixels go, and how they are resized."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image

Array = np.ndarray[Any, Any]


def _triangle(x: Array) -> Array:
    return np.maximum(0.0, 1.0 - np.abs(x))


def _cubic(a: float) -> Callable[[Array], Array]:
    def kernel(x: Array) -> Array:
        x = np.abs(x)
        near = ((a + 2) * x - (a + 3)) * x * x + 1
        far = a * (((x - 5) * x + 8) * x - 4)
        return np.where(x < 1, near, np.where(x < 2, far, 0.0))

    return kernel


def _weights(size: int, out: int, kernel: Callable[[Array], Array], reach: int, mode: str) -> Array:
    """One row for each output pixel: how much of each input pixel it takes."""
    index = np.arange(out, dtype=np.float64)
    if mode == "corners":
        centre = index * ((size - 1) / (out - 1) if out > 1 else 0.0)
    elif mode == "asymmetric":
        centre = index * (size / out)
    else:
        centre = (index + 0.5) * (size / out) - 0.5
    if mode == "antialias":
        stretch = max(1.0, size / out)
        table = kernel((np.arange(size) - centre[:, None]) / stretch)
        return np.asarray(table / table.sum(axis=1, keepdims=True))
    table = np.zeros((out, size))
    first = np.floor(centre).astype(int)
    for step in range(1 - reach, reach + 1):
        source = np.clip(first + step, 0, size - 1)  # pixels outside the image repeat the edge
        np.add.at(table, (np.arange(out), source), kernel(centre - (first + step)))
    return table


def _float_resize(
    kernel: Callable[[Array], Array], reach: int, mode: str
) -> Callable[[Array, int, int], Array]:
    def resize(image: Array, width: int, height: int) -> Array:
        rows = _weights(image.shape[0], height, kernel, reach, mode).astype(np.float32)
        columns = _weights(image.shape[1], width, kernel, reach, mode).astype(np.float32)
        half = np.tensordot(rows, image.astype(np.float32), axes=(1, 0))
        return np.asarray(np.einsum("wx,hxc->hwc", columns, half, optimize=True))

    return resize


def _torch_nearest(shift: float) -> Callable[[Array, int, int], Array]:
    """PyTorch multiplies in float32, so it sometimes picks another pixel than OpenCV and Pillow."""

    def picks(size: int, out: int) -> Array:
        index = np.arange(out, dtype=np.float32) + np.float32(shift)
        return np.asarray(np.minimum((index * np.float32(size / out)).astype(int), size - 1))

    return lambda image, width, height: np.asarray(
        image[picks(image.shape[0], height)][:, picks(image.shape[1], width)]
    )


def _torch_area(image: Array, width: int, height: int) -> Array:
    """PyTorch's mode="area": the plain mean of every input pixel that an output pixel touches."""

    def table(size: int, out: int) -> Array:
        rows = np.zeros((out, size), np.float32)
        for i in range(out):
            first, last = i * size // out, -(-(i + 1) * size // out)
            rows[i, first:last] = 1 / (last - first)
        return rows

    half = np.tensordot(table(image.shape[0], height), image.astype(np.float32), axes=(1, 0))
    return np.asarray(np.einsum("wx,hxc->hwc", table(image.shape[1], width), half, optimize=True))


def _pillow(method: Image.Resampling) -> Callable[[Array, int, int], Array]:
    return lambda image, width, height: np.asarray(Image.fromarray(image).resize((width, height), method))


def _opencv(method: int, dtype: type) -> Callable[[Array, int, int], Array]:
    return lambda image, width, height: np.asarray(
        cv2.resize(image.astype(dtype), (width, height), interpolation=method)
    )


RESIZERS: dict[str, Callable[[Array, int, int], Array]] = {
    **{f"Pillow {m.name}": _pillow(m) for m in Image.Resampling},
    **{
        f"OpenCV {name} on uint8": _opencv(getattr(cv2, name), np.uint8)
        for name in (
            "INTER_NEAREST",
            "INTER_NEAREST_EXACT",
            "INTER_LINEAR",
            "INTER_LINEAR_EXACT",
            "INTER_CUBIC",
            "INTER_AREA",
            "INTER_LANCZOS4",
        )
    },
    **{
        f"OpenCV {name} on float32": _opencv(getattr(cv2, name), np.float32)
        for name in ("INTER_LINEAR", "INTER_CUBIC", "INTER_AREA", "INTER_LANCZOS4")
    },
    "float bilinear, antialias=True": _float_resize(_triangle, 1, "antialias"),
    "float bicubic, antialias=True": _float_resize(_cubic(-0.5), 2, "antialias"),
    "float bilinear, align_corners=True": _float_resize(_triangle, 1, "corners"),
    "float bicubic, align_corners=True": _float_resize(_cubic(-0.75), 2, "corners"),
    "float bilinear, half_pixel_centers=False": _float_resize(_triangle, 1, "asymmetric"),
    "PyTorch nearest": _torch_nearest(0),
    "PyTorch nearest-exact": _torch_nearest(0.5),
    "PyTorch area": _torch_area,
}
NO_RESIZE = "no resize"
COARSE = ("Pillow BILINEAR", "OpenCV INTER_LINEAR on uint8")


@dataclass(frozen=True)
class Geometry:
    """Cut `box` out of the image, resize it to `size`, then crop or pad it into the tensor."""

    name: str
    box: tuple[int, int, int, int]  # left, top, width, height in the image
    size: tuple[int, int]  # width, height after the resize
    offset: tuple[int, int] = (0, 0)  # negative: crop this much; positive: pad this much

    def place(self, resized: Array, width: int, height: int) -> tuple[Array, tuple[slice, slice]]:
        """The pixels that reach the tensor, and the part of the tensor that they fill."""
        x, y = self.offset
        cut = resized[max(0, -y) :, max(0, -x) :][: height - max(0, y), : width - max(0, x)]
        rows, columns = slice(max(0, y), max(0, y) + cut.shape[0]), slice(max(0, x), max(0, x) + cut.shape[1])
        return cut, (rows, columns)


def _halves(space: int) -> list[int]:
    return sorted({space // 2, (space + 1) // 2})


def fixed_geometries(w: int, h: int, width: int, height: int) -> Iterator[Geometry]:
    """Everything except "shorter side to N, then centre crop"."""
    whole = (0, 0, w, h)
    yield Geometry("stretch to the tensor size", whole, (width, height))
    scale = min(width / w, height / h)
    for rounding in (math.floor, round):
        size = (max(1, rounding(w * scale + 1e-9)), max(1, rounding(h * scale + 1e-9)))
        if size == (width, height):
            continue
        for x in _halves(width - size[0]):
            for y in _halves(height - size[1]):
                yield Geometry("letterbox, centred", whole, size, (x, y))
        yield Geometry("letterbox, top left", whole, size)
    side = min(w / width, h / height)
    for rounding in (math.floor, round):
        cut = (rounding(width * side + 1e-9), rounding(height * side + 1e-9))
        if cut != (w, h):
            for x in _halves(w - cut[0]):
                for y in _halves(h - cut[1]):
                    yield Geometry("centre crop, then resize", (x, y, *cut), (width, height))


def shorter_sides(w: int, h: int, width: int, height: int) -> list[int]:
    """Every N for "resize the shorter side to N, then centre crop" up to twice the smallest one that fits."""
    least = math.ceil(max(width / w, height / h) * min(w, h) - 1e-9)
    return sorted({*range(least, 2 * least + 1), *([min(w, h)] if min(w, h) >= least else [])})


def crop_geometries(w: int, h: int, width: int, height: int, side: int) -> Iterator[Geometry]:
    """Libraries round the longer side and the crop position differently, so both ways are tried."""
    exact = side * max(w, h) / min(w, h)
    for longer in sorted({math.floor(exact + 1e-9), round(exact)}):
        size = (longer, side) if w >= h else (side, longer)
        if size[0] < width or size[1] < height:
            continue
        for x in _halves(size[0] - width):
            for y in _halves(size[1] - height):
                name = f"shorter side to {side}, then centre crop"
                yield Geometry(name, (0, 0, w, h), size, (-x, -y))
