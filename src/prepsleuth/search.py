"""Try every recipe, fit the scale and offset of each channel exactly, and keep the recipes that fit."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .recipes import (
    COARSE,
    NO_RESIZE,
    RESIZERS,
    Array,
    Geometry,
    crop_geometries,
    fixed_geometries,
    shorter_sides,
)

EXACT = 0.05  # gray levels out of 255. The right recipe is off by 0.01 or less, the next best by about 0.5.
CLOSE = 2.0  # another version of the same library can be one gray level off, which also shifts the fit
CLEAR = 2.0  # CLOSE counts only if unlike resize methods fit this many times worse, see _is_clear
CONTRAST = 12.0  # and if the photo has this standard deviation in at least one color, in gray levels
UNEXPLAINED = 0.25  # a fit may leave this share of the variation of a color, about 6 % of its variance
LARGEST = 64_000_000  # pixels; 12 million already take a minute and 670 MB
LONGEST = 50  # a longer shape makes "shorter side to N" build enormous images
FORMATS = ("PNG", "JPEG", "WEBP", "BMP", "GIF", "TIFF", "PPM")  # Pillow starts Ghostscript for EPS
LEAST_SIDE = 16  # a smaller tensor has too few pixels to tell recipes apart


class InputError(Exception):
    """The files cannot be compared at all."""


@dataclass
class Channel:
    source: str  # "R", "G" or "B"; "?" if more than one fits
    scale: float | None  # tensor value = scale * pixel + offset, pixel from 0 to 255; None if it is constant
    offset: float


@dataclass
class Fit:
    resize: str
    geometry: Geometry
    layout: str
    image_read: str
    channels: list[Channel]
    max_error: float  # gray levels out of 255
    rms_error: float
    padding: list[float] | None = None  # gray level of the letterbox bars, per tensor channel

    @property
    def order(self) -> str:
        return "".join(channel.source for channel in self.channels)


@dataclass
class Result:
    shape: tuple[int, ...]
    dtype: str
    image_size: tuple[int, int]
    exact: bool  # the fits agree to within EXACT, not only to within CLOSE
    fits: list[Fit]  # every recipe that explains the tensor, in the order of RESIZERS and not of likelihood
    unclear: int  # recipes within CLOSE that were dropped, because on this photo that proves nothing
    unchecked: bool  # CLOSE, and all resize methods give the same pixels, so none could speak against it
    nearest_error: float | None  # largest error of the best recipe that does not
    tried: int


def read_image(path: Path) -> list[tuple[str, Array]]:
    """The pixels as Pillow gives them, and other readings that differ: EXIF rotation, OpenCV's decoder."""
    try:
        with Image.open(path, formats=FORMATS) as image:
            if image.width * image.height > LARGEST:
                limit = LARGEST // 1_000_000
                raise InputError(f"{path}: larger than {limit} megapixels; try a smaller photo")
            if image.mode not in ("RGB", "RGBA", "L", "LA", "P", "1"):
                raise InputError(f"{path}: {image.mode} images are not supported, only 8-bit gray and RGB")
            plain = np.asarray(image.convert("RGB"))
            turned = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    except InputError:
        raise
    except UnidentifiedImageError:
        known = ", ".join(FORMATS)
        raise InputError(f"{path}: cannot read this image: not one of {known}, or damaged") from None
    except Exception as error:  # a damaged image can raise almost anything
        raise InputError(f"{path}: cannot read this image: {error}") from None
    readings = [("as stored", plain)]
    if turned.shape != plain.shape or not np.array_equal(turned, plain):
        readings = [("EXIF rotation applied", turned), ("EXIF rotation ignored", plain)]
    other = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if other is not None:
        other = other[:, :, ::-1]
        if not any(np.array_equal(other, pixels) for _, pixels in readings):
            readings.append(("decoded by OpenCV, not Pillow", np.ascontiguousarray(other)))
    return readings


def views(tensor: Array) -> tuple[list[tuple[str, Array]], list[tuple[str, Array]]]:
    """The tensor as (3, height, width): the normal reading of its shape, and a transpose that went wrong."""
    if tensor.ndim == 4:
        if tensor.shape[0] != 1:
            raise InputError(f"the tensor holds {tensor.shape[0]} images; save one of them, for example t[0]")
        tensor = tensor[0]
    if tensor.ndim != 3 or 3 not in (tensor.shape[0], tensor.shape[2]):
        raise InputError(f"expected a tensor with 3 color channels, got shape {tensor.shape}")
    normal, broken = [], []
    if tensor.shape[0] == 3:
        _, h, w = tensor.shape
        normal.append(("channels first", tensor))
        broken.append(
            ("channels last, reshaped instead of transposed", tensor.reshape(h, w, 3).transpose(2, 0, 1))
        )
    if tensor.shape[2] == 3:
        h, w, _ = tensor.shape
        normal.append(("channels last", tensor.transpose(2, 0, 1)))
        broken.append(("channels first, reshaped instead of transposed", tensor.reshape(3, h, w)))
    return normal, broken


def _fit(pixels: Array, target: Array) -> tuple[Array, Array, Array, Array]:
    """Least squares for each tensor channel (row) on each color (column).

    Returns the rms error in gray levels, the scale, the offset, and the standard deviation of each color.
    """
    x = pixels.reshape(-1, 3).T.astype(np.float64)
    y = target.reshape(3, -1)
    x_mean, y_mean = x.mean(axis=1), y.mean(axis=1)
    x, y = x - x_mean[:, None], y - y_mean[:, None]
    # NumPy 2.0 on macOS warns about this product without a reason, and flat channels divide by zero below.
    with np.errstate(all="ignore"):
        cross, power, total = y @ x.T, (x * x).sum(axis=1), (y * y).sum(axis=1)[:, None]
        scale = cross / power
        left = np.maximum(total - cross * scale, 0.0)
        rms = np.sqrt(left / x.shape[1]) / np.abs(scale)
        spread = np.sqrt(power / x.shape[1])
        offset = y_mean[:, None] - scale * x_mean
    return np.where(np.isfinite(rms), rms, np.inf), scale, offset, spread


def _is_clear(fits: list[Fit], first: Fit, images: dict[str, Array], view: Array) -> bool | None:
    """Whether fits that are only CLOSE say anything, or this photo would hide an unknown step.

    Rounding adds the same small error to any photo. A blur or another unknown step spoils all resize methods
    alike, and changes little in a photo without contrast. So the photo needs contrast, all recipes in the
    list must give nearly the same pixels, and the methods that do not must fit clearly worse. None means that
    there are no such methods, for example because the photo already has the size of the tensor.
    """
    _, height, width = view.shape

    def pixels(name: str, fit: Fit) -> tuple[Array, tuple[slice, slice]]:
        left, top, w, h = fit.geometry.box
        source = images[fit.image_read][top : top + h, left : left + w]
        resized = source if name == NO_RESIZE else RESIZERS[name](source, *fit.geometry.size)
        return fit.geometry.place(np.clip(resized.astype(np.float64), 0, 255), width, height)

    ours, (rows, columns) = pixels(first.resize, first)

    def alike(theirs: Array) -> bool:
        return theirs.shape == ours.shape and bool(np.abs(theirs - ours).max() <= CLOSE)

    if ours.std(axis=(0, 1)).max() < CONTRAST or not all(alike(pixels(f.resize, f)[0]) for f in fits):
        return False
    methods = (pixels(name, first)[0] for name in RESIZERS)
    others = [_fit(p, view[:, rows, columns])[0].min(axis=1).max() for p in methods if not alike(p)]
    return bool(min(others) >= CLEAR * first.rms_error) if others else None


def _rounding(tensor: Array) -> float:
    """The largest error that storing the tensor in its own type can cause, with a little room for the fit."""
    if np.issubdtype(tensor.dtype, np.integer):
        return 0.55
    return float(2 * np.finfo(tensor.dtype).eps * np.abs(tensor).max())


class _Search:
    def __init__(self, tensor: Array) -> None:
        self.rounding = _rounding(tensor)
        self.tried = 0

    def fits(
        self,
        image: Array,
        reading: str,
        view: Array,
        layout: str,
        geometries: Iterable[Geometry],
        resizers: Iterable[str],
    ) -> Iterator[Fit]:
        _, height, width = view.shape
        cache: dict[object, Array] = {}
        for geometry in geometries:
            left, top, w, h = geometry.box
            source = image[top : top + h, left : left + w]
            for name in [NO_RESIZE] if geometry.size == (w, h) else resizers:
                key = (geometry.box, geometry.size, name)
                if key not in cache:
                    cache[key] = source if name == NO_RESIZE else RESIZERS[name](source, *geometry.size)
                pixels, (rows, columns) = geometry.place(cache[key], width, height)
                if min(pixels.shape[:2]) < 2:
                    continue
                self.tried += 1
                yield self._judge(name, geometry, layout, reading, pixels, view, rows, columns)

    def _judge(
        self,
        name: str,
        geometry: Geometry,
        layout: str,
        reading: str,
        pixels: Array,
        view: Array,
        rows: slice,
        columns: slice,
    ) -> Fit:
        target = view[:, rows, columns]
        rms, scale, offset, spread = _fit(pixels, target)
        # The rounding noise of a flat color, scaled up enough, would fit anything.
        rms = np.where(rms <= UNEXPLAINED * spread, rms, np.inf)
        channels, worst, typical = [], 0.0, 0.0
        for c in range(3):
            if (
                np.ptp(target[c]) <= 1e-4 * max(1.0, abs(target[c, 0, 0]))
                and pixels.std(axis=(0, 1)).min() < 0.01
            ):
                channels.append(Channel("?", None, float(target[c, 0, 0])))  # a color that is one flat value
                continue
            best = int(np.argmin(rms[c]))
            if not np.isfinite(rms[c, best]):
                return Fit(name, geometry, layout, reading, [], np.inf, np.inf)
            rounding = self.rounding / abs(scale[c, best])
            errors = {}
            for s in range(3):
                if s == best or rms[c, s] <= CLOSE + rounding:
                    guess = scale[c, s] * pixels[:, :, s].astype(np.float64) + offset[c, s]
                    errors[s] = max(0.0, float(np.abs(guess - target[c]).max() / abs(scale[c, s])) - rounding)
            limit = EXACT if errors[best] <= EXACT else CLOSE
            letter = "RGB"[best] if sum(error <= limit for error in errors.values()) <= 1 else "?"
            channels.append(Channel(letter, float(scale[c, best]), float(offset[c, best])))
            worst, typical = max(worst, float(errors[best])), max(typical, float(rms[c, best]))
        padding = None
        if target.shape != view.shape:
            outside = np.ones(view.shape[1:], bool)
            outside[rows, columns] = False
            padding = []
            for c, channel in enumerate(channels):
                bars = (view[c][outside] - channel.offset) / (channel.scale or 1.0)
                padding.append(float(bars.mean()))
                worst = max(worst, float(np.ptp(bars)) / 2)
        return Fit(name, geometry, layout, reading, channels, worst, typical, padding)

    def run(self, image: Array, reading: str, view: Array, layout: str) -> list[Fit]:
        h, w = image.shape[:2]
        _, height, width = view.shape
        geometries = list(fixed_geometries(w, h, width, height))
        # Find the shorter side with two quick resizers and every third pixel, then try all resizers there.
        close = set()
        for name in COARSE:
            ranked = []
            for side in shorter_sides(w, h, width, height):
                errors, resized = [], {}
                for geometry in crop_geometries(w, h, width, height, side):
                    if geometry.size not in resized:
                        resized[geometry.size] = RESIZERS[name](image, *geometry.size)
                    pixels, _ = geometry.place(resized[geometry.size], width, height)
                    rms, _, _, _ = _fit(pixels[::3, ::3], view[:, ::3, ::3])
                    errors.append(float(rms.min(axis=1).max()))
                if errors:
                    ranked.append((min(errors), side))
            close |= {side for _, side in sorted(ranked)[:5]}
        for side in sorted(close):
            geometries += crop_geometries(w, h, width, height, side)
        return list(self.fits(image, reading, view, layout, dict.fromkeys(geometries), RESIZERS))


def search(readings: list[tuple[str, Array]], tensor: Array) -> Result:
    if not (np.issubdtype(tensor.dtype, np.floating) or np.issubdtype(tensor.dtype, np.integer)):
        raise InputError(f"expected numbers, got a tensor of type {tensor.dtype}")
    normal, broken = views(tensor)
    if min(normal[0][1].shape[1:]) < LEAST_SIDE:
        raise InputError(f"the tensor is smaller than {LEAST_SIDE} pixels on a side, too small to judge")
    if not np.isfinite(tensor).all():
        raise InputError("the tensor has NaN or infinite values, so something after the resize went wrong")
    if all(np.ptp(channel) == 0 for channel in normal[0][1]):
        raise InputError("every channel of the tensor is one constant value, so there is nothing to compare")
    for w, h in ((readings[0][1].shape[1::-1]), normal[0][1].shape[:0:-1]):
        if max(w, h) > LONGEST * min(w, h):
            raise InputError(f"{w}x{h}: one side is more than {LONGEST} times as long as the other")
    job = _Search(tensor)
    best: dict[object, Fit] = {}
    for layouts in (normal, broken):
        for reading, image in readings:
            for layout, view in layouts:
                for fit in job.run(image, reading, view.astype(np.float64), layout):
                    place = (fit.resize, fit.geometry.box, fit.geometry.size, fit.geometry.offset)
                    if fit.channels:
                        best.setdefault((place, reading, layout), fit)
        if any(fit.max_error <= CLOSE for fit in best.values()):
            break
    found = sorted(best.values(), key=lambda fit: fit.max_error)
    exact = bool(found and found[0].max_error <= EXACT)
    fits = [fit for fit in found if fit.max_error <= (EXACT if exact else CLOSE)]
    nearest_error = found[len(fits)].max_error if len(found) > len(fits) else None
    unclear = 0
    clear: bool | None = True
    if fits and not exact:
        first = min(fits, key=lambda fit: fit.rms_error)
        view = dict(normal + broken)[first.layout].astype(np.float64)
        clear = _is_clear(fits, first, dict(readings), view)
        if clear is False:
            unclear, nearest_error, fits = len(fits), fits[0].max_error, []
    methods = [NO_RESIZE, *RESIZERS]
    fits.sort(key=lambda fit: methods.index(fit.resize))
    h, w = readings[0][1].shape[:2]
    return Result(
        shape=tuple(tensor.shape),
        dtype=str(tensor.dtype),
        image_size=(w, h),
        exact=exact,
        fits=fits,
        unclear=unclear,
        unchecked=clear is None,
        nearest_error=nearest_error,
        tried=job.tried,
    )
