"""Command line: prepsleuth IMAGE TENSOR"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from dataclasses import asdict
from pathlib import Path
from typing import NoReturn

import cv2
import numpy as np
import PIL

from . import __version__
from .recipes import NO_RESIZE, Array
from .scaling import describe
from .search import CLOSE, Fit, InputError, Result, read_image, search

SHOWN = 6
UNCHECKED = [
    "  All resize methods give nearly the same pixels, so nothing here can check this answer:",
    "  a slight blur, gamma curve or JPEG save could hide in the difference.",
]


def read_tensor(path: Path, shape: str | None, dtype: str) -> Array:
    try:
        if shape is None:
            tensor = np.load(path, allow_pickle=False)
            if not isinstance(tensor, np.ndarray):
                raise InputError("expected one array (.npy), not an .npz archive")
            return tensor
        sizes = [int(part) for part in shape.split(",")]
        flat = np.fromfile(path, dtype=dtype)
    except InputError as error:
        raise InputError(f"{path}: {error}") from None
    except OSError as error:
        raise InputError(f"{path}: cannot read this tensor: {error.strerror or error}") from None
    except Exception:  # a damaged header can raise almost anything, for example tokenize.TokenError
        hint = (
            "not a .npy file of numbers; for a raw dump use --raw"
            if shape is None
            else f"bad shape {shape!r}"
        )
        raise InputError(f"{path}: cannot read this tensor: {hint}") from None
    if min(sizes) < 1 or np.prod(sizes, dtype=object) != flat.size:
        raise InputError(f"{path}: holds {flat.size} {dtype} values, which do not fill the shape {shape}")
    return flat.reshape(sizes)


def _geometry(fit: Fit, image: tuple[int, int]) -> str:
    g = fit.geometry
    name = "centre crop" if fit.resize == NO_RESIZE and min(g.offset) < 0 else g.name
    text = f"{name}: {image[0]}x{image[1]}"
    if g.box[2:] != image:
        text += f", cut {g.box[2]}x{g.box[3]} at ({g.box[0]}, {g.box[1]})"
    if g.size != g.box[2:]:
        text += f" -> {g.size[0]}x{g.size[1]}"
    if min(g.offset) < 0:
        text += f", crop at ({-g.offset[0]}, {-g.offset[1]})"
    if fit.padding:
        text += f", image at {g.offset}"
    return text


def _bars(fit: Fit, padding: list[float]) -> str:
    levels = [round(level) for level in padding]
    if max(abs(a - b) for a, b in zip(padding, levels, strict=True)) < 0.1 and len(set(levels)) == 1:
        return f"bars filled with pixel value {levels[0]}"
    values = [
        f"{round(p * (c.scale or 1.0) + c.offset, 5) + 0.0:.4g}"
        for p, c in zip(padding, fit.channels, strict=True)
    ]
    return f"bars filled after scaling, with tensor value {values[0] if len(set(values)) == 1 else values}"


def _repeats(order: str) -> bool:
    return any(order.count(color) > 1 for color in "RGB")


def _colors(order: str) -> str:
    if _repeats(order):
        return f"{order}: more than one channel holds the same color"
    if "?" in order:
        text = "cannot tell: some colors of this photo are alike or flat"
        return text if order == "???" else f"{order}, ? = {text}"
    names = {"R": "red", "G": "green", "B": "blue"}
    return f"{order} (channel 0 is {names[order[0]]})"


def report(result: Result, paint: bool) -> str:
    def color(code: str, text: str) -> str:
        return f"\x1b[{code}m{text}\x1b[0m" if paint else text

    count = len(result.fits)
    if not count:
        lines = [
            color("31;1", "NO MATCH") + f"  none of the {result.tried} recipes tried explains this tensor"
        ]
        error = result.nearest_error
        if result.unclear:
            lines.append(
                f"  {result.unclear} came within {CLOSE:.0f} of 255 gray levels, which proves nothing here:"
            )
            lines.append("  there is too little contrast or detail, or unlike methods come about as near.")
            lines.append("  Use a photo with more contrast and fine detail.")
        elif error is None or error > 255:
            lines.append(
                "  and nothing comes near. Is it the same image? A mirror or another crop also ends here."
            )
        else:
            lines.append(
                f"  The nearest is wrong by up to {error:.1f} of 255 gray levels, too far to name it."
            )
            lines.append("  Is there another step, such as a blur, a gamma curve or a second JPEG save?")
        return "\n".join(lines)
    if result.exact:
        head = color("32", "MATCH") + "  "
        head += "one recipe gives" if count == 1 else f"{count} recipes give"
        head += " every value of this tensor"
        head += (
            "" if result.dtype in ("float32", "float64") else f", to within the rounding of {result.dtype}"
        )
        head += "" if count == 1 else "; this image cannot tell them apart"
    else:
        head = color("33;1", "CLOSE") + "  no exact match, but "
        head += "one recipe is" if count == 1 else f"{count} recipes are"
        head += f" within {CLOSE:.0f} of 255 gray levels everywhere"
    lines = [head, ""]

    def row(label: str, values: list[str], warn: bool = False) -> None:
        for i, value in enumerate(values[:SHOWN]):
            word = label if i == 0 else "or"
            lines.append(
                f"  {word if i == 0 else word.rjust(8):<9} " + (color("33;1", value) if warn else value)
            )
        if len(values) > SHOWN:
            lines.append(f"            and {len(values) - SHOWN} more, see --json")

    first = min(result.fits, key=lambda fit: fit.rms_error)
    row("resize", list(dict.fromkeys(fit.resize for fit in result.fits)))
    row("geometry", list(dict.fromkeys(_geometry(fit, result.image_size) for fit in result.fits)))
    if first.padding:
        row("", [_bars(first, first.padding)])
    row("colors", list(dict.fromkeys(_colors(fit.order) for fit in result.fits)), _repeats(first.order))
    text, odd = describe(first.channels, 0.0 if result.exact else CLOSE)
    row("scaling", [text if result.exact else f"near {text}"], odd)
    row("layout", list(dict.fromkeys(fit.layout for fit in result.fits)), "reshaped" in first.layout)
    if first.image_read != "as stored":
        row("image", list(dict.fromkeys(fit.image_read for fit in result.fits)))
    if not result.exact:
        lines += [
            "",
            *(UNCHECKED if result.unchecked else []),
            "  The same code can round differently on another processor, with another library version,",
            "  or in half precision. The order of this list says nothing about which one is likelier.",
            f"  Tried with Pillow {PIL.__version__} and OpenCV {cv2.__version__} on {platform.machine()}.",
        ]
    return "\n".join(lines)


def _plain(text: object) -> str:
    """A file name can hold characters that control the terminal."""
    return "".join(c if c.isprintable() else repr(c)[1:-1] for c in str(text))


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        super().error(_plain(message))


def main(argv: list[str] | None = None) -> int:
    parser = _Parser(
        prog="prepsleuth",
        description="Find the preprocessing that turned an image into the tensor that a model received.",
        epilog="Exit code: 0 a recipe explains the tensor, 1 none does, 2 unusable files, 3 a bug.",
    )
    parser.add_argument("image", type=Path, help="the original image file")
    parser.add_argument("tensor", type=Path, help="the input tensor of the model, a .npy file")
    parser.add_argument(
        "--raw", metavar="SHAPE", help="the tensor is a raw dump of this shape, like 1,3,224,224"
    )
    parser.add_argument(
        "--dtype",
        default="float32",
        help="number type of a raw dump (default: float32)",
        choices=["float32", "float16", "float64", "uint8", "int8"],
    )
    parser.add_argument("--json", action="store_true", help="print one JSON object")
    parser.add_argument("--version", action="version", version=f"prepsleuth {__version__}")
    args = parser.parse_args(argv)
    try:
        result = search(read_image(args.image), read_tensor(args.tensor, args.raw, args.dtype))
    except InputError as error:
        print(f"prepsleuth: {_plain(error)}", file=sys.stderr)
        return 2
    if args.json:
        versions = {"prepsleuth": __version__, "pillow": PIL.__version__, "opencv": cv2.__version__}
        versions["processor"] = platform.machine()
        fits = [
            {
                **asdict(fit),
                "order": fit.order,
                "scaling": describe(fit.channels, 0.0 if result.exact else CLOSE)[0],
            }
            for fit in result.fits
        ]
        text = json.dumps({**asdict(result), "fits": fits, "versions": versions}, indent=2)
    else:
        text = report(result, sys.stdout.isatty() and "NO_COLOR" not in os.environ)
    try:
        print(text, flush=True)
    except BrokenPipeError:  # the reader, for example `head`, has closed the pipe
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    return 0 if result.fits else 1
