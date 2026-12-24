"""Run prepsleuth on real tensors and draw its real output as PNG files.

python tools/screenshots.py            # macOS: uses the Menlo font that comes with the system

Every line in a picture is what the program printed in that run.
"""

import os
import pty
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "docs" / "images"
FONT = "/System/Library/Fonts/Menlo.ttc"
THEMES = {
    "dark": {
        "back": "#0d1117",
        "text": "#e6edf3",
        "31;1": "#ff7b72",
        "33;1": "#e3b341",
        "32": "#7ee787",
        "2": "#9198a1",
    },
    "light": {
        "back": "#ffffff",
        "text": "#1f2328",
        "31;1": "#cf222e",
        "33;1": "#7d4e00",
        "32": "#116329",
        "2": "#59636e",
    },
}


def capture(command):
    """Run one shell command in a pseudo-terminal, so it prints in color, and return its output."""
    chunks = []

    def read(fd):
        chunks.append(os.read(fd, 65536))
        return chunks[-1]

    pty.spawn(["sh", "-c", command], read)
    output = b"".join(chunks).decode().replace("\r\n", "\n").replace("^D\b\b", "").rstrip("\n")
    return [f"$ {command}", *output.split("\n")]


def draw(lines, target, theme, scale=2, size=None):
    """Draw at double size. With `size`, center the text on a canvas of exactly that size."""
    colors = THEMES[theme]
    regular, bold = (ImageFont.truetype(FONT, 14 * scale, index=i) for i in (0, 1))
    advance, line_height, margin = regular.getlength("M"), 21 * scale, 20 * scale
    plain = [re.sub(r"\x1b\[[\d;]*m", "", line) for line in lines]
    width = int(max(map(len, plain)) * advance) + 2 * margin
    height = len(lines) * line_height + 2 * margin
    image = Image.new("RGB", size or (width, height), colors["back"])
    pen = ImageDraw.Draw(image)
    left, y = margin, margin
    if size:
        pen.text((60, 60), "prepsleuth", font=ImageFont.truetype(FONT, 84, index=1), fill=colors["text"])
        pen.text(
            (62, 172),
            "Which preprocessing made this tensor?",
            font=ImageFont.truetype(FONT, 36),
            fill=colors["2"],
        )
        left, y = 62, 280
    for line in lines:
        x, color = left, colors["text"]
        for part in re.split(r"(\x1b\[[\d;]*m)", line):
            if part.startswith("\x1b"):
                color = colors.get(part[2:-1], colors["text"])
            elif part:
                pen.text((x, y), part, font=bold if line.startswith("$ ") else regular, fill=color)
                x += len(part) * advance
        assert not size or x <= size[0] - 40, line
        y += line_height
    image.save(target, optimize=True)


def main():
    shutil.copy(ROOT / "examples" / "coffee.png", "coffee.png")
    shutil.copytree(ROOT / "examples", "examples")
    subprocess.run([sys.executable, "examples/make_tensors.py"], check=True)
    blurred = cv2.GaussianBlur(cv2.imread("coffee.png"), (0, 0), 1)
    np.save("blurred.npy", np.float32(cv2.resize(blurred, (224, 224)) / 255))

    shots = {
        "deployed": capture("prepsleuth coffee.png deployed.npy"),
        "training": capture("prepsleuth coffee.png training.npy"),
        "nomatch": capture("prepsleuth coffee.png blurred.npy"),
    }
    for name, lines in shots.items():
        text = "\n".join(lines)
        assert "MATCH" in text and str(Path.home()) not in text and tempfile.gettempdir() not in text, text
        for theme in THEMES:
            draw(lines, IMAGES / f"{name}-{theme}.png", theme)
    draw(shots["deployed"], IMAGES / "social-preview.png", "dark", scale=1.55, size=(1280, 640))


if __name__ == "__main__":
    IMAGES.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        os.chdir(directory)
        main()
