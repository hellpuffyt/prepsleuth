import json
import subprocess
import sys

import cv2
import numpy as np
import pytest
from conftest import imagenet
from PIL import Image

from prepsleuth.cli import main

SIZE = 64


@pytest.fixture
def files(photo, tmp_path):
    Image.fromarray(photo).save(tmp_path / "photo.png")
    np.save(tmp_path / "t.npy", imagenet(cv2.resize(photo, (SIZE, SIZE))[:, :, ::-1]))
    return tmp_path


def test_match(files, capsys):
    assert main([str(files / "photo.png"), str(files / "t.npy")]) == 0
    text = capsys.readouterr().out
    assert text.startswith("MATCH  one recipe")
    assert "ImageNet mean and std in RGB order on BGR pixels" in text


def test_json(files, capsys):
    assert main([str(files / "photo.png"), str(files / "t.npy"), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["exact"] is True
    assert [fit["resize"] for fit in data["fits"]] == ["OpenCV INTER_LINEAR on uint8"]
    assert data["versions"]["pillow"]


def test_no_match_names_nothing(files, capsys):
    np.save(files / "t.npy", np.random.default_rng(0).normal(size=(3, SIZE, SIZE)))
    assert main([str(files / "photo.png"), str(files / "t.npy")]) == 1
    text = capsys.readouterr().out
    assert text.startswith("NO MATCH")
    assert "Pillow" not in text
    assert "OpenCV" not in text


def test_raw_dump(files, capsys):
    np.load(files / "t.npy").tofile(files / "t.bin")
    assert main([str(files / "photo.png"), str(files / "t.bin"), "--raw", "1,3,64,64"]) == 0
    assert main([str(files / "photo.png"), str(files / "t.bin"), "--raw", "1,3,64,65"]) == 2
    assert "do not fill the shape" in capsys.readouterr().err


def test_pickled_tensor_is_refused(files, capsys):
    np.save(files / "t.npy", np.array([{}], dtype=object), allow_pickle=True)
    assert main([str(files / "photo.png"), str(files / "t.npy")]) == 2
    assert "cannot read this tensor" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["missing.png", "t.npy"])
def test_unreadable_image(files, name, capsys):
    assert main([str(files / name), str(files / "t.npy")]) == 2
    assert "cannot read this image" in capsys.readouterr().err


@pytest.mark.parametrize(("applied", "words"), [(True, "applied"), (False, "ignored")])
def test_exif_rotation(files, photo, capsys, applied, words):
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.fromarray(photo).save(files / "phone.png", exif=exif)
    seen = np.rot90(photo, -1) if applied else photo
    np.save(files / "t.npy", imagenet(cv2.resize(np.ascontiguousarray(seen), (SIZE, SIZE))))
    assert main([str(files / "phone.png"), str(files / "t.npy")]) == 0
    assert f"EXIF rotation {words}" in capsys.readouterr().out


def run(*arguments, **options):
    """The real program, because the exit code of a crash is only visible from outside."""
    command = [sys.executable, "-m", "prepsleuth", *map(str, arguments)]
    return subprocess.run(command, stderr=subprocess.PIPE, text=True, check=False, **options)


def test_corrupt_header_is_not_reported_as_no_match(files):
    (files / "bad.npy").write_bytes(b"\x93NUMPY\x01\x00\x10\x00{garbage((((((((")
    done = run(files / "photo.png", files / "bad.npy")
    assert done.returncode == 2
    assert "cannot read this tensor" in done.stderr
    assert "Traceback" not in done.stderr


def test_a_crash_has_its_own_exit_code(files):
    code = (
        "import sys, prepsleuth.search as s, prepsleuth.__main__ as m\n"
        "s.views = None\n"
        f"sys.argv = ['prepsleuth', {str(files / 'photo.png')!r}, {str(files / 't.npy')!r}]\n"
        "sys.exit(m.main())"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 3
    assert "TypeError" in done.stderr


def test_control_characters_in_a_file_name_are_escaped(files):
    done = run(files / "photo.png", "no\x1b[31m\nfile.npy")
    assert done.returncode == 2
    assert "no\\x1b[31m\\nfile.npy" in done.stderr
    assert "\x1b" not in done.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="needs a pipe that closes early")
def test_closed_pipe_is_quiet(files):
    command = f'"{sys.executable}" -m prepsleuth "{files}/photo.png" "{files}/t.npy" | true'
    done = subprocess.run(["bash", "-c", command], capture_output=True, text=True, check=False)
    assert done.stderr == ""


def test_large_image_is_refused(files, capsys):
    Image.new("L", (10_000, 7_000)).save(files / "large.png")
    assert main([str(files / "large.png"), str(files / "t.npy")]) == 2
    assert "megapixels" in capsys.readouterr().err


def test_close_names_the_causes_and_no_favorite(files, photo, capsys):
    rounded = np.floor(cv2.resize(photo.astype(np.float32), (SIZE, SIZE)))
    np.save(files / "t.npy", imagenet(rounded))
    assert main([str(files / "photo.png"), str(files / "t.npy")]) == 0
    text = capsys.readouterr().out
    assert text.startswith("CLOSE")
    assert "processor" in text
    assert "order of this list says nothing" in text
    assert text.index("INTER_LINEAR on uint8") < text.index("INTER_LINEAR on float32")
