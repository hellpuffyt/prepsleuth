"""PyTorch is the judge here: the package writes these methods itself and must not trust itself."""

import pytest
from conftest import imagenet, sleuth

torch = pytest.importorskip("torch")

CASES = {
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


@pytest.mark.parametrize("size", [(64, 64), (75, 61), (58, 87)])  # 58 and 87: where float32 counts
@pytest.mark.parametrize("name", CASES)
def test_pytorch_agrees(photo, name, size):
    image = torch.from_numpy(photo.copy()).permute(2, 0, 1)[None].float()
    pixels = torch.nn.functional.interpolate(image, size, **CASES[name])[0].permute(1, 2, 0).numpy()
    result = sleuth(photo, imagenet(pixels))
    assert result.exact
    assert name in [fit.resize for fit in result.fits]


def test_torchvision_on_uint8_is_at_least_close(photo):
    v2 = pytest.importorskip("torchvision.transforms.v2")
    image = torch.from_numpy(photo.copy()).permute(2, 0, 1)
    pixels = v2.functional.resize(image, [64, 64], antialias=True).permute(1, 2, 0).numpy()
    assert "Pillow BILINEAR" in [fit.resize for fit in sleuth(photo, imagenet(pixels)).fits]
