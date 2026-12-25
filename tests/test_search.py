"""The tensors are made by calling Pillow and OpenCV here, not with the recipes of the package."""

import random

import cv2
import numpy as np
import pytest
from conftest import MEAN, STD, imagenet, sleuth
from PIL import Image

from prepsleuth.scaling import describe
from prepsleuth.search import CLOSE, Channel, InputError

SIZE = 64


def pillow(image, size, method=Image.Resampling.BILINEAR):
    return np.asarray(Image.fromarray(image).resize(size, method))


@pytest.mark.parametrize("method", list(Image.Resampling), ids=lambda m: m.name)
def test_every_pillow_method_is_named(photo, method):
    result = sleuth(photo, imagenet(pillow(photo, (SIZE, SIZE), method)))
    assert result.exact
    assert f"Pillow {method.name}" in [fit.resize for fit in result.fits]
    assert len(result.fits) == 1 or method == Image.Resampling.NEAREST


@pytest.mark.parametrize("kind", ["uint8", "float32"])
@pytest.mark.parametrize("name", ["INTER_LINEAR", "INTER_CUBIC", "INTER_AREA", "INTER_LANCZOS4"])
def test_every_opencv_method_is_named(photo, name, kind):
    pixels = cv2.resize(photo.astype(kind), (SIZE, SIZE), interpolation=getattr(cv2, name))
    result = sleuth(photo, imagenet(pixels))
    assert result.exact
    assert [fit.resize for fit in result.fits] == [f"OpenCV {name} on {kind}"]


def test_same_pixels_from_two_methods_are_both_listed(photo):
    result = sleuth(photo, imagenet(pillow(photo, (SIZE, SIZE), Image.Resampling.NEAREST)))
    assert {"Pillow NEAREST", "OpenCV INTER_NEAREST_EXACT on uint8"} <= {fit.resize for fit in result.fits}


@pytest.mark.parametrize("side", [64, 73, 100, 120])
def test_shorter_side_and_centre_crop(photo, side):
    w = side * 180 // 120
    pixels = pillow(photo, (w, side)) if side != 120 else photo
    x, y = (w - SIZE) // 2, (side - SIZE) // 2
    result = sleuth(photo, imagenet(pixels[y : y + SIZE, x : x + SIZE]))
    assert result.exact
    assert (w, side) in {fit.geometry.size for fit in result.fits}
    assert (-x, -y) in {fit.geometry.offset for fit in result.fits}


def test_portrait_and_a_target_that_is_not_square(photo):
    image = np.ascontiguousarray(photo.transpose(1, 0, 2))  # 120x180
    result = sleuth(image, imagenet(pillow(image, (72, 108))[10:98, 4:68]))
    assert result.exact
    assert result.fits[0].geometry.size == (72, 108)


def test_letterbox_and_its_bars(photo):
    canvas = np.full((96, 96, 3), 114, np.uint8)
    canvas[16:80] = cv2.resize(photo, (96, 64))
    (fit,) = sleuth(photo, (canvas / 255).astype(np.float32)).fits
    assert (fit.geometry.name, fit.geometry.offset) == ("letterbox, centred", (0, 16))
    assert fit.padding == pytest.approx([114] * 3, abs=0.01)


def test_letterbox_with_dirty_bars_is_not_explained(photo):
    canvas = np.full((96, 96, 3), 114, np.uint8)
    canvas[16:80] = cv2.resize(photo, (96, 64))
    canvas[3, 3] = 0
    assert not sleuth(photo, (canvas / 255).astype(np.float32)).fits


def test_centre_square_then_resize(photo):
    result = sleuth(photo, imagenet(pillow(photo[:, 30:150], (SIZE, SIZE))))
    assert result.exact
    assert result.fits[0].geometry.box == (30, 0, 120, 120)


@pytest.mark.parametrize("dtype", ["float64", "float32", "float16", "uint8", "int8"])
def test_types_of_tensor(photo, dtype):
    pixels = cv2.resize(photo, (SIZE, SIZE)).astype(np.int64)
    result = sleuth(photo, (pixels - 128 if dtype == "int8" else pixels).astype(dtype))
    assert result.exact
    assert "OpenCV INTER_LINEAR on uint8" in [fit.resize for fit in result.fits]


def test_quantized_tensor(photo):
    """Half a step of the tensor is worth a whole gray level here, and must not count as an error."""
    pixels = cv2.resize(photo, (SIZE, SIZE))
    result = sleuth(photo, np.rint(pixels / 2.0 - 64).astype(np.int8))
    assert result.exact
    assert "OpenCV INTER_LINEAR on uint8" in [fit.resize for fit in result.fits]


def test_color_order_and_layout(photo):
    pixels = cv2.resize(photo, (SIZE, SIZE))[:, :, ::-1]
    (fit,) = sleuth(photo, pixels.astype(np.float32)).fits
    assert (fit.order, fit.layout) == ("BGR", "channels last")


def test_reshape_instead_of_transpose(photo):
    pixels = (cv2.resize(photo, (SIZE, SIZE)) / 255).astype(np.float32)
    (fit,) = sleuth(photo, pixels.reshape(3, SIZE, SIZE)).fits
    assert fit.layout == "channels last, reshaped instead of transposed"


def test_gray_photo_says_that_the_order_is_unknown(photo):
    gray = np.repeat(photo[:, :, 1:2], 3, axis=2)
    result = sleuth(gray, imagenet(cv2.resize(gray, (SIZE, SIZE))))
    assert result.exact
    assert result.fits[0].order == "???"


def test_a_photo_without_blue(photo):
    image = photo.copy()
    image[:, :, 2] = 0
    result = sleuth(image, imagenet(cv2.resize(image, (SIZE, SIZE))))
    assert result.exact
    assert result.fits[0].order == "RG?"


@pytest.mark.parametrize("level", [0, 9])
def test_a_photo_of_one_color_explains_nothing(photo, level):
    """The rounding noise of a resized flat image must not be scaled up until it fits."""
    assert not sleuth(np.full_like(photo, level), imagenet(cv2.resize(photo, (SIZE, SIZE)))).fits


def test_a_photo_without_blue_does_not_explain_a_tensor_with_blue(photo):
    image = photo.copy()
    image[:, :, 2] = 9
    pixels = cv2.resize(image, (SIZE, SIZE))
    pixels[:, :, 2] = np.random.default_rng(0).integers(0, 255, (SIZE, SIZE))
    assert not sleuth(image, imagenet(pixels)).fits


def test_bars_added_after_scaling(photo):
    pixels = imagenet(cv2.resize(photo, (96, 64)))
    (fit,) = sleuth(photo, np.pad(pixels, ((0, 0), (0, 0), (16, 16), (0, 0)))).fits
    values = [p * c.scale + c.offset for p, c in zip(fit.padding, fit.channels, strict=True)]
    assert values == pytest.approx([0] * 3, abs=1e-5)


def test_a_flat_photo_ties_instead_of_guessing():
    """A plain ramp looks the same after many methods, so many must be listed."""
    ramp = np.tile(np.arange(0, 180, dtype=np.uint8)[None, :, None], (120, 1, 3))
    result = sleuth(ramp, imagenet(pillow(ramp, (90, 60))))
    assert len({fit.resize for fit in result.fits}) > 1


@pytest.mark.parametrize("rounding", [np.rint, np.floor, np.ceil], ids=["nearest", "down", "up"])
def test_other_rounding_is_close_and_not_exact(photo, rounding):
    """OpenCV 5.1 and 4.x differ by one gray level in INTER_LINEAR on uint8, mostly in one direction."""
    result = sleuth(photo, imagenet(rounding(cv2.resize(photo.astype(np.float32), (SIZE, SIZE)))))
    assert not result.exact
    assert {fit.resize for fit in result.fits} == {
        "OpenCV INTER_LINEAR on float32",
        "OpenCV INTER_LINEAR on uint8",
        "OpenCV INTER_LINEAR_EXACT on uint8",
    }


def blur(photo):
    return cv2.resize(cv2.GaussianBlur(photo, (0, 0), 1), (SIZE, SIZE))


def gamma(photo):
    return 255 * (cv2.resize(photo, (SIZE, SIZE)) / 255) ** (1 / 1.8)


def shifted_crop(photo):
    return pillow(photo, (108, 72))[5 : 5 + SIZE, 22 : 22 + SIZE]


def mirrored(photo):
    return cv2.resize(photo, (SIZE, SIZE))[:, ::-1]


def other_photo(photo):
    return cv2.resize(photo[:, 60:], (SIZE, SIZE))


def noise(photo):
    return cv2.resize(photo, (SIZE, SIZE)) + np.random.default_rng(0).normal(0, 1, (SIZE, SIZE, 3))


def saved_again(photo):
    data = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
    return cv2.resize(cv2.imdecode(data, cv2.IMREAD_COLOR), (SIZE, SIZE))


def one_wrong_pixel(photo):
    pixels = cv2.resize(photo, (SIZE, SIZE)).astype(np.float64)
    pixels[30, 30] += 3
    return pixels


@pytest.mark.parametrize(
    "step", [blur, gamma, shifted_crop, mirrored, other_photo, noise, saved_again, one_wrong_pixel]
)
def test_steps_outside_the_list_get_no_name(photo, step):
    result = sleuth(photo, imagenet(step(photo)))
    assert not result.fits
    assert result.nearest_error is None or result.nearest_error > 2


@pytest.mark.parametrize(
    ("mean", "std", "factor", "flip", "words", "odd"),
    [
        (
            (0.485, 0.456, 0.406),
            (0.229, 0.224, 0.225),
            1 / 255,
            False,
            "ImageNet mean and std in RGB order",
            False,
        ),
        (
            (0.485, 0.456, 0.406),
            (0.229, 0.224, 0.225),
            1 / 255,
            True,
            "ImageNet mean and std in RGB order on BGR pixels",
            True,
        ),
        (
            (0.485, 0.456, 0.406),
            (0.229, 0.224, 0.225),
            1,
            False,
            "ImageNet mean and std in RGB order, but the pixels were never divided by 255",
            True,
        ),
        ((0, 0, 0), (1, 1, 1), 1 / 255**2, False, "0 to 1, but divided by 255 twice", True),
        ((0, 0, 0), (1, 1, 1), 1, True, "0 to 255, not scaled", False),
        ((0.5,) * 3, (0.5,) * 3, 1 / 255, False, "-1 to 1 (mean 0.5, std 0.5)", False),
        (
            (103.939, 116.779, 123.68),
            (1, 1, 1),
            1,
            True,
            "Caffe mean (123.68, 116.779, 103.939; no std) in BGR order",
            False,
        ),
    ],
)
def test_scaling_in_words(photo, mean, std, factor, flip, words, odd):
    pixels = cv2.resize(photo, (SIZE, SIZE))[:, :, :: -1 if flip else 1]
    (fit,) = sleuth(photo, ((pixels * factor - mean) / std).astype(np.float32)).fits
    assert describe(fit.channels) == (words, odd)


def test_unknown_mean_and_std_are_measured(photo):
    pixels = cv2.resize(photo, (SIZE, SIZE)) / 255
    (fit,) = sleuth(photo, ((pixels - 0.44) / 0.2).astype(np.float32)).fits
    text, odd = describe(fit.channels)
    assert text.startswith("mean (0.4400, 0.4400, 0.4400), std (0.2000, 0.2000, 0.2000)")
    assert not odd


@pytest.mark.parametrize(
    ("tensor", "message"),
    [
        (np.zeros((2, 3, 64, 64)), "holds 2 images"),
        (np.zeros((1, 64, 64)), "3 color channels"),
        (np.zeros((3, 8, 8)), "too small"),
        (np.ones((3, 64, 64)), "constant"),
        (np.full((3, 64, 64), np.nan), "NaN"),
        (np.full((3, 64, 64), "a"), "expected numbers"),
    ],
)
def test_tensors_that_cannot_be_judged(photo, tensor, message):
    with pytest.raises(InputError, match=message):
        sleuth(photo, tensor)


@pytest.mark.parametrize("crop", [False, True])
@pytest.mark.parametrize("swap", [False, True])
def test_opencv_blob(photo, crop, swap):
    """cv2.dnn.blobFromImage does resize, crop, color order and scaling in one call."""
    bgr = np.ascontiguousarray(photo[:, :, ::-1])
    blob = cv2.dnn.blobFromImage(bgr, 1 / 255, (70, 64), swapRB=swap, crop=crop)
    result = sleuth(photo, blob)
    assert result.exact or crop  # with crop, OpenCV 5.1 rounds its scale factor to float32
    assert "OpenCV INTER_LINEAR on uint8" in [fit.resize for fit in result.fits]
    name = "shorter side to 64, then centre crop" if crop else "stretch to the tensor size"
    assert {(fit.geometry.name, fit.order) for fit in result.fits} == {(name, "RGB" if swap else "BGR")}


def test_crops_of_many_sizes(photo):
    """Odd and even leftovers: the crop can start half a pixel to either side."""
    pick = random.Random(0)
    for _ in range(40):
        w, h, side = pick.randint(70, 180), pick.randint(70, 120), pick.randint(SIZE, 110)
        image = np.ascontiguousarray(photo[:h, :w])
        size = (side * w // h, side) if w >= h else (side, side * h // w)
        x, y = round((size[0] - SIZE) / 2), round((size[1] - SIZE) / 2)
        result = sleuth(image, imagenet(pillow(image, size)[y : y + SIZE, x : x + SIZE]))
        assert result.exact, (w, h, side)
        assert size in {fit.geometry.size for fit in result.fits}, (w, h, side)


def test_letterboxes_of_many_sizes(photo):
    """The usual way of YOLO models: rounded size, bars of 114, half of the bars on each side."""
    pick = random.Random(0)
    for _ in range(40):
        w, h = pick.randint(40, 180), pick.randint(40, 120)
        image = np.ascontiguousarray(photo[:h, :w])
        scale = min(96 / w, 96 / h)
        size = round(w * scale), round(h * scale)
        x, y = round((96 - size[0]) / 2 - 0.1), round((96 - size[1]) / 2 - 0.1)
        canvas = np.full((96, 96, 3), 114, np.uint8)
        canvas[y : y + size[1], x : x + size[0]] = cv2.resize(image, size)
        result = sleuth(image, (canvas / 255).astype(np.float32))
        assert result.exact, (w, h)
        assert (size, (x, y)) in {(fit.geometry.size, fit.geometry.offset) for fit in result.fits}, (w, h)


def test_the_order_of_the_statistics_is_named_on_a_gray_photo(photo):
    gray = np.repeat(photo[:, :, 1:2], 3, axis=2)
    pixels = cv2.resize(gray, (SIZE, SIZE)) / 255
    for mean, std, order in ((MEAN, STD, "RGB"), (MEAN[::-1], STD[::-1], "BGR")):
        (fit,) = sleuth(gray, ((pixels - mean) / std).astype(np.float32)).fits
        assert describe(fit.channels) == (f"ImageNet mean and std in {order} order", False)


def test_statistics_that_contradict_the_known_colors_are_reported(photo):
    """The photo has no blue, but red and green show that the tensor is BGR and its statistics are RGB."""
    image = photo.copy()
    image[:, :, 2] = 0
    (fit,) = sleuth(image, imagenet(cv2.resize(image, (SIZE, SIZE))[:, :, ::-1])).fits
    assert fit.order == "?GR"
    assert describe(fit.channels) == ("ImageNet mean and std in RGB order on ?GR pixels", True)


@pytest.mark.parametrize("divisor", [4, 8, 16, 32])
@pytest.mark.parametrize("step", [blur, gamma, shifted_crop])
def test_a_dark_photo_gets_no_wrong_name(photo, step, divisor):
    """With little contrast, another step can stay within CLOSE of a wrong recipe."""
    dark = photo // divisor + 8
    assert not sleuth(dark, imagenet(step(dark))).fits


def test_a_slight_blur_is_not_taken_for_rounding(photo):
    """The contrast is high enough here, but the other methods do not fit clearly worse."""
    dim = photo // 3 + 8
    slight = cv2.resize(cv2.GaussianBlur(dim, (0, 0), 0.4), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    result = sleuth(dim, imagenet(slight))
    assert not result.fits and result.unclear


def test_a_smooth_photo_gets_no_list_of_unlike_methods():
    x, y = np.meshgrid(np.linspace(20, 230, 180), np.linspace(0, 1, 120))
    smooth = np.dstack([x, x[:, ::-1], 40 + 150 * y]).astype(np.uint8)
    assert not sleuth(smooth, imagenet(blur(smooth))).fits


@pytest.mark.parametrize("shape", [(3, 20000), (20000, 3)])
def test_extreme_shapes_are_refused(photo, shape):
    with pytest.raises(InputError, match="times as long"):
        sleuth(np.zeros((*shape, 3), np.uint8), imagenet(cv2.resize(photo, (SIZE, SIZE))))


def test_unknown_statistics_are_marked_only_when_the_fit_is_not_exact():
    channels = [Channel(color, 1 / 100, -1.0) for color in "RGB"]
    assert describe(channels)[1] is False
    assert describe(channels, CLOSE)[1] is True


@pytest.mark.parametrize("sigma", [0.45, 1])
def test_a_blur_without_a_resize_is_not_explained(photo, sigma):
    assert not sleuth(photo, imagenet(cv2.GaussianBlur(photo, (0, 0), sigma))).fits
