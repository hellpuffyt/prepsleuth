# prepsleuth

Your vision model works in training and gets worse in the app, because the app resizes, crops or normalizes
the image differently, and nothing tells you which step.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/deployed-dark.png">
  <img src="docs/images/deployed-light.png" width="550" alt="prepsleuth coffee.png deployed.npy prints: MATCH, one recipe gives every value of this tensor. Resize: OpenCV INTER_LINEAR on uint8. Geometry: stretch to the tensor size, 600x400 to 224x224. Colors: BGR. Scaling, highlighted: ImageNet mean and std in RGB order on BGR pixels. Layout: channels first.">
</picture>

Give prepsleuth the image and the tensor that the model received. It names the preprocessing that gives
exactly this tensor. If several fit, it lists them all. If none fits, it names none.

It needs no reference pipeline and does not load your model.

**Status: alpha. It has not been tried on a tensor from a real deployed app yet**, only on tensors that we made
with Pillow, OpenCV, PyTorch and torchvision.

## Install

You need Python 3.10 or later. It installs NumPy, Pillow and OpenCV. The package is not on PyPI.

```sh
git clone https://github.com/hellpuffyt/prepsleuth.git
cd prepsleuth
python3 -m venv .venv
. .venv/bin/activate
pip install .
```

On Windows, activate with `.venv\Scripts\activate`. OpenCV 5.1.0 has no ready-made package for macOS 14 or older.
There, `pip install --only-binary opencv-python-headless .` takes the newest version that has one.

## 60-second example

This makes two tensors from one photo, the way a training script and an app might do it:

```sh
python examples/make_tensors.py
prepsleuth examples/coffee.png deployed.npy
prepsleuth examples/coffee.png training.npy
```

The first command prints the picture above. The second shows what the model was trained on:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/training-dark.png">
  <img src="docs/images/training-light.png" width="780" alt="prepsleuth coffee.png training.npy prints: MATCH. Resize: Pillow BILINEAR. Geometry: shorter side to 256, then centre crop, 600x400 to 384x256, crop at (80, 16). Colors: RGB. Scaling: ImageNet mean and std in RGB order. Layout: channels first.">
</picture>

So the app has three bugs: another resize method, no crop, and red and blue swapped.

For your own model, save its input just before inference:

| Where | How |
|---|---|
| Python | `np.save("input.npy", x)`, for PyTorch `np.save("input.npy", x.numpy(force=True))` |
| C++, Swift, Kotlin | write the raw floats to a file, then `prepsleuth photo.jpg input.bin --raw 1,3,224,224` |

| Option | Meaning |
|---|---|
| `--raw SHAPE` | The tensor is a raw dump of this shape, not a `.npy` file. |
| `--dtype TYPE` | Number type of a raw dump. The default is `float32`. |
| `--json` | One JSON object with every recipe that fits and the library versions. |

| Exit code | Meaning |
|---|---|
| 0 | At least one recipe explains the tensor (`MATCH` or `CLOSE`). A `CLOSE` that nothing here can check also gives 0: read the warning, or `unchecked` in `--json`. |
| 1 | None does. |
| 2 | The files cannot be compared: unreadable, not 3 channels, several images, NaN. |
| 3 | prepsleuth itself failed. Please report it. |

## How it works

It runs the image through each known crop and resize method. For each result it solves the scale and offset of
every channel by least squares, which gives color order, mean and std without guessing them. Then it looks at
the largest error over all values, in gray levels from 0 to 255:

- **MATCH**: no value is off by more than 0.05, plus what the number type itself rounds away in half precision
  and integer tensors. PyTorch's own resizes were off by 0.0082 at most on the
  example photo, and the best wrong recipe in the benchmark below by 0.505 or more.
- **CLOSE**: no value is off by more than 2, and this photo has enough contrast and detail for that to mean
  something. The same code can round differently on another processor, with another library version, or in half
  precision. OpenCV's default resize differs by one gray level between 5.1 on arm64 and 5.1 on x86-64, and
  between 5.1 and 4.13. If several recipes are listed, the first is not the likeliest. The limits for `CLOSE`
  come from tests with only four photos. If the photo already has the size of the tensor, there is no resize
  method to compare with, and the report says that a slight blur or gamma curve could hide.
- **NO MATCH**: anything else. The nearest recipe is not named, because it can be the wrong one.

[docs/recipes.md](docs/recipes.md) lists every step that is tried.

## What it does not do

- **It knows only the steps on its list.** One extra step, such as a blur, a gamma curve, a mirror or a
  second JPEG save, gives `NO MATCH`, without telling you which step it was:

  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/nomatch-dark.png">
    <img src="docs/images/nomatch-light.png" width="695" alt="prepsleuth coffee.png blurred.npy prints: NO MATCH, none of the 918 recipes tried explains this tensor. The nearest is wrong by up to 32.6 of 255 gray levels, too far to name it. Is there another step, such as a blur, a gamma curve or a second JPEG save?">
  </picture>

- **The processor and the library versions count.** It uses your processor and the Pillow and OpenCV that you
  installed. For an exact answer, run it with the versions, and on the kind of processor, that made the tensor.
- **It reads the JPEG with your Pillow and OpenCV.** Another decoder, for example on a phone or a GPU, can give
  slightly other pixels, and then nothing fits. Use a PNG to take the decoder out of the question.
- **It does not know the resize code of iOS, Android, FFmpeg or NVIDIA libraries.**
- **"MATCH" says that a recipe gives this tensor, not that your code runs it.** Other code can do the same
  arithmetic.
- **Mean and std are one of many ways to write the same scaling.** It prints them for pixels divided by 255.
- **Only 3-channel images, one at a time.** No gray models, video, YUV buffers or CMYK.
- **It needs a good photo: colorful, with strong contrast and fine detail.** On a gray one it cannot tell the
  color order. On a dark or smooth one a blur or gamma curve changes so little that it could hide behind
  rounding, so an answer that would be `CLOSE` becomes `NO MATCH`. That also happens to some right answers.
- **Transparent images lose their transparency.** The colors are used as stored. An app that puts them on white
  first gets `NO MATCH`. [docs/recipes.md](docs/recipes.md) lists other common steps that are not tried.
- **It takes time.** The example takes about 2 seconds on an Apple laptop. A 12-megapixel photo can take a minute.
  Above 64 megapixels it refuses. A large tensor is slow too, and there is no limit for it: a tensor
  of 2048x2048 took 11 minutes of processor time and 4 GB of memory, with the small example photo.
- **It reads PNG, JPEG, WebP, BMP, GIF, TIFF and PPM.** Convert other formats, such as HEIC, AVIF or EPS, first.

## Comparison with neighbours

Checked on 24 December 2026.

| Tool | What it does | Difference |
|---|---|---|
| [ML-EXray](https://github.com/hangqiu/ML-EXray) (2021) | Logs a model on the device and compares it with a reference pipeline, layer by layer. Has checks for channel order, rotation and value range | You need a correct reference and a suspicion to check. It looks at the whole model, prepsleuth only at its input. |
| [SysNoise](https://arxiv.org/abs/2307.00280) (2023) | Measures how much such differences hurt more than 20 models | It does not say which difference you have. |
| Comparing both pipelines step by step | Finds any difference, also in steps that prepsleuth does not know | You need to run and stop both. If you can, do that. |

prepsleuth is for the case where one side is compiled, in another language or not yours, but uses the same
well-known resize methods.

The problem itself is well documented:
[a 112x112 model scored differently because OpenCV does not antialias](https://forum.opencv.org/t/anti-aliased-downscaling-in-opencv-for-ml-preprocessing-is-it-possible/17419),
[PyTorch transforms rebuilt in C++ gave other predictions](https://github.com/opencv/opencv/issues/22134),
[resizing a tensor is not the same as resizing a PIL image](https://github.com/pytorch/vision/issues/2950).

## Tests

```sh
pip install -e '.[dev]'
pytest
```

The tests make tensors by calling Pillow and OpenCV directly, and check that blurred, mirrored, shifted and
otherwise changed images get no name. With PyTorch installed, PyTorch checks the methods that prepsleuth
rewrites, and the usual torchvision pipeline. CI is set up for Linux, macOS and Windows.

Two checks can be repeated with the photo in this repository:

```sh
python tools/benchmark.py examples/coffee.png
pip install torch torchvision
python tools/pytorch_check.py examples/coffee.png
```

On 24 December 2026, with Pillow 13.0.0, OpenCV 5.1.0, PyTorch 2.16.0 and torchvision 0.29.2 on an Apple laptop:

- 27 hidden recipes, one for each resize method: 22 found as the only answer, 5 in a tie, 0 missed. The
  benchmark makes these tensors with prepsleuth's own code, so it shows that recipes can be told apart. It
  cannot show that a resize is written wrongly.
- 8 tensors made another way (blur, gamma, mirror, noise and so on): 0 explained.
- 300 torchvision pipelines (`Resize`, `CenterCrop`, `ToTensor`, `Normalize`) at random sizes: 0 missed. This
  is the independent check: torchvision makes the tensors.

These are tests on one photo with pipelines that we chose. They do not say how often prepsleuth finds the
answer in real apps.

## Licence

[MIT](LICENSE). The photo `examples/coffee.png` is by Rachel Michetti, released under CC0, from scikit-image.
