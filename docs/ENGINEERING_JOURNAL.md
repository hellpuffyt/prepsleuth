# Engineering journal

Decisions, rejected approaches and evidence for version 0.1.0, 24 December 2026.

## 1. Is there room for this tool?

Searched on the day the work started: GitHub repositories and code, PyPI, npm, crates.io and the web.

- GitHub repository searches, as separate words: preprocessing mismatch image; preprocessing parity image;
  preprocessing parity onnx; identify preprocessing tensor; preprocessing skew vision; infer preprocessing
  image model; resize parity opencv pillow; preprocessing debugger vision; preprocessing fingerprint image;
  preprocessing diff tensor; preprocessing drift image. No hit identifies a recipe. The nearest was a CUDA
  library with parity checks for its own kernels.
- GitHub code searches for `guess_preprocessing`, `infer_preprocessing` and `identify_preprocessing`: other
  fields, such as gene expression, judging by the names of the repositories and files. They were not opened.
- Three web searches for a tool that finds the preprocessing from image and tensor: advice to compare by hand,
  and checks inside single projects.
- ML-EXray's `Assertions.py` was read. It compares two tensors after a channel order that the user gives,
  after rotations, and after normalizing both. It needs the reference tensor and names no resize method.
- An open proposal in `morluto/rea` (issue 3637) wants to read mean and std out of a model file. That is
  another source of the same fact, and it cannot see what the app does before the model.
- No package named `prepsleuth` was on PyPI, npm or crates.io.

A search cannot prove that nothing exists. GitHub search is weak on descriptions.

## 2. First proof: can the resize methods be told apart?

Four photos were resized to 224x224 with every method, and all pairs were compared. The smallest "largest
difference" on `coffee.png`, in gray levels:

```text
max 0.0000  Pillow NEAREST              | OpenCV INTER_NEAREST_EXACT on uint8
max 0.4998  OpenCV INTER_AREA on uint8  | OpenCV INTER_AREA on float32
max 0.7817  OpenCV INTER_LINEAR_EXACT   | OpenCV INTER_LINEAR on float32
max 0.9534  Pillow BILINEAR             | float bilinear, antialias=True
```

So an error limit far below 0.5 tells them apart, apart from one true tie. That made an exact match the
centre of the tool, in place of a ranking.

Then tensors that no recipe made were tried. One of them, a blur followed by OpenCV's bilinear resize, came
nearest to antialiased bilinear, which is wrong. **So the nearest recipe is never named.**

## 3. PyTorch as an independent judge

The first version took most of PyTorch's methods to be the same as OpenCV's and Pillow's. Four photos were
resized with nine modes of PyTorch 2.16.0:

- `nearest` and `nearest-exact` picked other pixels for some sizes, because PyTorch multiplies in float32.
- `area` was up to 46 levels away from everything. It is a plain mean over whole pixels.
- The other six modes agreed to within 0.011 levels. `tools/pytorch_check.py` repeats this.

`nearest`, `nearest-exact` and `area` were added. `tests/test_torch.py` keeps PyTorch as the judge.

## 4. Library versions

The same photo resized by OpenCV 4.11, 4.12, 4.13 and 5.1 (macOS, arm64):

- `INTER_LINEAR` on uint8, the default: the 4.x versions agree. 5.1 differs by one level, in up to 22 % of
  the values.
- `INTER_NEAREST_EXACT`: 5.1 picks other pixels than 4.11 in up to 16 % of the values.
- `INTER_CUBIC`, `INTER_AREA` and `INTER_LANCZOS4`: no difference from 4.11 to 5.1 that matters.
- Pillow 11.0 and 13.0: the six methods that both have are identical.

The first limit for `CLOSE` was 1.05 levels. It lost the right answer for a tensor from the other OpenCV,
because the difference goes in one direction and moves the fitted offset. The limit is now 2, and the report
prints the versions.

## 5. Decisions

| Question | Decision |
|---|---|
| Guess mean and std from a list | Rejected. Least squares gives scale and offset for any values. The list only gives them a name |
| Name the nearest recipe with a warning | Rejected, see section 2 |
| A synthetic test image that separates recipes | Left out. A normal photo already separates them |
| Take PyTorch as a dependency | Rejected: hundreds of megabytes for five short functions |
| Compare against the expected recipe | Left out. Running it on both tensors shows the same |
| Try every N with every method | Rejected as too slow. See docs/recipes.md for what this can miss |
| Lowest versions | NumPy 2.0 and OpenCV 4.11. OpenCV 4.10 was tried and cannot be imported with NumPy 2 on Python 3.10 |

## 6. Tests

```text
macOS arm64, Python 3.12, NumPy 2.5.5, Pillow 13.0.0, OpenCV 5.1.0, PyTorch 2.16.0   150 passed
macOS arm64, Python 3.15, the same without PyTorch                                   104 passed, 1 skipped
macOS arm64, Python 3.10, NumPy 2.0.0, Pillow 11.0.0, OpenCV 4.11.0                  117 passed, 1 skipped
Linux arm64 (container), Python 3.12, the same versions as the first line            104 passed, 1 skipped
macOS x86-64 build on arm64 (Rosetta), Python 3.12, the same versions                104 passed, 1 skipped
```

The lines with 104 were run before the changes of section 11, which added 15 tests. The others were run after
them. The skipped file needs PyTorch. Pillow 11 has two resize methods fewer, so two tests fewer.

Eleven bugs were put into a copy of the code on purpose. The tests caught ten. The eleventh, a float32
conversion that NumPy 2 does anyway, changes nothing.

Linux x86-64, real Intel hardware and Windows have not been run yet.

## 7. A false answer, found by trying to break it

A photo of one flat color "matched" an unrelated tensor in 109 ways. A float resize leaves rounding noise of
about a millionth of a level on a flat image, and a scale that is large enough turns that into anything. Now
the error must also be small next to the variation of the color itself. The same check stops a photo without
blue from explaining a tensor that has blue. Three tests hold this.

## 8. A missed answer, found with pipelines that we did not write

The first benchmark missed nothing. Then torchvision's own `Resize(256), CenterCrop(224)` on a 640x427 photo
gave `NO MATCH`. The benchmark had used a photo with even sizes only.

To save time, a quick first pass ranks every N, and it looked at one of up to eight ways to round the crop. When the space
left over is odd, that crop is one pixel off, and the right N fell to sixth place. At random sizes 9 of 70
pipelines were missed. Now every rounding is ranked, and the best five N are kept in place of three.

`tools/pytorch_check.py` on four photos (coffee, chelsea, astronaut and rocket from scikit-image 0.25.2), 300
random sizes each, with three resize methods: 1200 pipelines, 0 missed. `test_crops_of_many_sizes` fails with
the old code.

A miss is still possible. It shows as `NO MATCH`, not as a wrong name.

## 9. Benchmark

`python tools/benchmark.py examples/coffee.png`, macOS arm64, Python 3.12, Pillow 13.0.0, OpenCV 5.1.0:

```text
tie   coffee.png: OpenCV INTER_NEAREST_EXACT on uint8, Pillow NEAREST
tie   coffee.png: OpenCV INTER_NEAREST on uint8, PyTorch nearest
tie   coffee.png: OpenCV INTER_NEAREST_EXACT on uint8, Pillow NEAREST, PyTorch nearest-exact
tie   coffee.png: OpenCV INTER_AREA on float32
tie   coffee.png: OpenCV INTER_NEAREST on uint8, PyTorch nearest

hidden recipes: 27; the only answer 22, in a tie 5, missed 0
largest error of a right recipe 0.0000, smallest of a wrong one 0.505 gray levels
tensors made another way: 8; explained anyway 0
```

The fourth tie is one resize method with two crops that give the same pixels. On the rocket and chelsea
photos: 54 hidden recipes, 0 missed, 18 other tensors, 0 explained.

## 10. An independent review of the first version

A separate review tried to break the first version. Each problem in the code became a test that fails without
its fix.

- **Statistics in the wrong color order were called normal** when one color of the photo was unclear, as in
  gray photos. The order is now always named, and marked if a known color contradicts it.
- **`CLOSE` named a wrong recipe on dark photos.** A blur leaves an error that shrinks with the contrast, so
  on a dark photo it fits under any fixed limit. Rounding does not shrink. `CLOSE` now needs three things: a
  standard deviation of 12 levels, a list of recipes that give nearly the same pixels, and other methods that
  fit at least twice as badly.
- **`CLOSE` blamed the library version when only the processor differed.** The same OpenCV 5.1.0 built for
  arm64 and for x86-64 (run with Rosetta) gives values one level apart in 8 to 32 % of an `INTER_LINEAR`
  result of 224x224 or more, and in up to 7 % for `INTER_CUBIC`.
- **A damaged `.npy` file ended with exit code 1**, which means "no recipe fits". A crash now ends with 3.
- Also fixed: control characters in file names, a closed pipe, very large images and extreme shapes.

How the limits for `CLOSE` were found. The scripts, the three other photos and the tensors from the x86-64
build are not in this repository, so these numbers, and the percentages here and in section 4, cannot be
repeated from it: 4 photos at 3 sizes, with their contrast divided by 1, 2, 4, 8 and 16,
resized to 96x96. 150 tensors for each photo differed only by processor, rounding or torchvision's own
resize. 450 had an extra step: blur, gamma, shift, JPEG, a second resize, sharpening or mirror.

| Photo | Used for | Rounding cases kept at full contrast | Extra steps named, before and after |
|---|---|---|---|
| coffee | the factor 2 | 22 of 22 | 49, 0 |
| chelsea, astronaut | showed that the factor alone let one wrong name through; the 12 | 44 of 44 | 137, 0 |
| rocket | not looked at until both limits were set | 19 of 22 | 59, 0 |

The price is that right answers on dark photos, and a few on normal ones, become `NO MATCH`. The rule that
the list must agree came last, for smooth gradients. With the final code and a smaller set, 360 tensors with
an extra step got no name. Of 40 rounding cases at full contrast, 39 were answered rightly and 1 got
`NO MATCH`. At a sixteenth of the contrast 32 of 40 did.

## 11. A second review

- **`CLOSE` was impossible for a photo that already has the size of the tensor.** Without a resize there are no
  unlike methods to compare with, and the code counted that as a failed comparison. A right pipeline with half
  precision got `NO MATCH`, with a reason that was not true. There were two honest ways out. A refusal with a
  true reason would still end with exit code 1, "no recipe explains the tensor", and one does, to within 2
  levels. So the answer is now `CLOSE`, with a warning that nothing checked it. The price, measured by the
  reviewer on four photos: a blur with sigma 0.3 gets this `CLOSE` on all four, gamma 1.03 on one. A blur with
  sigma 0.45 and a JPEG save at quality 98 stay `NO MATCH`.
- **An EPS file with any name made Pillow start Ghostscript.** Only seven common formats are opened now. A test
  puts a stand-in `gs` on the path and checks that it is not started. Another test watches every file that is
  opened and every process that is started while each format is read: nothing is written or started.
- The report now says "to within the rounding" for whole-number and half-precision tensors, marks one color in
  several channels, and marks unknown statistics if the fit is only `CLOSE`.

## 12. Licences

| Part | Licence |
|---|---|
| NumPy | BSD 3-Clause |
| Pillow | MIT-CMU |
| OpenCV, through opencv-python-headless | Apache 2.0; the wheels also carry FFmpeg (LGPL 2.1) |
| `examples/coffee.png` | CC0, by Rachel Michetti, according to scikit-image 0.25.2 |

No code was copied from any of them.
