# What is tried

One recipe is one crop, one resize method, one color order, one layout and one scaling.

## Resize methods

| Name in the report | Same as |
|---|---|
| `Pillow NEAREST`, `BOX`, `BILINEAR`, `HAMMING`, `BICUBIC`, `LANCZOS`, and any other that your Pillow has | `Image.resize`; torchvision `Resize` on a PIL image |
| `OpenCV INTER_... on uint8` | `cv2.resize` on an image as loaded. `INTER_LINEAR` is its default |
| `OpenCV INTER_... on float32` | `cv2.resize` after a change to float. `INTER_LINEAR` and `INTER_CUBIC` are also PyTorch's `interpolate` without antialiasing |
| `float bilinear` or `bicubic, antialias=True` | PyTorch's `interpolate` with `antialias=True`; torchvision `Resize` on a float tensor |
| `float bilinear` or `bicubic, align_corners=True` | PyTorch's `interpolate` with `align_corners=True` |
| `PyTorch nearest`, `nearest-exact`, `area` | the modes of `interpolate` |
| `float bilinear, half_pixel_centers=False` | the default of TensorFlow 1's `resize_bilinear`. Written from its definition and not checked against TensorFlow |
| `no resize` | only a crop |

`cv2.dnn.blobFromImage` is `INTER_LINEAR` on uint8. With `crop=True`, OpenCV 5.1 rounds
its scale factor, so it can be reported as `CLOSE`.

torchvision's `Resize` on a uint8 tensor is one gray level away from Pillow for some pixels, so it is reported
as `CLOSE`.

## Crop and padding

- Stretch to the tensor size.
- Shorter side to N, then centre crop, for every N up to twice the smallest possible one, and for the original
  size. The longer side and the crop position are tried rounded up and down.
- Centre crop to the shape of the tensor, then resize.
- Letterbox: the whole image, centred or top left, with bars of one color.

N is found in two steps. Two quick resizers rank all of them, and only the best five of each are tried with every
method. The right N could be missed there. The answer is then `NO MATCH`, not a wrong name.

## Colors, layout and reading

- Any color in any tensor channel. "cannot tell" means that two colors of this photo fit the same channel.
- Channels first or last, with or without a batch size of 1.
- A tensor that was reshaped where it should have been transposed.
- EXIF rotation applied or ignored, and OpenCV's decoder where it reads other pixels than Pillow.

## Scaling

Scale and offset are measured for each channel. They get a name if they fit one of these: 0 to 255, 0 to 1,
-1 to 1, -128 to 127, ImageNet with or without std, the Caffe mean, CLIP. Two mistakes are recognised: never
divided by 255, and divided twice. Anything else is printed as mean and std.

Whole-number tensors are allowed the error of their own rounding, so more recipes can fit them.
