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

The name says in which color order mean and std were applied. It is marked if the colors that are known
contradict it. With `CLOSE` the scaling is only "near" its name: pixels divided by 256 and by 255 look alike.

Whole-number and half-precision tensors are allowed the error of their own rounding, so more recipes can fit
them. Half precision that was stored as `float32` again gets no such allowance and can end as `CLOSE`. Coarse
whole numbers that were cut off, not rounded, can end as `CLOSE` or `NO MATCH`.

## When CLOSE is allowed

An error of up to 2 gray levels can come from rounding on another processor, in another library version or in
half precision. It can also be a blur on a dark photo. `CLOSE` is printed only if

- the resized photo has a standard deviation of 12 gray levels or more in at least one color,
- all recipes in the list give the same pixels, to within 2 levels,
- the other resize methods fit at least twice as badly.

If no other method gives different pixels, the third check is impossible. That is the case when the photo
already has the size of the tensor. Then `CLOSE` is printed with a warning that nothing checked it.

Otherwise the answer is `NO MATCH`, with a note that some recipes came near. A weak extra step can still hide
behind `CLOSE`, so it is a strong hint and not a proof. The recipes are listed in a fixed order.

## Common steps that are not tried

All of these end as `NO MATCH`:

- a transparent image put on white or another color, or resized before its transparency is removed
- crop first by a share, then resize, such as TensorFlow's `central_crop(0.875)`
- a letterbox that only adds bars and does not enlarge a small image (`scaleup=False` in YOLO code)
- a color image turned to gray and back to three channels
- a crop at a corner, five crops, or a random crop
- shorter side to more than twice the smallest possible size, such as 512 and then a crop of 224
- two resizes in a row, Pillow's `reducing_gap`, and `thumbnail` on a JPEG
- blur, sharpening, gamma, mirror, noise, and a second JPEG save
- the resize code of iOS, Android, FFmpeg, NVIDIA and TensorFlow, apart from the one TensorFlow method above

## Limits of size

Images above 64 megapixels are refused, and so are shapes with one side more than 50 times the other. A
photo that is almost one flat color, with a single bright spot, can match a wrong recipe.
