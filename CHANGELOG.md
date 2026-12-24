# Changelog

## 0.1.0 (unreleased)

First version.

- Names the resize method, crop or letterbox, color order, layout, scaling and mean/std that turned an image
  into a tensor.
- Knows the resize methods of Pillow, OpenCV and PyTorch, and TensorFlow's old bilinear.
- Lists every recipe that fits when the image cannot tell them apart, and names none when none fits.
- Reads `.npy` files and raw dumps. `--json` for scripts. Exit codes 0, 1 and 2.
