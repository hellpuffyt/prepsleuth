# How the pictures were made

`tools/screenshots.py` runs `examples/make_tensors.py`, then the commands below, and draws what they printed.
Nothing is edited.

```sh
pip install .
python tools/screenshots.py
```

It needs macOS, because it uses the system font Menlo. The pictures were made with Pillow 13.0.0 and
OpenCV 5.1.0.

| Picture | Command in the picture |
|---|---|
| `deployed-*.png`, `social-preview.png` | `prepsleuth coffee.png deployed.npy` |
| `training-*.png` | `prepsleuth coffee.png training.npy` |
| `nomatch-*.png` | `prepsleuth coffee.png blurred.npy`, where the photo was blurred before the resize |
