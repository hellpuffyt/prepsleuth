# Security

## Reporting a problem

Use GitHub's private vulnerability reporting: the **Security** tab of this repository, then **Report a
vulnerability**. Please do not open a public issue for it. Only the latest version gets fixes.

What counts: any way in which an image or tensor file makes prepsleuth run code or write a file.

## What to know

- It opens the image with Pillow and with OpenCV. A malicious image could use a hole in either of them, so
  keep both up to date and do not feed it files from strangers.
- It refuses `.npy` files that contain Python objects, because loading those can run code.
- It opens only PNG, JPEG, WebP, BMP, GIF, TIFF and PPM, whatever the file is called. Pillow would start
  Ghostscript for an EPS file, and that runs the PostScript code in it.
- It sends nothing over the network and writes no files.
