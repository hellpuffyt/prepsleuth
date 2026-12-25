"""Say in words which scaling and mean/std turn pixels into the values of the tensor."""

from __future__ import annotations

from .search import EXACT, Channel

# (name, mean, std) for red, green, blue, all for pixels already divided by 255
BYTES = (1 / 255,) * 3
SETS = [
    ("0 to 255, not scaled", (0.0,) * 3, BYTES),
    ("0 to 1", (0.0,) * 3, (1.0,) * 3),
    ("-1 to 1 (mean 0.5, std 0.5)", (0.5,) * 3, (0.5,) * 3),
    ("-128 to 127 (pixel minus 128)", (128 / 255,) * 3, BYTES),
    ("ImageNet mean and std", (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ("ImageNet mean (no std)", (0.485, 0.456, 0.406), (1.0,) * 3),
    (
        "Caffe mean (123.68, 116.779, 103.939; no std)",
        tuple(m / 255 for m in (123.68, 116.779, 103.939)),
        BYTES,
    ),
    ("CLIP mean and std", (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
]
FACTORS = [
    (1 / 255, ""),
    (1.0, ", but the pixels were never divided by 255"),
    (1 / 255**2, ", but divided by 255 twice"),
]


def describe(channels: list[Channel], rounding: float = 0.0) -> tuple[str, bool]:
    """The scaling in words, and whether it contradicts itself."""
    known = [(c, channel.scale, channel.offset) for c, channel in enumerate(channels) if channel.scale]
    colors = "".join(channel.source for channel in channels)
    for name, mean, std in SETS:
        for factor, remark in FACTORS if std != BYTES else FACTORS[:1]:
            applied = []
            for order in ("RGB", "BGR"):
                for c, scale, offset in known:
                    color = "RGB".index(order[c])
                    a, b = factor / std[color], -mean[color] / std[color]
                    room = (2 * EXACT + rounding) * abs(scale)
                    if abs(b - offset) > room or abs(255 * a + b - 255 * scale - offset) > room:
                        break
                else:
                    applied.append(order)
            if applied and len(set(mean)) == 1:
                return name + remark, bool(remark)
            if applied:
                wrong = all(any(a not in (b, "?") for a, b in zip(colors, o, strict=True)) for o in applied)
                text = f"{name} in {' or '.join(applied)} order" + (f" on {colors} pixels" if wrong else "")
                return text + remark, wrong or bool(remark)
    mean_text = ", ".join(f"{-offset / scale / 255:.4f}" for _, scale, offset in known)
    std_text = ", ".join(f"{1 / scale / 255:.4f}" for _, scale, _ in known)
    return (
        f"mean ({mean_text}), std ({std_text}) after dividing by 255; not a set that prepsleuth knows",
        rounding > 0,  # with a loose fit this can also be a gamma curve
    )
