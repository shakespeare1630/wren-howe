"""Checks on the prompt photo that choose the module-writing system text: no model calls, numpy and Pillow only.

Exact integer arithmetic, so every machine gives the same answer and a replay repeats it.
"""

from __future__ import annotations

import io
import os

import numpy as np
from PIL import Image


def slanted_long_object(image: bytes | str | os.PathLike[str]) -> bool:
    """A long thin object slanting across the photo: the object mask (pixels far from the median border color) is
    elongated at least 2:1, with its long axis 20 to 70 degrees from horizontal, rising or falling. Takes the photo's
    bytes or a path. Never raises: False on any error."""
    try:
        source = io.BytesIO(image) if isinstance(image, (bytes, bytearray, memoryview)) else image
        with Image.open(source) as opened:
            rgb = np.asarray(opened.convert("RGB").resize((512, 512), Image.Resampling.BILINEAR))
        border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
        mask = ((rgb.astype(np.float64) - np.median(border, axis=0)) ** 2).sum(axis=2) > 1600.0  # exact: multiples of 0.25
        ys, xs = np.nonzero(mask)
        n = int(xs.size)
        if n < 300:
            return False
        x, y = xs.astype(np.int64), (511 - ys).astype(np.int64)
        sx, sy = int(x.sum()), int(y.sum())
        a = n * int((x * x).sum()) - sx * sx  # n^2 times the variance along x
        c = n * int((y * y).sum()) - sy * sy  # n^2 times the variance along y
        b = n * int((x * y).sum()) - sx * sy  # n^2 times the covariance
        d2 = (a - c) ** 2 + 4 * b * b  # squared difference of the two principal variances, same scale
        # long : short axis >= 2 (variance ratio >= 4), and |cos 2*angle| <= cos 40 degrees (angle 20 to 70 degrees)
        return bool(25 * d2 >= 9 * (a + c) ** 2 and 100000 * (a - c) ** 2 <= 58682 * d2)
    except Exception:  # noqa: BLE001  the check only picks the system text; it must never cost a module
        return False
