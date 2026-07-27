"""Generate assets/clipforge.ico — the desktop app / exe icon.

A rounded square with the UI's blue→purple→pink mesh gradient, a white play
triangle, and a caption bar underneath (the app's whole point: clips with
captions). Pure PIL, deterministic; re-run after tweaking and rebuild the exe.
"""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "clipforge.ico"

S = 256  # master size; .ico downscales from this


def _lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def make_master() -> Image.Image:
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Diagonal gradient: Apple-blue → purple → pink (the UI mesh palette).
    c0, c1, c2 = (10, 132, 255), (168, 110, 255), (255, 108, 170)
    grad = Image.new("RGBA", (S, S))
    gd = ImageDraw.Draw(grad)
    for y in range(S):
        for_x0 = y / (S - 1)
        # blend along the diagonal in two halves for a 3-stop gradient
        row = []
        for x in range(S):
            t = (x + y) / (2 * (S - 1))
            col = _lerp(c0, c1, t * 2) if t < 0.5 else _lerp(c1, c2, (t - 0.5) * 2)
            row.append((*col, 255))
        gd.line([(0, y), (S - 1, y)], fill=None)
        for x, px in enumerate(row):
            grad.putpixel((x, y), px)

    # Rounded-square mask (squircle-ish radius like the glass cards).
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([8, 8, S - 8, S - 8], radius=58, fill=255)
    img.paste(grad, (0, 0), mask)

    # Subtle top specular edge.
    edge = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(edge).rounded_rectangle(
        [8, 8, S - 8, S - 8], radius=58, outline=(255, 255, 255, 110), width=4)
    img.alpha_composite(edge)

    # Play triangle (slightly left-weighted optical centre), above a caption bar.
    draw = ImageDraw.Draw(img)
    cx, cy = S // 2 + 8, S // 2 - 14
    r = 56
    tri = [(cx - r + 10, cy - r), (cx - r + 10, cy + r), (cx + r, cy)]
    draw.polygon(tri, fill=(255, 255, 255, 240))

    # Caption bar: a rounded white pill with a yellow "highlighted word".
    by = S - 72
    draw.rounded_rectangle([52, by, S - 52, by + 26], radius=13,
                           fill=(255, 255, 255, 235))
    draw.rounded_rectangle([62, by + 6, 118, by + 20], radius=7,
                           fill=(255, 212, 0, 255))
    draw.rounded_rectangle([128, by + 6, 196, by + 20], radius=7,
                           fill=(29, 29, 31, 200))
    return img


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    master = make_master()
    master.save(OUT, sizes=[(16, 16), (24, 24), (32, 32), (48, 48),
                            (64, 64), (128, 128), (256, 256)])
    master.save(OUT.with_suffix(".png"))  # preview / future use
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
