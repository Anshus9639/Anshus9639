#!/usr/bin/env python3
"""Render the liquid-chrome loop used at the top of the profile README.

A twisted torus made of "liquid metal" is ray-marched on the CPU and saved as a
seamless animated WebP. Run this only when you want to change the artwork; the
README uses the committed files in assets/.

    pip install numpy numba pillow
    python scripts/render_hero.py              # full render (a few minutes)
    python scripts/render_hero.py --preview    # one still frame, quick check
"""
import argparse
import math
from pathlib import Path

import numpy as np
from numba import njit, prange
from PIL import Image, ImageChops, ImageDraw, ImageFilter

WIDTH, HEIGHT = 1200, 460
SUPERSAMPLE = 2
FRAMES = 90
FRAME_MS = 80            # 90 x 80 ms = 7.2 s loop
CORNER_RADIUS = 18
ASSETS = Path(__file__).resolve().parent.parent / "assets"

TAU = 2.0 * math.pi


@njit(fastmath=True, inline="always")
def smooth_min(a, b, k):
    h = max(k - abs(a - b), 0.0) / k
    return min(a, b) - h * h * k * 0.25


@njit(fastmath=True, inline="always")
def smoothstep(lo, hi, x):
    t = min(max((x - lo) / (hi - lo), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


@njit(fastmath=True)
def scene(x, y, z, t):
    """Signed distance to the sculpture at loop position t (0..1)."""
    # Tilt the object toward the camera.
    cz, sz = math.cos(-0.17), math.sin(-0.17)
    x, y = cz * x - sz * y, sz * x + cz * y
    cx, sx = math.cos(0.98), math.sin(0.98)
    y, z = cx * y - sx * z, sx * y + cx * z

    w = TAU * t
    theta = math.atan2(y, x)
    radius = 1.78 + 0.17 * math.sin(3.0 * theta + w)
    u = math.sqrt(x * x + y * y) - radius
    v = z - 0.24 * math.sin(2.0 * theta - w)

    # Three half-twists. Advancing by pi over one loop keeps it seamless.
    a = 1.5 * theta + math.pi * t
    ca, sa = math.cos(a), math.sin(a)
    p, q = ca * u + sa * v, -sa * u + ca * v

    swell = 1.0 + 0.24 * math.sin(2.0 * theta + w + 1.3)
    half_p, half_q, rounding = 0.50 * swell, 0.17 * swell, 0.16 * swell
    dp = abs(p) - half_p + rounding
    dq = abs(q) - half_q + rounding
    d = (math.sqrt(max(dp, 0.0) ** 2 + max(dq, 0.0) ** 2)
         + min(max(dp, dq), 0.0) - rounding)

    # Slow surface current.
    d += 0.016 * math.sin(5.0 * x + w) * math.sin(4.0 * y - w) * math.sin(5.0 * z + w)

    # Two droplets drifting in and out of the ring.
    for i in range(2):
        ang = 0.55 + math.pi * i + 0.28 * math.sin(w + 2.1 * i)
        reach = 2.38 + 0.36 * math.sin(w + math.pi * i)
        bx = reach * math.cos(ang)
        by = reach * math.sin(ang)
        bz = 0.28 * math.cos(w + 1.7 * i)
        size = 0.17 - 0.04 * i
        ball = math.sqrt((x - bx) ** 2 + (y - by) ** 2 + (z - bz) ** 2) - size
        d = smooth_min(d, ball, 0.34)
    return d * 0.52


@njit(fastmath=True)
def normal(x, y, z, t):
    e = 0.0015
    a = scene(x + e, y - e, z - e, t)
    b = scene(x - e, y - e, z + e, t)
    c = scene(x - e, y + e, z - e, t)
    d = scene(x + e, y + e, z + e, t)
    nx, ny, nz = a - b - c + d, -a - b + c + d, -a + b - c + d
    n = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-9
    return nx / n, ny / n, nz / n


@njit(fastmath=True)
def march(ox, oy, oz, dx, dy, dz, t, steps, far):
    s = 0.0
    for _ in range(steps):
        d = scene(ox + dx * s, oy + dy * s, oz + dz * s, t)
        if d < 0.0007:
            return s
        s += d
        if s > far:
            break
    return -1.0


@njit(fastmath=True)
def studio(dx, dy, dz):
    """Monochrome studio environment seen in the reflections."""
    light = 0.006 + 0.055 * smoothstep(-0.2, 1.0, dy)
    # Large overhead softbox.
    key = smoothstep(0.42, 0.72, dy) * (1.0 - smoothstep(0.35, 0.95, abs(dx + 0.15)))
    light += 1.15 * key * (1.0 - 0.62 * smoothstep(0.60, 1.0, dy))
    # Tall strip on the left, thinner one on the right.
    light += 1.25 * math.exp(-((dx + 0.78) / 0.11) ** 2) * (1.0 - smoothstep(0.45, 0.85, abs(dy)))
    light += 0.75 * math.exp(-((dx - 0.86) / 0.07) ** 2) * (1.0 - smoothstep(0.30, 0.80, abs(dy)))
    # Horizon line and a faint floor bounce.
    light += 0.50 * math.exp(-((dy + 0.20) / 0.045) ** 2) * smoothstep(-0.4, 0.6, dz)
    light += 0.22 * smoothstep(0.55, 0.95, -dy)
    # Soft frontal fill.
    light += 0.20 * smoothstep(0.75, 1.0, dz) * smoothstep(-0.1, 0.6, dy)
    return light


@njit(parallel=True, fastmath=True)
def render(width, height, t):
    out = np.zeros((height, width), dtype=np.float32)
    cam_z, focal = 8.0, 3.52
    for j in prange(height):
        for i in range(width):
            sx = (2.0 * (i + 0.5) - width) / height
            sy = (height - 2.0 * (j + 0.5)) / height
            n = math.sqrt(sx * sx + sy * sy + focal * focal)
            dx, dy, dz = sx / n, sy / n, -focal / n

            glow = math.exp(-((sx / 1.9) ** 2 + (sy / 0.8) ** 2) * 1.6)
            colour = 0.0015 + 0.006 * glow

            # Skip rays that cannot reach the bounding sphere (radius 3.1).
            b = cam_z * dz
            disc = b * b - (cam_z * cam_z - 3.1 * 3.1)
            if disc > 0.0:
                start = -b - math.sqrt(disc)
                oz = cam_z + dz * start
                s = march(dx * start, dy * start, oz, dx, dy, dz, t, 260, 7.0)
                if s >= 0.0:
                    px, py, pz = dx * (start + s), dy * (start + s), cam_z + dz * (start + s)
                    nx, ny, nz = normal(px, py, pz, t)
                    dn = dx * nx + dy * ny + dz * nz
                    rx, ry, rz = dx - 2 * dn * nx, dy - 2 * dn * ny, dz - 2 * dn * nz

                    occ, weight = 0.0, 1.0
                    for k in range(1, 6):
                        h = 0.07 * k
                        dist = scene(px + nx * h, py + ny * h, pz + nz * h, t) / 0.52
                        occ += max(h - dist, 0.0) * weight
                        weight *= 0.72
                    ao = min(max(1.0 - 1.5 * occ, 0.15), 1.0)

                    ox, oy, ozz = px + nx * 0.02, py + ny * 0.02, pz + nz * 0.02
                    s2 = march(ox, oy, ozz, rx, ry, rz, t, 130, 5.0)
                    if s2 >= 0.0:
                        qx, qy, qz = ox + rx * s2, oy + ry * s2, ozz + rz * s2
                        mx, my, mz = normal(qx, qy, qz, t)
                        rn = rx * mx + ry * my + rz * mz
                        seen = 0.42 * studio(rx - 2 * rn * mx, ry - 2 * rn * my, rz - 2 * rn * mz)
                    else:
                        seen = studio(rx, ry, rz)

                    facing = min(max(-dn, 0.0), 1.0)
                    fresnel = 0.60 + 0.40 * (1.0 - facing) ** 5
                    colour = 0.004 + seen * fresnel * ao
            out[j, i] = colour
    return out


def to_image(linear):
    # Filmic roll-off, then display gamma.
    x = linear * 1.05
    x = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    x = np.clip(x, 0.0, 1.0) ** (1.0 / 2.05)
    img = Image.fromarray((x * 255.0 + 0.5).astype(np.uint8), "L")
    return img.resize((WIDTH, HEIGHT), Image.LANCZOS)


def finish(img):
    """Bloom, hairline frame, corner ticks and rounded transparent corners."""
    highlights = img.point(lambda v: max(v - 190, 0) * 2)
    bloom = highlights.filter(ImageFilter.GaussianBlur(9)).point(lambda v: int(v * 0.45))
    img = ImageChops.screen(img, bloom).convert("RGB")

    draw = ImageDraw.Draw(img)
    tick, inset, grey = 14, 26, (84, 84, 90)
    for cx, sx in ((inset, 1), (WIDTH - 1 - inset, -1)):
        for cy, sy in ((inset, 1), (HEIGHT - 1 - inset, -1)):
            draw.line([(cx, cy), (cx + sx * tick, cy)], fill=grey)
            draw.line([(cx, cy), (cx, cy + sy * tick)], fill=grey)

    big = (WIDTH * 4, HEIGHT * 4)
    frame = Image.new("L", big, 0)
    ImageDraw.Draw(frame).rounded_rectangle(
        [0, 0, big[0] - 1, big[1] - 1], CORNER_RADIUS * 4, outline=255, width=5)
    frame = frame.resize((WIDTH, HEIGHT), Image.LANCZOS)
    img.paste((40, 40, 44), (0, 0), frame)

    mask = Image.new("L", big, 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        [0, 0, big[0] - 1, big[1] - 1], CORNER_RADIUS * 4, fill=255)
    img = img.convert("RGBA")
    img.putalpha(mask.resize((WIDTH, HEIGHT), Image.LANCZOS))
    return img


def frame_at(t):
    return finish(to_image(render(WIDTH * SUPERSAMPLE, HEIGHT * SUPERSAMPLE, t)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="render one still only")
    parser.add_argument("--t", type=float, default=0.12, help="loop position of the still")
    parser.add_argument("--quality", type=int, default=82)
    args = parser.parse_args()
    ASSETS.mkdir(parents=True, exist_ok=True)

    if args.preview:
        frame_at(args.t).save(ASSETS / "hero-preview.png")
        print("wrote", ASSETS / "hero-preview.png")
        return

    frames = []
    for n in range(FRAMES):
        frames.append(frame_at(n / FRAMES))
        print(f"\rframe {n + 1}/{FRAMES}", end="", flush=True)
    out = ASSETS / "hero.webp"
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=FRAME_MS,
                   loop=0, quality=args.quality, method=5)
    print(f"\nwrote {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
