import hashlib

import numpy as np
from PIL import Image, ImageDraw

STYLES = ('beanie', 'brim_hat', 'headscarf')


def face_geometry(eye_mask):
    pixels = np.asarray(eye_mask.convert('L'))
    threshold = 1 if pixels.max() <= 1 else 128
    ys, xs = np.nonzero(pixels >= threshold)
    if len(xs) < 100:
        raise ValueError('Eye mask is empty or too small')
    points = np.stack([xs, ys], axis=1).astype(np.float64)
    center = points.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov((points - center).T))
    axis = vectors[:, np.argmax(values)]
    if axis[0] < 0:
        axis = -axis
    angle = float(np.clip(np.arctan2(axis[1], axis[0]), -0.6, 0.6))
    u = np.array([np.cos(angle), np.sin(angle)])
    v = np.array([-np.sin(angle), np.cos(angle)])
    along = (points - center) @ u
    across = (points - center) @ v
    width = np.quantile(along, 0.995) - np.quantile(along, 0.005)
    height = len(xs) / max(width, 1.0)
    return center, u, v, float(width), float(height)


def style_of(name):
    digest = hashlib.sha256(name.encode('utf-8')).digest()
    return STYLES[digest[0] % len(STYLES)]


def generate_head_mask(name, eye_mask, style=None, scale=4):
    center, u, v, width, height = face_geometry(eye_mask)
    digest = hashlib.sha256(name.encode('utf-8')).digest()
    rng = np.random.default_rng(int.from_bytes(digest[1:9], 'little'))
    style = style or style_of(name)
    size = eye_mask.size

    def to_image(local):
        return [tuple((center + a * width * u + b * height * v) * scale) for a, b in local]

    def ellipse(cx, cy, rx, ry, start=0.0, end=2 * np.pi):
        return [(cx + rx * np.cos(t), cy + ry * np.sin(t)) for t in np.linspace(start, end, 90)]

    canvas = Image.new('L', (size[0] * scale, size[1] * scale), 0)
    draw = ImageDraw.Draw(canvas)
    edge = rng.uniform(-0.48, -0.30)

    if style == 'beanie':
        half = rng.uniform(0.60, 0.70)
        sag = rng.uniform(0.08, 0.20)
        dome = ellipse(0, edge - sag, half, rng.uniform(1.6, 2.0), np.pi, 2 * np.pi)
        bottom = [(a, edge - sag * (a / half) ** 2) for a in np.linspace(half, -half, 40)]
        draw.polygon(to_image(dome + bottom), fill=255)
    elif style == 'brim_hat':
        crown = rng.uniform(0.54, 0.64)
        brim = rng.uniform(0.70, 0.90)
        thick = rng.uniform(0.14, 0.22)
        dome = ellipse(0, edge - thick, crown, rng.uniform(1.4, 1.8), np.pi, 2 * np.pi)
        draw.polygon(to_image(dome + [(crown, edge - thick), (-crown, edge - thick)]), fill=255)
        draw.polygon(to_image(ellipse(rng.uniform(-0.04, 0.04), edge - thick, brim, thick)), fill=255)
    elif style == 'headscarf':
        outer = rng.uniform(0.72, 0.85)
        opening = rng.uniform(0.42, 0.50)
        low = rng.uniform(1.0, 1.6)
        top = ellipse(0, -0.2, outer, rng.uniform(1.8, 2.2), np.pi, 2 * np.pi)
        right = [(outer + 0.04, low), (opening, low)]
        arch = ellipse(0, 0.35, opening, 0.35 - edge, 2 * np.pi, np.pi)
        left = [(-opening, low), (-outer - 0.04, low)]
        draw.polygon(to_image(top + right + arch + left), fill=255)
    else:
        raise ValueError(f'Unknown style: {style}')

    return canvas.resize(size, Image.Resampling.LANCZOS).point(lambda p: 255 if p >= 128 else 0)
