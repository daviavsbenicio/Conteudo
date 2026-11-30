"""Renders "Rocket Baby" — a 16 s, 9:16, seamlessly looping nursery-rhyme Short — from a single
character image. Everything is procedural: 2.5D character animation (cut-out, squash & stretch,
head bob, blinks, lip-flap driven by the vocal track), a glossy toy rocket, sky/space journey,
cartoon planets with faces, particles, karaoke captions and camera moves.

Usage: python render.py <assets_dir> <build_dir> <out.mp4>
"""
import json
import math
import os
import subprocess
import sys
from multiprocessing import Pool

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from timeline import BAR, BEAT, DURATION, FPS, H, W, words_with_times

cv2.setNumThreads(1)

ORIG_W, ORIG_H = 768, 1376
K0 = W / ORIG_W                      # playroom scale (orig px -> screen px)
Y_OFF = (ORIG_H * K0 - H) / 2        # vertical crop of the scaled playroom image
K1 = 0.55 * K0                       # baby scale while flying (rig scale 1)
R_ROOM = K0 / K1                     # rig scale that matches the playroom baby size
BABY_LOCAL = np.array([0.0, 405.0])  # baby anchor (bottom centre) in rig-local units
NOZZLE_LOCAL = np.array([0.0, 450.0])
ROCKET_RES = 1.4

# Face landmarks in original image pixels.
EYES = [dict(c=(323, 505), rx=40, ry=30), dict(c=(466, 510), rx=39, ry=30)]
MOUTH = dict(c=(393, 603), hw=52, top=590, lip=625, chin=672, amp=13)
NECK = (395, 700)

G = {}  # assets (built once in the parent, shared with forked workers)


# =============================================================================== math helpers
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def sstep(a, b, x):
    t = clamp((x - a) / (b - a))
    return t * t * (3 - 2 * t)


def ease_io(t):
    t = clamp(t)
    return 4 * t ** 3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2


def ease_out(t):
    t = clamp(t)
    return 1 - (1 - t) ** 3


def ease_in(t):
    t = clamp(t)
    return t ** 3


def ease_back(t, s=2.2):
    t = clamp(t)
    return 1 + (s + 1) * (t - 1) ** 3 + s * (t - 1) ** 2


def pulse(t, t0, decay=0.12, rise=0.04):
    d = t - t0
    if d < 0:
        return 0.0
    if d < rise:
        return d / rise
    return math.exp(-(d - rise) / decay)


def M_T(x, y):
    return np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], dtype=np.float64)


def M_S(sx, sy=None):
    return np.diag([sx, sx if sy is None else sy, 1.0])


def M_R(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def apply(M, p):
    v = M @ np.array([p[0], p[1], 1.0])
    return v[:2]


# =============================================================================== compositing
def premult(rgba_u8):
    a = rgba_u8[..., 3:4].astype(np.float32) / 255.0
    rgb = rgba_u8[..., :3].astype(np.float32) / 255.0
    return np.concatenate([rgb * a, a], -1)


def blit(canvas, spr, M, alpha=1.0):
    """Composite premultiplied sprite through 3x3 affine M (sprite px -> screen px)."""
    if alpha <= 0.002:
        return
    h, w = spr.shape[:2]
    pts = np.array([apply(M, p) for p in [(0, 0), (w, 0), (0, h), (w, h)]])
    x0 = int(max(0, math.floor(pts[:, 0].min()) - 1))
    y0 = int(max(0, math.floor(pts[:, 1].min()) - 1))
    x1 = int(min(canvas.shape[1], math.ceil(pts[:, 0].max()) + 1))
    y1 = int(min(canvas.shape[0], math.ceil(pts[:, 1].max()) + 1))
    if x1 <= x0 or y1 <= y0:
        return
    M2 = (M_T(-x0, -y0) @ M)[:2]
    out = cv2.warpAffine(spr, M2, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    a = out[..., 3:4] * alpha
    region = canvas[y0:y1, x0:x1]
    region *= (1 - a)
    region += out[..., :3] * alpha


def blit_at(canvas, spr, cx, cy, scale=1.0, rot=0.0, alpha=1.0, sx=1.0, sy=1.0, anchor=None):
    h, w = spr.shape[:2]
    ax, ay = anchor if anchor is not None else (w / 2, h / 2)
    M = M_T(cx, cy) @ M_R(rot) @ M_S(scale * sx, scale * sy) @ M_T(-ax, -ay)
    blit(canvas, spr, M, alpha)


def supersample(draw_fn, w, h, ss=3):
    im = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    draw_fn(ImageDraw.Draw(im), ss)
    im = im.resize((w, h), Image.LANCZOS)
    return np.array(im)


def hexc(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


# =============================================================================== assets
def build_baby(assets):
    img = np.array(Image.open(os.path.join(assets, "baby.png")).convert("RGB"))
    mask = np.array(Image.open(os.path.join(assets, "mask_raw.png")).convert("L")).astype(np.float32) / 255
    mask[mask < 0.05] = 0
    n, lab = cv2.connectedComponents((mask > 0.5).astype(np.uint8))
    sizes = [(lab == i).sum() for i in range(1, n)]
    keep = (lab == 1 + int(np.argmax(sizes))).astype(np.uint8)
    keep = cv2.dilate(keep, np.ones((9, 9), np.uint8))
    a = np.clip((mask * keep - 0.08) / 0.92, 0, 1)

    # defringe: replace edge colours with nearby opaque baby colours
    rgb = img.astype(np.float32) / 255
    pm = cv2.GaussianBlur(rgb * a[..., None], (0, 0), 3)
    ab = cv2.GaussianBlur(a, (0, 0), 3)[..., None]
    est = np.clip(pm / np.maximum(ab, 1e-4), 0, 1)
    edge = (a < 0.97)[..., None]
    rgb_fix = np.where(edge, est, rgb)

    ys, xs = np.where(a > 0.1)
    bx0, by0, bx1, by1 = xs.min() - 6, ys.min() - 30, xs.max() + 6, ys.max() + 4
    G["baby_bbox"] = (bx0, by0, bx1, by1)
    G["baby_anchor_orig"] = ((bx0 + bx1) / 2, by1 - 4)

    skin = []
    for e in EYES:
        cx, cy = e["c"]
        skin.append(rgb[cy - e["ry"] - 10:cy - e["ry"] - 4, cx - 6:cx + 6].reshape(-1, 3).mean(0))
    G["skin"] = skin

    crop_rgb = rgb_fix[by0:by1, bx0:bx1]
    crop_a = a[by0:by1, bx0:bx1]
    levels = []
    for k in (K0, K1):
        w = int(round((bx1 - bx0) * k))
        h = int(round((by1 - by0) * k))
        interp = cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA
        c = np.clip(cv2.resize(crop_rgb, (w, h), interpolation=interp), 0, 1)
        al = np.clip(cv2.resize(crop_a, (w, h), interpolation=interp), 0, 1)[..., None]
        spr = np.concatenate([c * al, al], -1).astype(np.float32)
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        levels.append(dict(k=k, spr=spr, gx=gx, gy=gy))
    G["baby_levels"] = levels

    # clean plate (playroom without baby) for the moments the baby leaves the rug
    big = cv2.resize(img, (W, int(round(ORIG_H * K0))), interpolation=cv2.INTER_CUBIC)
    mbig = cv2.resize((a > 0.02).astype(np.uint8) * 255, (W, big.shape[0]), interpolation=cv2.INTER_NEAREST)
    mbig = cv2.dilate(mbig, np.ones((31, 31), np.uint8))
    small = cv2.resize(big, (W // 3, big.shape[0] // 3), interpolation=cv2.INTER_AREA)
    msmall = cv2.resize(mbig, (W // 3, big.shape[0] // 3), interpolation=cv2.INTER_NEAREST)
    inp = cv2.inpaint(small, msmall, 12, cv2.INPAINT_TELEA)
    inp = cv2.GaussianBlur(inp, (0, 0), 2)
    inp_big = cv2.resize(inp, (W, big.shape[0]), interpolation=cv2.INTER_CUBIC)
    mf = cv2.GaussianBlur(mbig.astype(np.float32) / 255, (0, 0), 6)[..., None]
    plate = big.astype(np.float32) / 255 * (1 - mf) + inp_big.astype(np.float32) / 255 * mf
    yo = int(round(Y_OFF))
    G["plate"] = plate[yo:yo + H].astype(np.float32)


def sphere(radius, base, craters=(), light=(-0.55, -0.6, 0.6), rim=(0.6, 0.7, 1.0), seed=0):
    r = radius
    size = 2 * r + 4
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dx = (xx - size / 2) / r
    dy = (yy - size / 2) / r
    d2 = dx ** 2 + dy ** 2
    inside = d2 <= 1
    dz = np.sqrt(np.clip(1 - d2, 0, 1))
    L = np.array(light, np.float32)
    L /= np.linalg.norm(L)
    diff = np.clip(dx * L[0] + dy * L[1] + dz * L[2], 0, 1)
    col = np.array(base, np.float32) / 255
    img = col * (0.38 + 0.75 * diff[..., None])
    rng = np.random.default_rng(seed)
    for (cx, cy, cr) in craters:
        cd = np.sqrt((dx - cx) ** 2 + (dy - cy) ** 2) / cr
        shade = np.where(cd < 1, 0.8 + 0.12 * np.clip((dx - cx) * -L[0] / cr, -1, 1), 1.0)
        rimm = np.exp(-((cd - 1.0) / 0.12) ** 2) * 0.12
        img = img * shade[..., None] + rimm[..., None] * np.clip(diff[..., None], 0, 1)
    fres = (1 - dz) ** 3
    img = img + fres[..., None] * np.array(rim, np.float32) * 0.35
    spec = np.exp(-(((dx + 0.42) ** 2 + (dy + 0.45) ** 2) / 0.04))
    img = img + spec[..., None] * 0.35
    edge = np.clip((1 - np.sqrt(d2)) * r, 0, 1)
    a = (edge * inside)[..., None]
    return np.concatenate([np.clip(img, 0, 1) * a, a], -1).astype(np.float32)


def face_overlay(spr, radius, cx=0.0, cy=0.15, happy=False, blush=(255, 120, 150), scale=1.0):
    """Draw a cute face on a sphere sprite (premult float)."""
    size = spr.shape[0]
    s = radius * scale

    def draw(d, ss):
        o = size / 2
        X = lambda v: (o + v) * ss
        ex = 0.32 * s
        ey = (cy - 0.08) * radius
        er = 0.13 * s
        for sgn in (-1, 1):
            x = cx * radius + sgn * ex
            if happy:
                d.arc([X(x - er), X(ey - er), X(x + er), X(ey + er)], 200, 340, fill=(60, 30, 40, 255),
                      width=int(0.05 * s * ss))
            else:
                d.ellipse([X(x - er), X(ey - er * 1.25), X(x + er), X(ey + er * 1.25)], fill=(45, 25, 35, 255))
                d.ellipse([X(x - er * 0.15 - er * 0.35), X(ey - er * 0.85), X(x - er * 0.15 + er * 0.25),
                           X(ey - er * 0.25)], fill=(255, 255, 255, 255))
            bx = x + sgn * 0.12 * s
            by = ey + 0.26 * s
            d.ellipse([X(bx - 0.13 * s), X(by - 0.07 * s), X(bx + 0.13 * s), X(by + 0.07 * s)],
                      fill=blush + (150,))
        my = ey + 0.2 * s
        mw = 0.22 * s
        d.chord([X(cx * radius - mw), X(my - mw * 0.9), X(cx * radius + mw), X(my + mw * 0.9)], 0, 180,
                 fill=(120, 30, 50, 255))
        d.chord([X(cx * radius - mw * 0.55), X(my + mw * 0.25), X(cx * radius + mw * 0.55), X(my + mw * 0.95)],
                0, 180, fill=(255, 120, 140, 255))

    ov = premult(supersample(draw, size, size))
    out = spr.copy()
    a = ov[..., 3:4] * spr[..., 3:4]
    out[..., :3] = out[..., :3] * (1 - a) + ov[..., :3] * spr[..., 3:4]
    return out


def build_rocket():
    res = ROCKET_RES
    w, h = int(640 * res), int(1000 * res)
    ox, oy = w / 2, 500 * res  # local (0,0)

    def part_mask(poly_fn):
        im = Image.new("L", (w * 2, h * 2), 0)
        d = ImageDraw.Draw(im)
        poly_fn(d, 2)
        return np.array(im.resize((w, h), Image.LANCZOS)).astype(np.float32) / 255

    def P(x, y, ss):
        return ((ox + x * res) * ss, (oy + y * res) * ss)

    def nose(d, ss):
        pts = []
        for i in range(41):
            u = i / 40
            y = -500 + u * 250
            half = 150 * math.sin(u * math.pi / 2) ** 0.75
            pts.append(P(-half, y, ss))
        for i in range(40, -1, -1):
            u = i / 40
            y = -500 + u * 250
            half = 150 * math.sin(u * math.pi / 2) ** 0.75
            pts.append(P(half, y, ss))
        d.polygon(pts, fill=255)

    def body(d, ss):
        pts = []
        for i in range(31):
            u = i / 30
            y = -252 + u * 632
            half = 150 + 14 * math.sin(u * math.pi) - 20 * u ** 3
            pts.append(P(-half, y, ss))
        for i in range(30, -1, -1):
            u = i / 30
            y = -252 + u * 632
            half = 150 + 14 * math.sin(u * math.pi) - 20 * u ** 3
            pts.append(P(half, y, ss))
        d.polygon(pts, fill=255)

    def fins(d, ss):
        for s in (-1, 1):
            pts = [P(s * 140, 110, ss), P(s * 230, 220, ss), P(s * 300, 360, ss), P(s * 300, 450, ss),
                   P(s * 250, 430, ss), P(s * 140, 370, ss)]
            d.polygon(pts, fill=255)

    def nozzle(d, ss):
        d.polygon([P(-80, 370, ss), P(80, 370, ss), P(105, 455, ss), P(-105, 455, ss)], fill=255)

    def band(y0, y1):
        def f(d, ss):
            d.rectangle([P(-200, y0, ss), P(200, y1, ss)], fill=255)
        return f

    m_nose, m_body, m_fins, m_noz = part_mask(nose), part_mask(body), part_mask(fins), part_mask(nozzle)
    m_band = part_mask(band(-262, -232)) * np.maximum(m_body, m_nose)
    m_band2 = part_mask(band(330, 360)) * m_body

    xs = (np.arange(w, dtype=np.float32) - ox) / res
    ys = (np.arange(h, dtype=np.float32) - oy) / res
    X, Y = np.meshgrid(xs, ys)
    # cylinder shading across x (light from upper-left)
    u = np.clip(X / 160.0, -1.2, 1.2)
    shade = np.clip(0.58 + 0.5 * np.cos((u + 0.38) * math.pi / 2.4), 0.42, 1.08)
    spec = 0.55 * np.exp(-((u + 0.52) / 0.11) ** 2)
    rim = 0.25 * np.exp(-((u - 0.95) / 0.12) ** 2)

    def paint(base, mask, extra_shade=1.0):
        c = np.array(hexc(base), np.float32) / 255
        col = c * shade[..., None] * extra_shade + spec[..., None] + rim[..., None] * np.array([0.6, 0.8, 1.0])
        return np.clip(col, 0, 1), mask

    layers = [paint("#FF4B5C", m_fins, 0.92), paint("#3E7BFA", m_body), paint("#FF4B5C", m_nose),
              paint("#FFD23F", m_band), paint("#FFD23F", m_band2), paint("#7C88A8", m_noz, 0.9)]
    rgb = np.zeros((h, w, 3), np.float32)
    al = np.zeros((h, w, 1), np.float32)
    for col, m in layers:
        m = m[..., None]
        rgb = rgb * (1 - m) + col * m
        al = al * (1 - m) + m
    # star decals on fins
    def stars(d, ss):
        for s in (-1, 1):
            cx, cy, r = s * 245, 330, 26
            pts = []
            for i in range(10):
                ang = -math.pi / 2 + i * math.pi / 5
                rr = r if i % 2 == 0 else r * 0.45
                pts.append(P(cx + rr * math.cos(ang), cy + rr * math.sin(ang), ss))
            d.polygon(pts, fill=255)
        for (cx, cy) in [(-60, -120), (40, 60), (-20, 230)]:
            r = 22
            pts = []
            for i in range(10):
                ang = -math.pi / 2 + i * math.pi / 5
                rr = r if i % 2 == 0 else r * 0.45
                pts.append(P(cx + rr * math.cos(ang), cy + rr * math.sin(ang), ss))
            d.polygon(pts, fill=255)
    ms = part_mask(stars)[..., None] * al
    rgb = rgb * (1 - ms) + np.array(hexc("#FFE45C"), np.float32) / 255 * shade[..., None] * ms
    # porthole
    def port(d, ss):
        d.ellipse([P(-62, -205, ss), P(62, -81, ss)], fill=255)
    mp = part_mask(port)[..., None]
    gl = np.clip(0.55 + 0.6 * np.exp(-(((X + 25) ** 2 + (Y + 170) ** 2) / 900)), 0, 1)
    rgb = rgb * (1 - mp) + (np.array([0.55, 0.85, 1.0]) * gl[..., None]) * mp
    def ring(d, ss):
        d.ellipse([P(-76, -219, ss), P(76, -67, ss)], outline=255, width=int(16 * ss * res))
    mr = part_mask(ring)[..., None]
    rgb = rgb * (1 - mr) + np.array(hexc("#FFD23F"), np.float32) / 255 * shade[..., None] * mr

    G["rocket"] = np.concatenate([rgb * al, al], -1).astype(np.float32)
    G["rocket_anchor"] = (ox, oy)


def build_flames():
    flames = []
    rng = np.random.default_rng(3)
    for v in range(6):
        w, h = 300, 520
        jag = rng.uniform(0.85, 1.15, 12)

        def draw(d, ss):
            def tear(width, length, col, yoff=0):
                pts = []
                n = 40
                for i in range(n + 1):
                    u = i / n
                    half = width * math.sin(math.pi * min(1, u * 1.05)) ** 0.7 * (1 - u) ** 0.35
                    half *= 1 + 0.08 * math.sin(u * 20 + v)
                    pts.append(((w / 2 - half) * ss, (yoff + u * length) * ss))
                for i in range(n, -1, -1):
                    u = i / n
                    half = width * math.sin(math.pi * min(1, u * 1.05)) ** 0.7 * (1 - u) ** 0.35
                    half *= 1 + 0.08 * math.cos(u * 17 + v * 1.3)
                    pts.append(((w / 2 + half) * ss, (yoff + u * length) * ss))
                d.polygon(pts, fill=col)
            tear(118, 500 * jag[0], (255, 90, 40, 235))
            tear(92, 400 * jag[1], (255, 165, 40, 245))
            tear(64, 290 * jag[2], (255, 230, 90, 255))
            tear(36, 170 * jag[3], (255, 255, 235, 255))

        f = supersample(draw, w, h, 2)
        f = cv2.GaussianBlur(f, (0, 0), 2.2)
        flames.append(premult(f))
    G["flames"] = flames


def soft_circle(r, color=(255, 255, 255), shade=True):
    size = int(2 * r + 8)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    d = np.sqrt((xx - size / 2) ** 2 + (yy - size / 2) ** 2) / r
    a = np.clip((1 - d) * r / 3.0, 0, 1)
    col = np.ones((size, size, 3), np.float32) * np.array(color, np.float32) / 255
    if shade:
        t = np.clip((yy - size / 2) / r, -1, 1)
        col = col * (1 - 0.13 * np.clip(t, 0, 1)[..., None])
        col = col * np.array([1, 1, 1.0]) - np.clip(t, 0, 1)[..., None] * np.array([0.05, 0.03, 0.0])
    return np.concatenate([np.clip(col, 0, 1) * a[..., None], a[..., None]], -1).astype(np.float32)


def build_clouds():
    rng = np.random.default_rng(11)
    clouds = []
    for v in range(5):
        w, h = 520, 300
        circles = [(260, 200, 110)]
        for _ in range(6):
            circles.append((rng.uniform(110, 410), rng.uniform(140, 200), rng.uniform(60, 105)))

        def draw(d, ss):
            for (x, y, r) in circles:
                d.ellipse([(x - r) * ss, (y - r) * ss, (x + r) * ss, (y + r) * ss], fill=(255, 255, 255, 255))
            d.rectangle([110 * ss, 200 * ss, 410 * ss, 262 * ss], fill=(255, 255, 255, 255))
            for (x, y, r) in [(110, 230, 32), (410, 230, 32)]:
                d.ellipse([(x - r) * ss, (y - r) * ss, (x + r) * ss, (y + r) * ss], fill=(255, 255, 255, 255))

        c = supersample(draw, w, h, 2).astype(np.float32)
        yy = np.arange(h, dtype=np.float32)[:, None] / h
        tint = np.clip((yy - 0.45) / 0.5, 0, 1)
        c[..., 0] -= 30 * tint
        c[..., 1] -= 18 * tint
        c[..., 2] -= 0 * tint
        c = cv2.GaussianBlur(np.clip(c, 0, 255).astype(np.uint8), (0, 0), 1.6)
        clouds.append(premult(c))
    G["clouds"] = clouds
    G["cloud_field"] = [dict(x=rng.uniform(-80, W + 80), y=rng.uniform(0, 2800), s=rng.uniform(0.55, 1.25),
                             v=int(rng.integers(0, 5)), par=rng.uniform(0.6, 1.4)) for _ in range(13)]


def star_shape(r, fill="#FFD93B", outline="#FF9F1C", face=True):
    size = int(r * 2.6)

    def draw(d, ss):
        c = size / 2
        pts = []
        for i in range(10):
            ang = -math.pi / 2 + i * math.pi / 5
            rr = r if i % 2 == 0 else r * 0.5
            pts.append(((c + rr * math.cos(ang)) * ss, (c + rr * math.sin(ang)) * ss))
        d.polygon(pts, fill=hexc(outline) + (255,))
        inner = [((c + (x / ss - c) * 0.84) * ss, (c + (y / ss - c) * 0.84 + 2) * ss) for x, y in pts]
        d.polygon(inner, fill=hexc(fill) + (255,))
        if face:
            er = r * 0.09
            for s in (-1, 1):
                ex, ey = c + s * r * 0.2, c - r * 0.02
                d.ellipse([(ex - er) * ss, (ey - er * 1.3) * ss, (ex + er) * ss, (ey + er * 1.3) * ss],
                          fill=(60, 30, 20, 255))
            d.arc([(c - r * 0.16) * ss, (c - r * 0.02) * ss, (c + r * 0.16) * ss, (c + r * 0.22) * ss], 20, 160,
                  fill=(60, 30, 20, 255), width=max(1, int(r * 0.05 * ss)))
            for s in (-1, 1):
                bx, by = c + s * r * 0.33, c + r * 0.14
                d.ellipse([(bx - r * 0.08) * ss, (by - r * 0.05) * ss, (bx + r * 0.08) * ss, (by + r * 0.05) * ss],
                          fill=(255, 130, 120, 160))

    return premult(supersample(draw, size, size))


def sparkle_shape(r, color=(255, 255, 255)):
    size = int(r * 2.4)

    def draw(d, ss):
        c = size / 2
        pts = []
        for i in range(8):
            ang = -math.pi / 2 + i * math.pi / 4
            rr = r if i % 2 == 0 else r * 0.22
            pts.append(((c + rr * math.cos(ang)) * ss, (c + rr * math.sin(ang)) * ss))
        d.polygon(pts, fill=color + (255,))

    s = supersample(draw, size, size)
    glow = cv2.GaussianBlur(s, (0, 0), r * 0.25)
    out = np.maximum(s, (glow * np.array([1, 1, 1, 0.8])).astype(np.uint8))
    return premult(out)


def heart_shape(r, color=(255, 92, 141)):
    size = int(r * 2.4)

    def draw(d, ss):
        c = size / 2
        pts = []
        for i in range(80):
            t = i / 80 * 2 * math.pi
            x = 16 * math.sin(t) ** 3
            y = -(13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t))
            pts.append(((c + x * r / 17) * ss, (c + y * r / 17) * ss))
        d.polygon(pts, fill=color + (255,))
        d.ellipse([(c - r * 0.55) * ss, (c - r * 0.5) * ss, (c - r * 0.25) * ss, (c - r * 0.25) * ss],
                  fill=(255, 255, 255, 170))

    return premult(supersample(draw, size, size))


def build_bgs():
    yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]

    def grad(top, bot):
        t = np.array(hexc(top), np.float32) / 255
        b = np.array(hexc(bot), np.float32) / 255
        return np.broadcast_to(t * (1 - yy) + b * yy, (H, W, 3)).copy()

    sky = grad("#56B8FF", "#C9F0FF")
    dusk = grad("#4E4BD8", "#B79CFF")
    space = grad("#140A3C", "#3A1E78")
    rng = np.random.default_rng(5)
    neb = np.zeros((H, W, 3), np.float32)
    for (x, y, r, c) in [(200, 500, 420, "#FF6FB5"), (900, 1200, 520, "#4FD1FF"), (450, 1650, 380, "#B46BFF"),
                         (980, 300, 300, "#7CFFB2")]:
        yy2, xx2 = np.mgrid[0:H, 0:W].astype(np.float32)
        g = np.exp(-(((xx2 - x) ** 2 + (yy2 - y) ** 2) / (r * r)))
        neb += g[..., None] * np.array(hexc(c), np.float32) / 255 * 0.28
    space = np.clip(space + neb, 0, 1)
    G["bg"] = (sky, dusk, space)

    # starfield alpha map, tall for wrap-around scrolling
    sf = np.zeros((H, W), np.float32)
    sf2 = np.zeros((H, W), np.float32)
    for i in range(260):
        x, y = int(rng.uniform(0, W)), int(rng.uniform(0, H))
        r = rng.choice([1, 1, 1, 2, 2, 3])
        target = sf if i % 2 else sf2
        cv2.circle(target, (x, y), int(r), float(rng.uniform(0.5, 1.0)), -1, cv2.LINE_AA)
        if r >= 3:
            cv2.line(target, (x - 9, y), (x + 9, y), 0.7, 1, cv2.LINE_AA)
            cv2.line(target, (x, y - 9), (x, y + 9), 0.7, 1, cv2.LINE_AA)
    G["stars_a"] = cv2.GaussianBlur(sf, (0, 0), 0.7)
    G["stars_b"] = cv2.GaussianBlur(sf2, (0, 0), 0.7)

    yy3, xx3 = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt(((xx3 - W / 2) / (W * 0.75)) ** 2 + ((yy3 - H / 2) / (H * 0.75)) ** 2)
    G["vignette"] = (1 - 0.22 * np.clip(d - 0.45, 0, 1) ** 1.5)[..., None].astype(np.float32)


def build_planets():
    mars = sphere(200, hexc("#FF7A45"), craters=[(-0.35, -0.3, 0.16), (0.45, 0.25, 0.12), (0.1, 0.55, 0.1),
                                                 (0.55, -0.4, 0.09)], rim=(1.0, 0.6, 0.6), seed=1)
    G["mars"] = face_overlay(mars, 200, cy=0.1)
    G["mars_happy"] = face_overlay(mars, 200, cy=0.1, happy=True)
    moon = sphere(300, hexc("#FFF1A8"), craters=[(-0.45, -0.45, 0.15), (0.4, -0.55, 0.12), (-0.62, 0.1, 0.1),
                                                 (0.6, 0.0, 0.13), (0.15, -0.2, 0.08), (-0.2, 0.75, 0.09)],
                  light=(-0.4, -0.5, 0.75), rim=(1.0, 0.95, 0.7), seed=2)
    G["moon"] = face_overlay(moon, 300, cy=0.45, scale=0.9)
    G["moon_happy"] = face_overlay(moon, 300, cy=0.45, scale=0.9, happy=True)
    ringed = sphere(90, hexc("#46D3C4"), rim=(0.8, 1, 1), seed=3)
    size = ringed.shape[0]
    big = np.zeros((size + 160, size + 160, 4), np.float32)
    o = 80
    big[o:o + size, o:o + size] = ringed

    def ring(d, ss):
        c = (size + 160) / 2
        d.ellipse([(c - 165) * ss, (c - 40) * ss, (c + 165) * ss, (c + 40) * ss], outline=(255, 120, 190, 255),
                  width=int(16 * ss))

    rr = premult(supersample(ring, size + 160, size + 160))
    # front half of the ring over the planet
    front = rr.copy()
    front[: (size + 160) // 2] = 0
    back = rr.copy()
    back[(size + 160) // 2:] = 0
    out = back * (1 - big[..., 3:4]) + big
    out = out * (1 - front[..., 3:4]) + front
    G["ringed"] = out.astype(np.float32)
    G["star_big"] = star_shape(70)
    G["sparkle_w"] = sparkle_shape(34, (255, 255, 255))
    G["sparkle_y"] = sparkle_shape(34, (255, 230, 90))
    G["sparkle_p"] = sparkle_shape(34, (255, 140, 220))
    G["sparkle_c"] = sparkle_shape(34, (120, 230, 255))
    G["heart"] = heart_shape(40)
    G["puff"] = soft_circle(64, (255, 255, 255))
    G["puff_grey"] = soft_circle(64, (236, 232, 245))


FONT = None


def font(size):
    return ImageFont.truetype(os.path.join(G["assets"], "LuckiestGuy.ttf"), size)


def text_sprite(text, size, fill, stroke="#2D1B69", stroke_w=None, inner=None):
    key = (text, size, fill, stroke, inner)
    cache = G.setdefault("text_cache", {})
    if key in cache:
        return cache[key]
    f = font(size)
    sw = stroke_w or max(6, size // 10)
    l, t, r, b = f.getbbox(text, stroke_width=sw + 8)
    w, h = r - l + 30, b - t + 40
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    pos = (15 - l, 15 - t)
    # drop shadow
    sh = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(sh).text((pos[0] + 4, pos[1] + 10), text, font=f, fill=(20, 0, 40, 120),
                            stroke_width=sw + 8, stroke_fill=(20, 0, 40, 120))
    sh = Image.fromarray(cv2.GaussianBlur(np.array(sh), (0, 0), 4))
    im.alpha_composite(sh)
    d.text(pos, text, font=f, fill=hexc(stroke) + (255,), stroke_width=sw + 8, stroke_fill=hexc(stroke) + (255,))
    d.text(pos, text, font=f, fill=hexc(fill) + (255,), stroke_width=sw,
           stroke_fill=hexc(inner or "#FFFFFF") + (255,))
    spr = premult(np.array(im))
    cache[key] = spr
    return spr


def build_all(assets, build):
    G["assets"] = assets
    build_baby(assets)
    build_rocket()
    build_flames()
    build_clouds()
    build_bgs()
    build_planets()
    G["mouth"] = json.load(open(os.path.join(build, "mouth.json")))
    G["words"] = words_with_times()
    # scroll integral (pixels the world has moved downward = altitude gained)
    ts = np.arange(0, DURATION + 1, 1 / 240)
    v = np.array([scroll_speed(t) for t in ts])
    G["scroll_t"] = ts
    G["scroll"] = np.cumsum(v) / 240


# =============================================================================== choreography
def scroll_speed(t):
    if t < 1.6:
        return 0.0
    if t < 2.3:
        return 2200 * sstep(1.6, 2.1, t)
    if t < 4.0:
        return 1500 + 600 * sum(pulse(t, z, 0.15) for z in (2.0, 2.25, 2.5))
    if t < 6.0:
        return 1100 + 900 * sum(pulse(t, z, 0.18) for z in (4.0, 4.25, 4.5))
    if t < 10.0:
        return 520
    if t < 11.9:
        return 380
    if t < 13.6:
        return -1500 * sstep(11.9, 12.2, t) * (1 - sstep(13.0, 13.45, t))
    return 0.0


def scroll(t):
    return float(np.interp(t, G["scroll_t"], G["scroll"]))


def spaceness(t):
    return sstep(4.0, 5.6, t) * (1 - sstep(11.9, 13.0, t))


def room_offset(t):
    """Screen-y offset of the playroom plate (0 = in place, positive = pushed down/out)."""
    if t < 1.55:
        return 0.0
    if t < 2.4:
        return 2300 * ease_in((t - 1.55) / 0.8)
    if t < 12.9:
        return 99999.0
    if t < 13.65:
        return 2300 * (1 - ease_out((t - 12.9) / 0.75))
    return 0.0


def room_gone(t):
    """0 while the playroom fills the frame, 1 once it is out of view."""
    return clamp((room_offset(t) - 300) / 900)


DROP = 170


def baby_room_anchor():
    ax, ay = G["baby_anchor_orig"]
    return np.array([ax * K0, ay * K0 - Y_OFF])


FLY = np.array([540.0, 1090.0])


def rig_state(t):
    """Returns dict with rig transform params, or mode 'room' for baby alone."""
    st = dict(mode="fly", R=1.0, rot=0.0, sx=1.0, sy=1.0, pos=FLY.copy(), rocket=1.0, flame=1.0)
    room_anchor = baby_room_anchor()
    room_pos = room_anchor - R_ROOM * BABY_LOCAL

    if t < 1.5 or t >= 13.5:
        return dict(mode="room")

    # ---- launch 1.5 -> 2.35
    if t < 2.35:
        u = (t - 1.5) / 0.85
        e = ease_io(u)
        st["R"] = R_ROOM + (1 - R_ROOM) * e
        dip = 40 * math.sin(math.pi * clamp(u / 0.18)) if u < 0.18 else 0
        st["pos"] = room_pos * (1 - e) + FLY * e + np.array([0, dip])
        st["rocket"] = ease_back(clamp((t - 1.5) / 0.16))
        st["sy"] = 1 + 0.12 * math.sin(math.pi * clamp((u - 0.15) / 0.5))
        st["sx"] = 1 / st["sy"]
        st["flame"] = clamp((t - 1.52) / 0.1)
    else:
        sway = 28 * math.sin(2 * math.pi * t / 2.0)
        bob = 16 * math.sin(2 * math.pi * t / 1.0)
        st["pos"] = FLY + np.array([sway, bob])
        st["rot"] = 4 * math.sin(2 * math.pi * t / 2.0 + 0.6)

    # ---- zoom zoom zoom
    for z in (2.0, 2.25, 2.5):
        p = pulse(t, z, 0.13, 0.05)
        st["pos"] = st["pos"] + np.array([0, -55 * p])
        st["sy"] *= 1 + 0.08 * p
        st["sx"] /= 1 + 0.04 * p
    # ---- up up up
    for z in (4.0, 4.25, 4.5):
        p = pulse(t, z, 0.15, 0.05)
        st["pos"] = st["pos"] + np.array([0, -75 * p])
        st["sy"] *= 1 + 0.12 * p
        st["sx"] /= 1 + 0.06 * p
    # ---- rocket baby! proud wiggle
    if 5.0 <= t < 6.0:
        d = t - 5.0
        st["rot"] += 9 * math.sin(2 * math.pi * 3 * d) * math.exp(-d / 0.5)
    # ---- lean toward Mars
    if 6.8 <= t < 8.0:
        st["rot"] += 8 * sstep(6.8, 7.2, t) * (1 - sstep(7.7, 8.0, t))
        st["pos"] = st["pos"] + np.array([-30 * sstep(6.8, 7.2, t) * (1 - sstep(7.7, 8.0, t)), 0])
    # ---- boop the moon
    if 7.6 <= t < 10.0:
        settle = sstep(7.6, 7.95, t) * (1 - sstep(9.75, 10.0, t))
        st["pos"] = st["pos"] * (1 - settle) + np.array([540.0, 1100.0]) * settle + \
            np.array([0, 12 * math.sin(2 * math.pi * t)]) * settle
        st["rot"] *= 1 - settle
        for b in (8.0, 9.0, 9.25, 9.5):
            p = pulse(t, b - 0.06, 0.12, 0.06)
            st["pos"] = st["pos"] + np.array([0, -110 * p])
            st["sy"] *= 1 - 0.06 * p
            st["sx"] *= 1 + 0.05 * p
    # ---- spin around (10-11) and loop-de-loop (11-12)
    if 10.0 <= t < 11.0:
        u = t - 10.0
        st["rot"] = -360 * ease_io(u)
        st["pos"] = st["pos"] + np.array([90 * math.sin(2 * math.pi * u), -40 * math.sin(math.pi * u)])
    if 11.0 <= t < 12.0:
        u = t - 11.0
        a = 90 - 360 * ease_io(u)
        w = math.sin(math.pi * u) ** 0.5
        C = FLY + np.array([0, -270])
        st["pos"] = C + 270 * np.array([math.cos(math.radians(a)), math.sin(math.radians(a))])
        st["rot"] = a - 90 * (1 - w)
    # ---- bumpy bumpy (12-13)
    if 12.0 <= t < 13.0:
        for i, b in enumerate((12.0, 12.25, 12.5, 12.75)):
            p = pulse(t, b, 0.1, 0.03)
            st["pos"] = st["pos"] + np.array([0, 45 * p])
            st["rot"] += (8 if i % 2 == 0 else -8) * p
            st["sy"] *= 1 - 0.1 * p
            st["sx"] *= 1 + 0.07 * p
    # ---- coming down: rig grows and heads for the rug (13-13.5)
    if t >= 12.95:
        u = ease_io((t - 12.95) / 0.55)
        target = room_anchor + np.array([0, -DROP]) - R_ROOM * BABY_LOCAL
        st["R"] = 1 + (R_ROOM - 1) * u
        st["pos"] = st["pos"] * (1 - u) + target * u
        st["rot"] *= 1 - u
        st["flame"] = 1 - 0.6 * u
    return st


def rig_matrix(st):
    return M_T(*st["pos"]) @ M_R(st["rot"]) @ M_S(st["R"] * st["sx"], st["R"] * st["sy"])


def baby_state(t):
    """Screen placement for the baby: anchor (bottom centre), scale (orig px->screen), rot, squash."""
    st = rig_state(t)
    if st["mode"] == "fly":
        M = rig_matrix(st)
        return dict(anchor=apply(M, BABY_LOCAL), scale=K1 * st["R"], rot=st["rot"], sx=st["sx"], sy=st["sy"])
    anchor = baby_room_anchor().copy()
    sx = sy = 1.0
    rot = 0.0
    if t < 1.5:
        # excited bounces on the countdown, anticipation squash before blast-off
        for b in (0.0, 0.5):
            p = pulse(t, b, 0.12, 0.05)
            sy *= 1 + 0.05 * p
            sx /= 1 + 0.03 * p
        crouch = sstep(1.0, 1.4, t)
        sy *= 1 - 0.08 * crouch
        sx *= 1 + 0.05 * crouch
        rot = 2.5 * math.sin(2 * math.pi * t * 2) * (1 - crouch) * sstep(0.0, 0.15, t)
    else:
        # dropped from the poof at 13.5, BOING landing at 14.0, settles by 15.6
        if t < 14.0:
            u = (t - 13.5) / 0.5
            anchor[1] += -DROP * (1 - u * u)
            sy *= 1 + 0.08 * u
            sx /= 1 + 0.04 * u
        else:
            d = t - 14.0
            fade = 1 - sstep(15.2, 15.6, t)
            hop = 170 * math.exp(-d / 0.32) * abs(math.sin(2 * math.pi * d * 1.55))
            anchor[1] -= hop * fade
            sq = 0.2 * math.exp(-d / 0.22) * math.cos(2 * math.pi * d * 3.1) * fade
            sy *= 1 - sq
            sx *= 1 + sq * 0.7
            rot = 5 * math.exp(-d / 0.5) * math.sin(2 * math.pi * d * 2.2) * fade
    return dict(anchor=anchor, scale=K0, rot=rot, sx=sx, sy=sy)


def blink_amount(t):
    b = 0.0
    for tb in (3.3, 5.65, 7.55, 11.4, 12.9):
        d = t - tb
        if 0 <= d < 0.2:
            b = max(b, min(1, d / 0.06) if d < 0.06 else (1 if d < 0.1 else 1 - (d - 0.1) / 0.1))
    for tb in (8.0, 9.0, 9.25, 9.5):
        d = t - tb
        if -0.02 <= d < 0.22:
            b = max(b, 0.62 * (1 - max(0, d - 0.1) / 0.12))
    d = t - 14.0
    if 0 <= d < 0.35:
        b = max(b, 0.85 * (1 - max(0, d - 0.15) / 0.2))
    return clamp(b)


def head_tilt(t):
    if t >= 15.5 or t < 0.05:
        return 0.0
    base = 4.5 * math.sin(2 * math.pi * t / (2 * BEAT)) * sstep(0.05, 0.3, t) * (1 - sstep(15.2, 15.5, t))
    if 6.8 <= t < 8.0:
        base += 7 * sstep(6.8, 7.2, t) * (1 - sstep(7.7, 8.0, t))
    if 12.0 <= t < 13.0:
        base += 9 * math.sin(2 * math.pi * (t - 12) * 4)
    return base


def mouth_open(t):
    i = int(round(t * FPS))
    m = G["mouth"]
    v = m[i % len(m)]
    return clamp(v * 1.15)


# =============================================================================== baby rendering
def warp_baby(level, tilt_deg, mouth, blink):
    k = level["k"]
    spr, gx, gy = level["spr"], level["gx"], level["gy"]
    bx0, by0, _, _ = G["baby_bbox"]

    def to_spr(px, py):
        return (px - bx0) * k, (py - by0) * k

    px, py = to_spr(*NECK)
    th = math.radians(tilt_deg)
    top, bot = to_spr(0, 630)[1], to_spr(0, 705)[1]
    wh = np.clip((bot - gy) / (bot - top), 0, 1)
    wh = wh * wh * (3 - 2 * wh)
    ang = -th * wh
    c, s = np.cos(ang), np.sin(ang)
    sx_ = px + c * (gx - px) - s * (gy - py)
    sy_ = py + s * (gx - px) + c * (gy - py)

    if mouth > 0.02:
        mcx, _ = to_spr(MOUTH["c"][0], 0)
        mt, ml, mc = to_spr(0, MOUTH["top"])[1], to_spr(0, MOUTH["lip"])[1], to_spr(0, MOUTH["chin"])[1]
        hw = MOUTH["hw"] * k
        fx = np.exp(-((sx_ - mcx) / (hw * 0.95)) ** 2)
        up = np.clip((sy_ - mt) / (ml - mt), 0, 1)
        dn = np.clip((mc - sy_) / (mc - ml), 0, 1)
        gyw = np.where(sy_ < ml, up * up * (3 - 2 * up), dn * dn * (3 - 2 * dn))
        sy_ = sy_ - mouth * MOUTH["amp"] * k * fx * gyw

    out = cv2.remap(spr, sx_.astype(np.float32), sy_.astype(np.float32), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))

    if blink > 0.02:
        for e, skin in zip(EYES, G["skin"]):
            ex, ey = to_spr(*e["c"])
            # forward-rotate eye centre with the head
            ex2 = px + math.cos(th) * (ex - px) - math.sin(th) * (ey - py)
            ey2 = py + math.sin(th) * (ex - px) + math.cos(th) * (ey - py)
            rx, ry = e["rx"] * k * 1.08, e["ry"] * k * 1.12
            x0, x1 = int(ex2 - rx - 6), int(ex2 + rx + 6)
            y0, y1 = int(ey2 - ry - 6), int(ey2 + ry + 6)
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            qx = math.cos(-th) * (xx - ex2) - math.sin(-th) * (yy - ey2)
            qy = math.sin(-th) * (xx - ex2) + math.cos(-th) * (yy - ey2)
            ell = (qx / rx) ** 2 + (qy / ry) ** 2
            in_e = np.clip((1 - ell) * rx / 2.5, 0, 1)
            edge_y = -ry + blink * 2 * ry * (0.86 + 0.14 * (1 - np.clip((qx / rx) ** 2, 0, 1)))
            lid = np.clip((edge_y - qy) / 1.5, 0, 1) * in_e
            shade = np.clip(0.93 + 0.07 * (-qy / ry), 0.85, 1.0)[..., None]
            col = np.array(skin, np.float32)[None, None] * shade
            lash = np.exp(-((qy - edge_y) / (1.6 * max(k, 0.8))) ** 2) * in_e * min(1, blink * 3)
            region = out[y0:y1, x0:x1]
            la = lid[..., None]
            region[..., :3] = region[..., :3] * (1 - la) + col * la * region[..., 3:4]
            lc = np.array([0.33, 0.2, 0.16], np.float32)
            la2 = lash[..., None]
            region[..., :3] = region[..., :3] * (1 - la2) + lc * la2 * region[..., 3:4]
    return out


def draw_baby(canvas, t, bs):
    level = G["baby_levels"][0] if bs["scale"] > (K0 + K1) / 2 else G["baby_levels"][1]
    spr = warp_baby(level, head_tilt(t), mouth_open(t), blink_amount(t))
    k = level["k"]
    bx0, by0, _, _ = G["baby_bbox"]
    ax, ay = G["baby_anchor_orig"]
    anc = ((ax - bx0) * k, (ay - by0) * k)
    sc = bs["scale"] / k
    M = M_T(*bs["anchor"]) @ M_R(bs["rot"]) @ M_S(sc * bs["sx"], sc * bs["sy"]) @ M_T(-anc[0], -anc[1])
    blit(canvas, spr, M)


# =============================================================================== scene layers
def draw_background(canvas, t):
    s = spaceness(t)
    sky, dusk, space = G["bg"]
    if s <= 0.5:
        u = s / 0.5
        canvas[:] = sky * (1 - u) + dusk * u
    else:
        u = (s - 0.5) / 0.5
        canvas[:] = dusk * (1 - u) + space * u
    sc = scroll(t)
    if s > 0.02:
        tw = 0.5 + 0.5 * math.sin(t * 7)
        for key, ph, par in (("stars_a", 0, 0.22), ("stars_b", 1.7, 0.4)):
            a = np.roll(G[key], int(sc * par) % H, axis=0)
            amp = s * (0.55 + 0.45 * (0.5 + 0.5 * math.sin(t * 6 + ph)))
            canvas *= 1 - (a * amp)[..., None]
            canvas += (a * amp)[..., None] * np.array([1.0, 0.98, 0.9], np.float32)


def draw_clouds(canvas, t, front=False):
    s = spaceness(t)
    alpha = (1 - s) ** 1.5
    if front:
        alpha *= room_gone(t)
    if alpha < 0.01:
        return
    sc = scroll(t)
    span = 2900
    for i, c in enumerate(G["cloud_field"]):
        if (c["par"] > 1.1) != front:
            continue
        if front and abs(c["x"] - 540) < 330:
            continue
        y = (c["y"] + sc * c["par"]) % span - 400
        blit_at(canvas, G["clouds"][c["v"]], c["x"], y, c["s"] * (0.8 + 0.4 * c["par"]), alpha=alpha * 0.95)


def draw_speed_lines(canvas, t):
    v = scroll_speed(t)
    a = clamp((abs(v) - 1300) / 900) * room_gone(t)
    if a <= 0:
        return
    rng = np.random.default_rng(int(t * FPS))
    layer = np.zeros((H, W), np.float32)
    for _ in range(14):
        x = int(rng.uniform(40, W - 40))
        y = int(rng.uniform(-200, H))
        ln = int(rng.uniform(180, 420))
        cv2.line(layer, (x, y), (x, y + ln), 1.0, int(rng.integers(3, 7)), cv2.LINE_AA)
    layer *= 0.45 * a
    canvas *= 1 - layer[..., None]
    canvas += layer[..., None]


def draw_room(canvas, t):
    oy = room_offset(t)
    if oy >= H + 400:
        return
    oy = int(round(oy))
    plate = G["plate"]
    y0 = max(0, oy)
    if y0 < H:
        canvas[y0:H] = plate[0:H - y0]
    if oy > 0:
        # cloud bank hiding the seam between the playroom and the sky
        lift = 170 * (1 - clamp(oy / 300))
        for i in range(9):
            x = -60 + i * 150
            blit_at(canvas, G["clouds"][i % 5], x, oy - 40 - lift + 25 * math.sin(i * 1.7), 0.9 + 0.15 * (i % 3))


def rocket_nozzle(t):
    st = rig_state(t)
    if st["mode"] != "fly":
        return None, None
    M = rig_matrix(st)
    return apply(M, NOZZLE_LOCAL), st


def draw_trail(canvas, t, st):
    if not (2.0 <= t < 13.3):
        return
    pts = []
    sc_now = scroll(t)
    for i in range(36):
        tp = t - i / 45.0
        if tp < 1.9:
            break
        nz, s2 = rocket_nozzle(tp)
        if nz is None:
            break
        nz = nz + np.array([0, (sc_now - scroll(tp)) * 0.55])
        pts.append(nz)
    if len(pts) < 3:
        return
    pts = np.array(pts)
    a_glob = sstep(2.0, 2.4, t) * (1 - sstep(12.9, 13.3, t))
    cols = [(255, 80, 90), (255, 160, 60), (255, 225, 70), (90, 220, 120), (70, 170, 255), (170, 110, 255)]
    layer = np.zeros((H, W, 3), np.float32)
    la = np.zeros((H, W), np.float32)
    n = len(pts)
    for i in range(n - 1, 0, -1):
        p0, p1 = pts[i], pts[i - 1]
        d = p1 - p0
        ln = np.linalg.norm(d) + 1e-6
        nrm = np.array([-d[1], d[0]]) / ln
        width = 13 * (1 - i / n) * st["R"] + 2
        fade = (1 - i / n) ** 0.8
        for j, c in enumerate(cols):
            off = (j - 2.5) * width
            q0 = (p0 + nrm * off).astype(int)
            q1 = (p1 + nrm * off).astype(int)
            cv2.line(layer, tuple(q0), tuple(q1), tuple(v / 255 * fade for v in c), int(width) + 2, cv2.LINE_AA)
            cv2.line(la, tuple(q0), tuple(q1), fade, int(width) + 2, cv2.LINE_AA)
    la = np.clip(la, 0, 1)[..., None] * 0.9 * a_glob
    canvas *= 1 - la
    canvas += layer * 0.9 * a_glob


def draw_rocket_rig(canvas, t, st):
    M = rig_matrix(st)
    rs = st["rocket"]
    if rs <= 0.01:
        return
    # flame (behind rocket)
    if st["flame"] > 0.01:
        fi = int(t * FPS) % 6
        fl = G["flames"][fi]
        nz = NOZZLE_LOCAL
        flick = 1 + 0.12 * math.sin(t * 47) + 0.08 * math.sin(t * 31)
        Mf = M @ M_T(nz[0], nz[1] - 8) @ M_S(0.62 * rs, 0.62 * st["flame"] * flick * rs) @ M_T(-150, 0)
        blit(canvas, fl, Mf, 0.97)
    ax, ay = G["rocket_anchor"]
    Mr = M @ M_S(rs / ROCKET_RES) @ M_T(-ax, -ay)
    blit(canvas, G["rocket"], Mr)


def draw_smoke(canvas, t):
    sc_now = scroll(t)
    # exhaust puffs
    if 1.5 <= t < 13.9:
        k0 = int(max(1.52, t - 0.7) * 30)
        for k in range(k0, int(t * 30) + 1):
            ts = k / 30.0
            if ts < 1.52 or ts > 13.45 or ts > t:
                continue
            nz, st = rocket_nozzle(ts)
            if nz is None:
                continue
            age = t - ts
            life = 0.7
            if age > life:
                continue
            rng = np.random.default_rng(k)
            vx, vy = rng.uniform(-90, 90), rng.uniform(120, 260)
            p = nz + np.array([vx * age, vy * age + (sc_now - scroll(ts)) * 0.9])
            r = (0.35 + 1.1 * (age / life) ** 0.6) * st["R"] * rng.uniform(0.7, 1.1)
            a = (1 - age / life) ** 1.4 * 0.75
            blit_at(canvas, G["puff_grey"], p[0], p[1], r, alpha=a)


def poof(canvas, t, t0, center, count=16, size=1.0, seed=0, dur=0.9):
    d = t - t0
    if d < 0 or d > dur:
        return
    rng = np.random.default_rng(seed)
    for i in range(count):
        ang = rng.uniform(0, 2 * math.pi)
        sp = rng.uniform(180, 520) * size
        e = ease_out(d / dur)
        p = center + np.array([math.cos(ang), math.sin(ang) * 0.6]) * sp * e
        r = size * rng.uniform(0.9, 1.7) * (0.4 + 0.9 * ease_out(d / 0.35))
        a = (1 - d / dur) ** 1.2
        blit_at(canvas, G["puff"], p[0], p[1], r, alpha=a)


def burst(canvas, t, t0, center, kinds, count=14, speed=600, dur=0.8, seed=0, size=1.0, gravity=500):
    d = t - t0
    if d < 0 or d > dur:
        return
    rng = np.random.default_rng(seed)
    for i in range(count):
        ang = rng.uniform(0, 2 * math.pi)
        sp = rng.uniform(0.45, 1.0) * speed
        e = d
        p = center + np.array([math.cos(ang), math.sin(ang)]) * sp * (e - 0.6 * e * e / dur) + \
            np.array([0, 0.5 * gravity * e * e])
        kind = kinds[i % len(kinds)]
        sc = size * rng.uniform(0.6, 1.2) * (ease_back(clamp(d / 0.12)) if d < 0.12 else 1) * (1 - (d / dur) ** 3)
        rot = rng.uniform(-30, 30) + 200 * d * rng.choice([-1, 1])
        blit_at(canvas, G[kind], p[0], p[1], sc, rot=rot, alpha=1 - (d / dur) ** 2)


def confetti(canvas, t, t0, center, count=40, dur=1.4, seed=0):
    d = t - t0
    if d < 0 or d > dur:
        return
    rng = np.random.default_rng(seed)
    cols = [(255, 80, 90), (255, 200, 60), (90, 220, 120), (70, 170, 255), (190, 110, 255), (255, 130, 200)]
    a = 1 - (d / dur) ** 3
    for i in range(count):
        ang = rng.uniform(-math.pi * 0.95, -math.pi * 0.05)
        sp = rng.uniform(500, 1300)
        p = center + np.array([math.cos(ang) * sp * d, math.sin(ang) * sp * d + 1100 * d * d])
        w, h = rng.uniform(14, 22), rng.uniform(26, 40)
        rot = rng.uniform(0, 360) + 600 * d * rng.choice([-1, 1])
        squash = abs(math.cos(d * rng.uniform(8, 16) + i))
        box = cv2.boxPoints(((float(p[0]), float(p[1])), (w, h * squash + 3), rot)).astype(np.int32)
        x0, y0 = box.min(0)
        x1, y1 = box.max(0) + 1
        x0c, y0c, x1c, y1c = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if x1c <= x0c or y1c <= y0c:
            continue
        sub = np.zeros((y1c - y0c, x1c - x0c), np.float32)
        cv2.fillConvexPoly(sub, box - np.array([x0c, y0c]), 1.0, cv2.LINE_AA)
        c = np.array(cols[i % len(cols)], np.float32) / 255
        sa = sub[..., None] * a
        canvas[y0c:y1c, x0c:x1c] = canvas[y0c:y1c, x0c:x1c] * (1 - sa) + c * sa


def draw_space_props(canvas, t):
    # distant moon that grows as we fly towards it (3.0 -> 8.0), boop scene (8-10), waves bye
    if 2.9 <= t < 10.6:
        appear = ease_back(clamp((t - 2.9) / 0.35))
        grow = sstep(3.2, 7.9, t)
        r = 60 + (300 - 60) * grow
        cy = 470 + (215 - 470) * grow
        cx = 540
        sx = sy = 1.0
        for b in (8.0, 9.0, 9.25, 9.5):
            p = pulse(t, b, 0.12, 0.04)
            sy *= 1 - 0.1 * p
            sx *= 1 + 0.08 * p
            cy -= 18 * p
        wob = 0
        if t >= 8.5:
            wob = 5 * math.sin(2 * math.pi * (t - 8.5) * 2.5) * math.exp(-(t - 8.5) / 0.6) if t < 9.0 else 0
        leave = sstep(9.95, 10.6, t)
        r *= 1 - 0.75 * leave
        cy -= 260 * leave
        happy = any(0 <= t - b < 0.3 for b in (8.0, 9.0, 9.25, 9.5)) or 8.5 <= t < 8.9
        spr = G["moon_happy"] if happy else G["moon"]
        scale = r / 300 * appear
        # bottom-anchored squash so the boop contact point stays put
        blit_at(canvas, spr, cx, cy, scale, rot=wob, sx=sx, sy=sy, alpha=1 - leave)
    s = spaceness(t)
    # big friendly stars pop in on "Twinkle stars"
    if 5.9 <= t < 8.4:
        pos = [(170, 640), (900, 520), (130, 1230), (930, 1500), (300, 1640), (780, 860)]
        for i, (x, y) in enumerate(pos):
            t0 = 6.0 + i * 0.09
            d = t - t0
            if d < 0:
                continue
            drift = scroll(t) - scroll(t0)
            sc = ease_back(clamp(d / 0.25)) * (0.75 + 0.12 * math.sin(t * 9 + i)) * (1 - sstep(8.0, 8.4, t))
            blit_at(canvas, G["star_big"], x, y + drift * 0.25, sc, rot=10 * math.sin(t * 4 + i))
    # ringed planet drifting by
    if 5.0 <= t < 9.5:
        y = -200 + (scroll(t) - scroll(5.0)) * 0.45
        blit_at(canvas, G["ringed"], 210, y, 0.95, rot=-12, alpha=s)
    # Mars says hello
    if 6.8 <= t < 9.0:
        x = 1350 + (850 - 1350) * ease_back(clamp((t - 6.9) / 0.45), 1.6)
        x += 500 * ease_in(clamp((t - 8.1) / 0.6))
        y = 1180 + 60 * math.sin(t * 3)
        wave = 12 * math.sin(2 * math.pi * (t - 7.0) * 2.5) * sstep(7.0, 7.2, t) * (1 - sstep(7.9, 8.1, t))
        happy = 7.5 <= t < 8.0
        blit_at(canvas, G["mars_happy"] if happy else G["mars"], x, y, 1.0, rot=wave)


def draw_effects(canvas, t):
    # launch poof on the rug (moves with the playroom as it falls away)
    room = baby_room_anchor()
    oy = room_offset(t) if t < 3 else 0
    poof(canvas, t, 1.5, room + np.array([0, -40 + oy]), count=18, size=1.25, seed=1, dur=1.0)
    burst(canvas, t, 1.5, room + np.array([0, -300 + oy]), ["sparkle_y", "sparkle_w", "sparkle_c"], 14, 900, 0.7,
          seed=2, size=1.2)
    # zoom sparkles
    for i, z in enumerate((2.0, 2.25, 2.5)):
        st = rig_state(z)
        burst(canvas, t, z, apply(rig_matrix(st), (0, -480)) + np.array([0, (scroll(t) - scroll(z)) * 0.3]),
              ["sparkle_w", "sparkle_y"], 7, 520, 0.45, seed=10 + i, size=0.8, gravity=0)
    # rocket baby! confetti
    confetti(canvas, t, 5.0, np.array([110, 1500]), count=26, seed=4)
    confetti(canvas, t, 5.0, np.array([970, 1500]), count=26, seed=5)
    # twinkle sparkles everywhere
    for i in range(10):
        t0 = 6.0 + i * 0.12
        rng = np.random.default_rng(100 + i)
        burst(canvas, t, t0, np.array([rng.uniform(80, 1000), rng.uniform(450, 1700)]),
              ["sparkle_w", "sparkle_y", "sparkle_p"], 5, 260, 0.6, seed=200 + i, size=0.7, gravity=0)
    # boops: hearts + stars from the contact point
    for i, b in enumerate((8.0, 9.0, 9.25, 9.5)):
        burst(canvas, t, b, np.array([540, 500]), ["heart", "sparkle_y", "sparkle_p", "heart"], 12, 760, 0.85,
              seed=300 + i, size=0.85, gravity=700)
    # loop sparkles
    for i in range(8):
        tt = 10.0 + i * 0.25
        st = rig_state(tt)
        if st["mode"] == "fly":
            burst(canvas, t, tt, apply(rig_matrix(st), NOZZLE_LOCAL), ["sparkle_c", "sparkle_p", "sparkle_y"], 5,
                  300, 0.5, seed=400 + i, size=0.6, gravity=0)
    # bumpy puffs
    for i, b in enumerate((12.0, 12.25, 12.5, 12.75)):
        st = rig_state(b)
        if st["mode"] == "fly":
            c = apply(rig_matrix(st), (0, 380))
            poof(canvas, t, b, c + np.array([0, (scroll(t) - scroll(b)) * 0.8]), count=6, size=0.6, seed=500 + i,
                 dur=0.5)
    # rocket poofs back into a toy at 13.5
    st = rig_state(13.49)
    c = apply(rig_matrix(st), (0, 0)) if st["mode"] == "fly" else room
    poof(canvas, t, 13.5, c, count=10, size=0.9, seed=600, dur=0.45)
    poof(canvas, t, 13.47, room + np.array([0, -60]), count=22, size=1.2, seed=602, dur=0.75)
    burst(canvas, t, 13.5, c, ["sparkle_y", "sparkle_w", "sparkle_p", "sparkle_c"], 18, 900, 0.8, seed=601,
          size=1.0)
    # BOING landing
    poof(canvas, t, 14.0, room + np.array([0, -20]), count=10, size=0.8, seed=700, dur=0.6)
    confetti(canvas, t, 14.0, np.array([120, 1650]), count=24, seed=701, dur=1.5)
    confetti(canvas, t, 14.0, np.array([960, 1650]), count=24, seed=702, dur=1.5)


# =============================================================================== captions
def draw_text_layer(canvas, t):
    bar = int(t // BAR)
    if bar == 0:
        nums = [("3", "#FF5A5F", 0.0), ("2", "#FFB000", 0.5), ("1", "#2EDB7B", 1.0)]
        for txt, col, t0 in nums:
            d = t - t0
            if 0 <= d < 0.5:
                sc = ease_back(clamp(d / 0.13), 3.0) * (1 - ease_in(clamp((d - 0.38) / 0.12)))
                spr = text_sprite(txt, 430, col, stroke="#2D1B69", inner="#FFFFFF")
                blit_at(canvas, spr, 540, 300, sc, rot=-8 + 16 * (t0 == 0.5))
        if t >= 1.5:
            d = t - 1.5
            letters = "BLAST OFF!"
            cols = ["#FF5A5F", "#FF9F1C", "#FFD23F", "#2EDB7B", "#FFFFFF", "#3FA9FF", "#9B6BFF", "#FF6FB5",
                    "#FF5A5F", "#FFD23F"]
            spacing = 92
            x0 = 540 - spacing * (len(letters) - 1) / 2
            for i, ch in enumerate(letters):
                if ch == " ":
                    continue
                di = d - i * 0.018
                if di < 0:
                    continue
                sc = ease_back(clamp(di / 0.14), 2.6) * (1 - ease_in(clamp((d - 0.42) / 0.08)))
                y = 300 - 30 * math.sin(d * 14 + i * 0.7) * math.exp(-d / 0.3)
                blit_at(canvas, text_sprite(ch, 150, cols[i], inner="#FFFFFF"), x0 + i * spacing, y, sc,
                        rot=8 * math.sin(i * 1.3))
        return
    words = [w for w in G["words"] if w["bar"] == bar]
    if bar == 7:
        # BOING! comic burst
        d = t - 14.0
        if 0 <= d < 0.6:
            sc = ease_back(clamp(d / 0.12), 3.0) * (1 - ease_in(clamp((d - 0.48) / 0.12)))
            wob = 1 + 0.12 * math.sin(d * 40) * math.exp(-d / 0.25)
            letters = "BOING!"
            cols = ["#FF5A5F", "#FFB000", "#2EDB7B", "#3FA9FF", "#9B6BFF", "#FF6FB5"]
            for i, ch in enumerate(letters):
                y = 300 + 28 * math.sin(d * 22 + i * 1.1) * math.exp(-d / 0.3)
                blit_at(canvas, text_sprite(ch, 190, cols[i], inner="#FFFFFF"), 540 + (i - 2.5) * 128 * wob, y,
                        sc, rot=10 * math.sin(i * 1.7 + d * 10))
        words = [w for w in words if w["word"] != "BOING!"]
        if t < 14.5:
            return
    if not words:
        return
    # layout: wrap into lines
    size = 112
    gap = 30
    sprites = []
    for w in words:
        active = w["t0"] <= t < w["t1"]
        spr = text_sprite(w["word"], size, "#FFE14D" if active else "#FFFFFF",
                          stroke="#2D1B69", inner="#FF6FB5" if active else "#5B3CC4")
        sprites.append((w, spr, active))
    widths = [s.shape[1] - 30 for _, s, _ in sprites]
    lines, cur, cw = [], [], 0
    for i, wd in enumerate(widths):
        if cur and cw + gap + wd > 960:
            lines.append(cur)
            cur, cw = [], 0
        cur.append(i)
        cw += (gap if len(cur) > 1 else 0) + wd
    lines.append(cur)
    line_h = 128
    y_mid = 1640 if bar == 4 else 230
    y_top = y_mid - (len(lines) - 1) * line_h / 2
    bar_end = (bar + 1) * BAR
    exit_s = 1 - ease_in(clamp((t - (bar_end - 0.17)) / 0.12))
    for li, line in enumerate(lines):
        total = sum(widths[i] for i in line) + gap * (len(line) - 1)
        x = 540 - total / 2
        y = y_top + li * line_h
        for i in line:
            w, spr, active = sprites[i]
            d = t - w["t0"]
            cx = x + widths[i] / 2
            x += widths[i] + gap
            if d < -0.04:
                continue
            sc = ease_back(clamp((d + 0.04) / 0.16), 2.4)
            if active:
                sc *= 1.1 + 0.06 * math.sin(d * 18)
            yy = y - (14 * math.sin(math.pi * clamp(d / 0.25)) if d < 0.25 else 0)
            blit_at(canvas, spr, cx, yy, sc * exit_s, rot=(-3 if active else 0) * math.sin(d * 10))


# =============================================================================== camera
def camera(t):
    z = 1.0
    cx, cy = 540, 760
    if t < 1.5:
        for b in (0.0, 0.5, 1.0):
            z += 0.045 * clamp((t - b) / 0.06) + 0.03 * pulse(t, b, 0.1, 0.05)
    elif t < 2.1:
        z = 1 + 0.135 * (1 - ease_io((t - 1.5) / 0.5))
    for b in (2.0, 2.25, 2.5, 4.0, 4.25, 4.5, 8.0, 9.0, 9.25, 9.5):
        z += 0.035 * pulse(t, b, 0.12, 0.04)
    if 1.5 <= t < 13.4:
        cy = 760 + 200 * sstep(1.5, 2.1, t)
    elif t >= 13.4:
        cy = 960 - 200 * sstep(13.4, 14.0, t)
    shx = shy = 0.0
    for b, amp in ((1.5, 22), (12.0, 16), (12.25, 14), (12.5, 16), (12.75, 14), (14.0, 26), (13.5, 10)):
        d = t - b
        if 0 <= d < 0.35:
            e = math.exp(-d / 0.09)
            shx += amp * e * math.sin(d * 2 * math.pi * 23)
            shy += amp * e * math.cos(d * 2 * math.pi * 19)
    if t >= 14.0:
        z += 0.05 * pulse(t, 14.0, 0.15, 0.04)
    return z, cx, cy, shx, shy


def apply_camera(canvas, t):
    z, cx, cy, shx, shy = camera(t)
    if abs(z - 1) < 1e-4 and abs(shx) < 0.05 and abs(shy) < 0.05:
        return canvas
    zz = max(z, 1 + (abs(shx) + abs(shy)) / 400)
    M = M_T(cx + shx, cy + shy) @ M_S(zz) @ M_T(-cx, -cy)
    return cv2.warpAffine(canvas, M[:2], (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


# =============================================================================== frame
def render_frame(i):
    t = i / FPS
    canvas = np.zeros((H, W, 3), np.float32)
    draw_background(canvas, t)
    draw_clouds(canvas, t, front=False)
    draw_space_props(canvas, t)
    draw_room(canvas, t)
    draw_speed_lines(canvas, t)
    st = rig_state(t)
    if st["mode"] == "fly":
        draw_trail(canvas, t, st)
    draw_smoke(canvas, t)
    if st["mode"] == "fly":
        draw_rocket_rig(canvas, t, st)
    draw_baby(canvas, t, baby_state(t))
    draw_clouds(canvas, t, front=True)
    draw_effects(canvas, t)
    canvas = apply_camera(canvas, t)
    # white flash on blast-off and on the poof
    for tf, amp in ((1.5, 0.55), (13.5, 0.35)):
        d = t - tf
        if 0 <= d < 0.25:
            f = amp * math.exp(-d / 0.06)
            canvas = canvas * (1 - f) + f
    draw_text_layer(canvas, t)
    canvas *= G["vignette"]
    return (np.clip(canvas, 0, 1) * 255 + 0.5).astype(np.uint8)


def main():
    assets, build, out = sys.argv[1], sys.argv[2], sys.argv[3]
    only = sys.argv[4] if len(sys.argv) > 4 else None
    build_all(assets, build)
    n = int(DURATION * FPS)
    if only:  # preview specific frames: comma separated times in seconds
        for ts in only.split(","):
            fr = render_frame(int(round(float(ts) * FPS)))
            Image.fromarray(fr).save(os.path.join(build, f"preview_{float(ts):05.2f}.png"))
        return
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-i", os.path.join(build, "mix.wav"),
           "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p", "-profile:v", "high",
           "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with Pool(os.cpu_count()) as pool:
        for k, fr in enumerate(pool.imap(render_frame, range(n), chunksize=4)):
            proc.stdin.write(fr.tobytes())
            if k % 60 == 0:
                print(f"frame {k}/{n}", flush=True)
    proc.stdin.close()
    proc.wait()
    print("wrote", out)


if __name__ == "__main__":
    main()
