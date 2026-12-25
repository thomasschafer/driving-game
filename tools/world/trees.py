"""Tree models (public/assets/trees.glb), a photographic leaf-spray atlas, and where the LIDAR says each tree stands (trees.json)."""
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

if __name__ == "__main__":
    _root = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(_root / "tools"))
    sys.path.insert(0, str(_root / "tools" / "world"))

import glb
from sprites import bled

GREENS = [(68, 92, 40), (78, 100, 44), (58, 80, 34), (88, 108, 48), (72, 94, 46)]
KINDS = ("lime", "oak", "birch", "conifer", "willow", "plum")
# 4 x 4 grid of 512 x 512 cells on a 2048 x 2048 power-of-two sheet so mipmap levels never mix across cells.
GRID = 4
CELL = 512
SHEET = GRID * CELL
# Cell (col, row) positions for each kind. Lime (row 0) and oak (row 1) mirror each other so far_lime can shift v by -0.25 for oak.
CELLS = {
    "lime": [(0, 0), (1, 0), (2, 0), (3, 0)],
    "oak": [(0, 1), (1, 1), (2, 1), (3, 1)],
    "conifer": [(0, 2), (1, 2)],
    "birch": [(2, 2), (3, 2)],
    "willow": [(0, 3), (1, 3)],
    "plum": [(2, 3), (3, 3)],
}
# CC0 ambientCG photographic leaf sets in assets-src/leaf-sets/: (assetId, rotate_deg_to_point_right, flip_h, narrow_y, target_rgb).
PHOTO_SETS = {
    "lime": ("LeafSet023", 0, False, 1.0, (80, 104, 46)),
    "oak": ("LeafSet016", -90, False, 1.0, (72, 94, 42)),
    "birch": ("LeafSet024", -90, False, 0.90, (92, 118, 52)),
    "conifer": ("LeafSet019", 0, True, 1.0, (48, 72, 35)),
    "willow": ("LeafSet022", -90, False, 0.44, (86, 108, 60)),
    "plum": ("LeafSet024", -90, False, 0.85, (86, 40, 46)),
}


def cell_uv(col, row):
    """Bottom-left corner and span of one 512 x 512 cell in glTF UV space, inset slightly against linear filtering bleed."""
    gap = 0.0025
    step = 1.0 / GRID
    return np.array([col * step + gap, 1.0 - (row + 1) * step + gap]), np.array([step - 2 * gap, step - 2 * gap])


def _extract_photo_leaves(root, kind):
    """Extract individual CC0 photographic leaves from assets-src/leaf-sets/, oriented stalk-left to tip-right and graded for June."""
    aid, rot, flip_h, narrow_y, target = PHOTO_SETS[kind]
    folder = root / "assets-src" / "leaf-sets"
    col_path = folder / f"{aid}_2K-PNG_Color.png"
    op_path = folder / f"{aid}_2K-PNG_Opacity.png"
    if not col_path.exists() or not op_path.exists():
        raise FileNotFoundError(f"Missing CC0 leaf photo set {aid} in {folder}")
    col = np.asarray(Image.open(col_path).convert("RGB"), "f4")
    op = np.asarray(Image.open(op_path).convert("L"), "f4")
    mask = op > 128
    mean = np.maximum(col[mask].mean(0), 1.0)
    tgt = np.array(target, "f4")
    if kind == "plum":
        lum = (col[..., 0] * 0.299 + col[..., 1] * 0.587 + col[..., 2] * 0.114) / max(float(mean @ [0.299, 0.587, 0.114]), 1.0)
        var = (col - mean) * 0.18
        graded = np.clip(tgt * (lum[..., None] ** 1.15) + var, 0, 255)
    else:
        graded = col * (tgt / mean)
        luma = graded[..., 0] * 0.299 + graded[..., 1] * 0.587 + graded[..., 2] * 0.114
        sat = 0.86 if kind != "conifer" else 0.90
        graded = np.clip(luma[..., None] + (graded - luma[..., None]) * sat, 0, 255)
    lbl, _ = ndimage.label(mask)
    objs = ndimage.find_objects(lbl)
    sprites = []
    for idx, sl in enumerate(objs, 1):
        sub_mask = lbl[sl] == idx
        if int(sub_mask.sum()) < 15000:
            continue
        pad = 6
        y0, y1 = max(0, sl[0].start - pad), min(col.shape[0], sl[0].stop + pad)
        x0, x1 = max(0, sl[1].start - pad), min(col.shape[1], sl[1].stop + pad)
        a = op[y0:y1, x0:x1].copy()
        comp = np.zeros_like(mask[y0:y1, x0:x1])
        comp[sl[0].start - y0:sl[0].stop - y0, sl[1].start - x0:sl[1].stop - x0] = sub_mask
        a = np.where(ndimage.binary_dilation(comp, iterations=2), a, 0.0)
        rgba = np.concatenate([graded[y0:y1, x0:x1], a[..., None]], axis=2).astype("u1")
        im = Image.fromarray(rgba, "RGBA")
        if rot:
            im = im.rotate(rot, expand=True, resample=Image.BICUBIC)
        if flip_h:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        if abs(narrow_y - 1.0) > 0.01:
            im = im.resize((im.width, max(8, int(round(im.height * narrow_y)))), Image.LANCZOS)
        sprites.append(im)
    if not sprites:
        raise ValueError(f"No leaf components extracted from {aid}")
    return sprites


def _paste_leaf(canvas, leaf_im, stalk_xy, angle_rad, length_px, rng, shade=1.0, flip=False, shadow=True):
    """Paste one photographic leaf rotated from stalk_xy along angle_rad, with subtle tone variation and crisp micro-shadow."""
    im = leaf_im.transpose(Image.FLIP_TOP_BOTTOM) if flip else leaf_im
    scale = length_px / max(im.width, 1)
    nw, nh = max(4, int(round(im.width * scale))), max(4, int(round(im.height * scale)))
    im = im.resize((nw, nh), Image.LANCZOS)
    arr = np.asarray(im, "f4")
    # Crisp vein/edge micro-contrast plus natural leaf-to-leaf variation.
    warm = rng.uniform(-0.08, 0.09)
    tint = np.array([1.0 + warm, 1.0 + warm * 0.35, 1.0 - warm * 0.75], "f4") * shade * rng.uniform(0.84, 1.16)
    arr[..., :3] = np.clip(arr[..., :3] * tint, 0, 255)
    tinted = Image.fromarray(arr.astype("u1"), "RGBA")
    pad = int(np.hypot(nw, nh)) + 6
    box = Image.new("RGBA", (pad * 2, pad * 2), (0, 0, 0, 0))
    box.paste(tinted, (pad, pad - nh // 2))
    rot = box.rotate(-np.degrees(angle_rad), resample=Image.BICUBIC)
    dx, dy = int(round(stalk_xy[0] - pad)), int(round(stalk_xy[1] - pad))
    if shadow:
        s_a = rot.getchannel("A").filter(ImageFilter.GaussianBlur(max(1.0, length_px * 0.045)))
        sh = Image.new("RGBA", rot.size, (8, 12, 5, 0))
        sh.putalpha(s_a.point(lambda v: int(v * 0.42)))
        x0, y0 = max(0, dx + 2), max(0, dy + 3)
        x1, y1 = min(canvas.width, dx + 2 + rot.width), min(canvas.height, dy + 3 + rot.height)
        if x1 > x0 and y1 > y0:
            crop_c = np.asarray(canvas.crop((x0, y0, x1, y1)), "f4")
            crop_s = np.asarray(sh.crop((x0 - (dx + 2), y0 - (dy + 3), x1 - (dx + 2), y1 - (dy + 3))), "f4")
            sa = (crop_s[..., 3:4] / 255.0) * (crop_c[..., 3:4] > 20)
            crop_c[..., :3] = crop_c[..., :3] * (1.0 - sa) + crop_s[..., :3] * sa
            canvas.paste(Image.fromarray(np.clip(crop_c, 0, 255).astype("u1"), "RGBA"), (x0, y0))
    canvas.alpha_composite(rot, (dx, dy))


def _draw_twig(draw, pts, w0, w1, colour=(62, 50, 36)):
    """Draw a gently tapering woody twig along a polyline."""
    n = max(1, len(pts) - 1)
    for i, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
        w = max(1, int(round(w0 + (w1 - w0) * (i + 0.5) / n)))
        draw.line((*a, *b), fill=(*colour, 255), width=w)
        if w >= 3:
            lit = tuple(min(255, int(c * 1.25)) for c in colour)
            draw.line((a[0], a[1] - 1, b[0], b[1] - 1), fill=(*lit, 255), width=max(1, w // 3))


def _grow_twig(rng, start, angle, length, steps, curve, wiggle):
    pts = [np.array(start, float)]
    a = angle
    dl = length / steps
    for _ in range(steps):
        a += curve + rng.gauss(0, wiggle)
        pts.append(pts[-1] + np.array([np.cos(a), np.sin(a)]) * dl)
    return pts, a


def spray(kind, variant, leaves, size=CELL, seed=23):
    """Build one fine-scaled, tightly framed photographic leaf spray with branching twigs, dappled sky gaps and feathery broken edges."""
    rng = random.Random(seed + KINDS.index(kind) * 41 + variant * 17)
    k = 2
    s = size * k
    canvas = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    margin = s * 0.028
    inside = lambda p: margin < p[0] < s - margin and margin < p[1] < s - margin
    twigs = []
    placements = []

    if kind in ("lime", "oak", "plum"):
        # Multi-forked asymmetrical branch filling ~88% of the cell tightly, with 140-200 SMALL leaves and real dappled gaps.
        stem_x = s * rng.uniform(0.36, 0.64)
        stem_y = s * rng.uniform(0.90, 0.95)
        base_a = -np.pi / 2 + rng.uniform(-0.22, 0.22)
        main_pts, _ = _grow_twig(rng, (stem_x, stem_y), base_a, s * rng.uniform(0.76, 0.84), 10, rng.uniform(-0.03, 0.03), 0.11)
        twigs.append((main_pts, s * 0.0085, s * 0.0028))
        branches = [main_pts]
        # 6-7 spreading lateral limbs + secondary forklets creating distinct sub-clusters with real air windows between them.
        n_lat = 7 if kind != "plum" else 6
        for i in range(n_lat):
            idx = max(1, min(len(main_pts) - 2, int(1 + i * (len(main_pts) - 2) / n_lat)))
            side = 1 if (i + variant) % 2 == 0 else -1
            seg_d = main_pts[idx] - main_pts[idx - 1]
            seg_a = np.arctan2(seg_d[1], seg_d[0])
            ba = seg_a + side * rng.uniform(0.55, 1.15)
            # Lower/middle branches reach wide across the cell; upper branches taper into a feathery asymmetrical tip.
            reach_f = 0.95 - 0.55 * ((idx / len(main_pts)) ** 1.3)
            blen = s * rng.uniform(0.34, 0.48) * reach_f
            bpts, _ = _grow_twig(rng, main_pts[idx], ba, blen, 6, side * rng.uniform(-0.04, 0.05), 0.14)
            twigs.append((bpts, s * 0.0052, s * 0.0018))
            branches.append(bpts)
            for fork_at in (2, 4):
                if blen > s * 0.22 and fork_at < len(bpts) - 1:
                    s_side = -side if fork_at == 2 else side
                    sa = ba + s_side * rng.uniform(0.45, 0.92)
                    spts, _ = _grow_twig(rng, bpts[fork_at], sa, blen * rng.uniform(0.45, 0.68), 4, 0.0, 0.16)
                    twigs.append((spts, s * 0.0032, s * 0.0013))
                    branches.append(spts)

        # Small crisp individual leaves so every tree reads as thousands of tiny leaves, NOT big flat paddles.
        leaf_long = {"lime": (0.056, 0.088), "oak": (0.064, 0.098), "plum": (0.052, 0.082)}[kind]
        density = {"lime": 18, "oak": 15, "plum": 15}[kind]
        min_gap = s * {"lime": 0.024, "oak": 0.030, "plum": 0.025}[kind]
        placed_centres = []
        for bpts in branches:
            total_l = sum(np.linalg.norm(b - a) for a, b in zip(bpts[:-1], bpts[1:]))
            count = max(5, int(round(density * (total_l / (s * 0.34)))))
            for j in range(count):
                f = (j + rng.uniform(0.10, 0.90)) / count
                seg_f = f * (len(bpts) - 1)
                si = min(len(bpts) - 2, int(seg_f))
                u = seg_f - si
                at = bpts[si] * (1 - u) + bpts[si + 1] * u
                d = bpts[si + 1] - bpts[si]
                ta = np.arctan2(d[1], d[0])
                sides = (1, -1) if (f > 0.78 and rng.random() < 0.7) else (1 if j % 2 == 0 else -1,)
                for side in sides:
                    la = ta + side * rng.uniform(0.32, 1.22) if f < 0.92 else ta + rng.uniform(-0.42, 0.42)
                    lpx = s * rng.uniform(*leaf_long) * (0.80 + 0.30 * (1.0 - abs(f - 0.65)))
                    centre = at + np.array([np.cos(la), np.sin(la)]) * (lpx * 0.5)
                    tip = at + np.array([np.cos(la), np.sin(la)]) * lpx
                    if not (inside(at) and inside(tip)):
                        continue
                    # Enforce spacing on the front layer so leaves stay distinct with tiny dappled air gaps instead of clumping into a solid blob!
                    if sum(1 for c in placed_centres if np.hypot(*(centre - c)) < min_gap) >= 2:
                        continue
                    placed_centres.append(centre)
                    depth = rng.random() * 0.65 + 0.35 * f
                    shade = 0.62 + 0.52 * depth
                    jitter = np.array([rng.gauss(0, s * 0.006), rng.gauss(0, s * 0.006)])
                    placements.append((depth, at + jitter, la, lpx, shade))

    elif kind == "birch":
        # Airy, lacy birch twigs spanning the full cell with 170+ tiny serrated leaves and wide open sky windows.
        for t in range(4):
            sx = s * (0.14 + 0.24 * t + rng.uniform(-0.05, 0.05))
            sy = s * rng.uniform(0.06, 0.18)
            a0 = np.pi / 2 + rng.uniform(-0.45, 0.45)
            pts, _ = _grow_twig(rng, (sx, sy), a0, s * rng.uniform(0.68, 0.84), 9, rng.uniform(-0.04, 0.04), 0.14)
            twigs.append((pts, s * 0.0040, s * 0.0014))
            sub_list = [pts]
            for k_f in (2, 4, 6):
                if k_f < len(pts) - 1:
                    side = 1 if (k_f + t + variant) % 2 else -1
                    d = pts[k_f] - pts[k_f - 1]
                    sa = np.arctan2(d[1], d[0]) + side * rng.uniform(0.40, 0.92)
                    spts, _ = _grow_twig(rng, pts[k_f], sa, s * rng.uniform(0.20, 0.32), 4, side * 0.03, 0.16)
                    twigs.append((spts, s * 0.0026, s * 0.0011))
                    sub_list.append(spts)
            for bpts in sub_list:
                n_l = 14 if bpts is pts else 8
                for j in range(n_l):
                    f = (j + rng.uniform(0.1, 0.9)) / n_l
                    si = min(len(bpts) - 2, int(f * (len(bpts) - 1)))
                    u = f * (len(bpts) - 1) - si
                    at = bpts[si] * (1 - u) + bpts[si + 1] * u
                    d = bpts[si + 1] - bpts[si]
                    ta = np.arctan2(d[1], d[0])
                    side = 1 if j % 2 == 0 else -1
                    la = ta + side * rng.uniform(0.42, 1.08)
                    lpx = s * rng.uniform(0.042, 0.068)
                    tip = at + np.array([np.cos(la), np.sin(la)]) * lpx
                    if inside(at) and inside(tip):
                        depth = rng.random() * 0.6 + 0.4 * f
                        placements.append((depth, at, la, lpx, 0.70 + 0.42 * depth))

    elif kind == "willow":
        # Lush arched top cluster breaking into 5-6 graceful drooping curved weeping tresses with staggered wispy tips and open gaps.
        n_tresses = 6 if variant == 0 else 5
        centres = np.linspace(0.11, 0.89, n_tresses) + np.array([rng.uniform(-0.04, 0.04) for _ in range(n_tresses)])
        for i, cx in enumerate(centres):
            env = 0.82 + 0.24 * np.sin(np.pi * (i + 0.5) / n_tresses)
            tress_len = s * rng.uniform(0.66, 0.92) * env
            top_y = s * rng.uniform(0.03, 0.10)
            sway = rng.uniform(-0.08, 0.08)
            for shoot in range(3 if 0 < i < n_tresses - 1 else 2):
                sx = s * cx + rng.uniform(-0.055, 0.055) * s
                slen = tress_len * rng.uniform(0.68, 1.02)
                a0 = np.pi / 2 + sway + rng.uniform(-0.20, 0.20)
                pts, _ = _grow_twig(rng, (sx, top_y + rng.uniform(0, s * 0.05)), a0, slen, 11, -sway * 0.07, 0.07)
                twigs.append((pts, s * 0.0032, s * 0.0012))
                n_l = max(12, int(round(22 * slen / (s * 0.75))))
                for j in range(n_l):
                    f = (j + rng.uniform(0.08, 0.92)) / n_l
                    si = min(len(pts) - 2, int(f * (len(pts) - 1)))
                    u = f * (len(pts) - 1) - si
                    at = pts[si] * (1 - u) + pts[si + 1] * u
                    d = pts[si + 1] - pts[si]
                    ta = np.arctan2(d[1], d[0])
                    side = 1 if j % 2 == 0 else -1
                    la = ta + side * rng.uniform(0.18, 0.48)
                    taper = 1.0 - 0.34 * (f ** 1.5)
                    lpx = s * rng.uniform(0.068, 0.102) * taper
                    tip = at + np.array([np.cos(la), np.sin(la)]) * lpx
                    if inside(at) and inside(tip):
                        depth = 0.20 + 0.45 * rng.random() + 0.35 * f
                        placements.append((depth, at, la, lpx, 0.66 + 0.44 * depth))

    elif kind == "conifer":
        # Lush broad fanning cypress/fir bough pad filling ~85% width x 92% height, with dark shadowed base and crisp feathery needle tips.
        stem_x = s * (0.50 + rng.uniform(-0.04, 0.04))
        stem_y = s * 0.93
        main_pts, _ = _grow_twig(rng, (stem_x, stem_y), -np.pi / 2 + rng.uniform(-0.08, 0.08), s * 0.80, 9, rng.uniform(-0.02, 0.02), 0.06)
        twigs.append((main_pts, s * 0.012, s * 0.003))
        sub_boughs = [main_pts]
        # 6 wide fanning lateral boughlets so the conifer spray fills out a real bushy bough pad, not a narrow stick.
        for i in range(6):
            idx = 1 + i
            side = 1 if (i + variant) % 2 == 0 else -1
            ba = -np.pi / 2 + side * rng.uniform(0.65, 1.18) * (1.0 - 0.25 * (i / 6))
            blen = s * rng.uniform(0.32, 0.44) * (1.05 - 0.55 * (i / 6))
            bpts, _ = _grow_twig(rng, main_pts[idx], ba, blen, 5, -side * 0.03, 0.08)
            twigs.append((bpts, s * 0.006, s * 0.002))
            sub_boughs.append(bpts)
        for bi, bpts in enumerate(sub_boughs):
            n_fans = 20 if bi == 0 else 9
            for j in range(n_fans):
                f = (j + rng.uniform(0.05, 0.95)) / n_fans
                si = min(len(bpts) - 2, int(f * (len(bpts) - 1)))
                u = f * (len(bpts) - 1) - si
                at = bpts[si] * (1 - u) + bpts[si + 1] * u
                d = bpts[si + 1] - bpts[si]
                ta = np.arctan2(d[1], d[0])
                side = 1 if j % 2 == 0 else -1
                la = ta + rng.uniform(-0.28, 0.28) if f > 0.82 else ta + side * rng.uniform(0.30, 0.92)
                fan_len = s * rng.uniform(0.22, 0.34) * (1.08 - 0.40 * f)
                tip = at + np.array([np.cos(la), np.sin(la)]) * fan_len
                if inside(at) and inside(tip):
                    depth = 0.22 * rng.random() + 0.52 * f + (0.26 if bi > 0 else 0.0)
                    shade = 0.58 + 0.54 * min(1.0, depth)
                    placements.append((depth, at, la, fan_len, shade))

    placements.sort(key=lambda item: item[0])
    split = int(len(placements) * 0.35)
    twig_colour = {"plum": (54, 42, 40), "birch": (74, 62, 52), "conifer": (66, 46, 32), "willow": (72, 66, 42)}.get(kind, (62, 50, 36))
    for depth, at, la, lpx, shade in placements[:split]:
        _paste_leaf(canvas, rng.choice(leaves), at, la, lpx, rng, shade=shade, flip=rng.random() < 0.5, shadow=True)
    for pts, w0, w1 in twigs:
        _draw_twig(draw, pts, w0, w1, twig_colour)
    for depth, at, la, lpx, shade in placements[split:]:
        _paste_leaf(canvas, rng.choice(leaves), at, la, lpx, rng, shade=shade, flip=rng.random() < 0.5, shadow=True)
    out = canvas.resize((size, size), Image.LANCZOS)
    # Close isolated 1-pixel interior alpha pinholes that sparkle during motion while keeping all real sky gaps crisp.
    a_arr = np.asarray(out.getchannel("A"))
    closed = ndimage.binary_closing(a_arr >= 112, structure=np.ones((3, 3)))
    pinhole = closed & (a_arr < 112)
    if pinhole.any():
        a_clean = np.where(pinhole, 165, a_arr).astype("u1")
        out.putalpha(Image.fromarray(a_clean, "L"))
    # Crisp unsharp mask on RGB only so fine leaf edges and veins stay sharp at 512 x 512.
    rgb = out.convert("RGB").filter(ImageFilter.UnsharpMask(radius=1.1, percent=75, threshold=2))
    out = Image.merge("RGBA", (*rgb.split(), out.getchannel("A")))
    return out


def leaf_texture(path, root=None):
    """Compose all 16 photographic spray cells onto a 2048 x 2048 sheet, bleeding colour per cell so mipmaps never fringe or cross-bleed."""
    root = Path(root) if root is not None else Path(__file__).resolve().parent.parent.parent
    sheet = Image.new("RGBA", (SHEET, SHEET), (0, 0, 0, 0))
    for kind in KINDS:
        photos = _extract_photo_leaves(root, kind)
        fallback = PHOTO_SETS[kind][4]
        for v_idx, (col, row) in enumerate(CELLS[kind]):
            tile = bled(spray(kind, v_idx, photos, size=CELL), fallback)
            sheet.paste(tile, (col * CELL, row * CELL))
    sheet.save(path, quality=92, method=6, exact=True)


def hedge_texture(folder, size=512, seed=8):
    """Clipped hedge, seamless and 1 m square: hedge_c.webp and hedge_n.webp."""
    rng, k = random.Random(seed), 2
    s = size * k
    colour, height = Image.new("RGB", (s, s), (12, 16, 7)), Image.new("L", (s, s), 0)
    paint, relief = ImageDraw.Draw(colour), ImageDraw.Draw(height)
    count = 5200
    for i in range(count):
        depth = i / count
        x, y, a = rng.uniform(0, s), rng.uniform(0, s), rng.uniform(0, 2 * np.pi)
        long, wide = s * rng.uniform(.022, .036), s * rng.uniform(.010, .016)
        along, across = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        base = np.array(rng.choice(GREENS)) * (.28 + .75 * depth) * rng.uniform(.8, 1.2)
        for dx in (-s, 0, s):
            for dy in (-s, 0, s):
                c = np.array([x + dx, y + dy])
                if not (-long < c[0] < s + long and -long < c[1] < s + long):
                    continue
                for side, light in ((1, 1.1), (-1, .85)):
                    paint.polygon([tuple(c - along * long), tuple(c + across * wide * side), tuple(c + along * long)], fill=tuple(np.clip(base * light, 0, 255).astype(int)))
                relief.polygon([tuple(c - along * long), tuple(c + across * wide), tuple(c + along * long), tuple(c - across * wide)], fill=int(60 + 190 * depth))
    colour.resize((size, size), Image.LANCZOS).save(folder / "hedge_c.webp", quality=88, method=6)
    z = ndimage.gaussian_filter(np.asarray(height.resize((size, size), Image.LANCZOS)).astype(float), 1, mode="wrap") / 255 * 14
    gx, gy = (np.roll(z, -1, 1) - np.roll(z, 1, 1)) / 2, (np.roll(z, -1, 0) - np.roll(z, 1, 0)) / 2
    n = np.stack([-gx, gy, np.ones_like(z)], 2)
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    Image.fromarray((n * 127.5 + 127.5).astype("u1")).save(folder / "hedge_n.webp", quality=88, method=6)


def branch_tube(out, pts, radii, sides=6, flare=0.0, ao_ends=(0.55, 0.40)):
    """Multi-segment smooth curved trunk or branch using parallel transport, with optional root buttress fluting."""
    pts = [np.asarray(p, "f4") for p in pts]
    n_rings = len(pts)
    tangents = []
    for i in range(n_rings):
        if i == 0:
            t = pts[1] - pts[0]
        elif i == n_rings - 1:
            t = pts[-1] - pts[-2]
        else:
            t = pts[i + 1] - pts[i - 1]
        tangents.append(t / max(float(np.linalg.norm(t)), 1e-6))
    t0 = tangents[0]
    ref = np.array([0.0, 0.0, 1.0]) if abs(t0[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = np.cross(t0, ref)
    x /= max(float(np.linalg.norm(x)), 1e-6)
    y = np.cross(t0, x)

    theta = np.linspace(0, 2 * np.pi, sides + 1)
    ct, st = np.cos(theta), np.sin(theta)
    u_scale = max(1, round(float(radii[0]) * 6.5))
    base = sum(len(p) for p in out["position"])
    ring_pos, ring_nrm, ring_uv, ring_ao = [], [], [], []
    dist = 0.0
    for i in range(n_rings):
        if i > 0:
            dist += float(np.linalg.norm(pts[i] - pts[i - 1]))
            ti = tangents[i]
            x = x - ti * float(np.dot(x, ti))
            x /= max(float(np.linalg.norm(x)), 1e-6)
            y = np.cross(ti, x)
        n = ct[:, None] * x + st[:, None] * y
        r = float(radii[i])
        if flare > 0.0 and i == 0:
            r_ring = r * (1.0 + flare * (0.55 + 0.45 * np.cos(theta * 5.0 + 0.4)))
        elif flare > 0.0 and i == 1:
            r_ring = r * (1.0 + flare * 0.25 * (0.55 + 0.45 * np.cos(theta * 5.0 + 0.4)))
        else:
            r_ring = np.full(sides + 1, r)
        ring_pos.append(pts[i] + n * r_ring[:, None])
        ring_nrm.append(n)
        ring_uv.append(np.column_stack([theta / (2 * np.pi) * u_scale, np.full(sides + 1, pts[0][2] + dist)]))
        f = i / max(1, n_rings - 1)
        ring_ao.append(np.full(sides + 1, ao_ends[0] * (1 - f) + ao_ends[1] * f))

    pos = np.concatenate(ring_pos)
    nrm = np.concatenate(ring_nrm)
    uvs = np.concatenate(ring_uv)
    ao = np.concatenate(ring_ao)
    stride = sides + 1
    faces = []
    for r in range(n_rings - 1):
        i0 = np.arange(sides) + r * stride
        i1 = i0 + stride
        f = np.concatenate([np.column_stack([i0, i0 + 1, i1 + 1]), np.column_stack([i0, i1 + 1, i1])])
        faces.append(f)
    f_all = np.concatenate(faces)
    q = pos[f_all[0]]
    if np.cross(q[1] - q[0], q[2] - q[0]) @ nrm[f_all[0, 0]] < 0:
        f_all = f_all[:, [0, 2, 1]]
    out["position"].append(pos)
    out["normal"].append(nrm)
    out["uv"].append(uvs)
    out["index"].append(f_all + base)
    out["ao"].append(ao)


def _skeleton(kind, shape, rng, detailed, bark):
    """
    Build a hierarchical trunk -> primary limbs -> secondary branches skeleton for one tree (1 m tall),
    returning foliage lobes as (centre, radius_xy, radius_z, tag).
    RNG consumption is strictly identical whether detailed is True or False so far models match near silhouettes 1:1.
    """
    up = lambda x, y, z: np.array([x, y, z], "f4")
    lobes = []

    if kind in ("lime", "oak", "plum"):
        # Full billowing rounded-domed crowns (never flat-topped umbrellas), with lower draping outer boughs and two distinct shapes for lime & oak.
        params = {
            ("lime", 0): dict(thick=0.022, fork=0.25, top=0.92, reach=0.28, limbs=5, crown_bias=0.04, gnarl=0.014),
            ("lime", 1): dict(thick=0.023, fork=0.21, top=0.90, reach=0.32, limbs=5, crown_bias=0.02, gnarl=0.022),
            ("oak", 0): dict(thick=0.030, fork=0.21, top=0.88, reach=0.37, limbs=5, crown_bias=0.00, gnarl=0.034),
            ("oak", 1): dict(thick=0.028, fork=0.25, top=0.92, reach=0.33, limbs=5, crown_bias=0.03, gnarl=0.030),
            ("plum", 0): dict(thick=0.022, fork=0.22, top=0.84, reach=0.29, limbs=4, crown_bias=0.01, gnarl=0.022),
        }[(kind, shape)]
        thick = params["thick"]
        lean = rng.normal(0, 0.014, 2) if shape == 0 else np.array([0.022, -0.016]) + rng.normal(0, 0.008, 2)
        f_z = params["fork"]
        trunk_top = f_z + 0.17
        t_pts_near = [
            up(0, 0, -0.02),
            up(lean[0] * 0.2, lean[1] * 0.2, f_z * 0.35),
            up(lean[0] * 0.65, lean[1] * 0.65, f_z),
            up(lean[0], lean[1], trunk_top),
        ]
        if detailed:
            branch_tube(bark, t_pts_near, [thick * 1.38, thick * 1.02, thick * 0.88, thick * 0.48], sides=8, flare=0.36, ao_ends=(0.48, 0.34))
        else:
            t_pts_far = [up(0, 0, -0.02), up(lean[0] * 0.55, lean[1] * 0.55, f_z), up(lean[0], lean[1], trunk_top + 0.05)]
            branch_tube(bark, t_pts_far, [thick * 1.34, thick * 0.88, thick * 0.14], sides=6, flare=0.18, ao_ends=(0.48, 0.34))

        n_limbs = params["limbs"]
        base_angles = np.linspace(0, 2 * np.pi, n_limbs, endpoint=False) + rng.uniform(0, 0.6)
        if shape == 1:
            base_angles += np.array([0.0, -0.26, 0.24, -0.18, 0.18][:n_limbs])
        for i in range(n_limbs):
            frac = i / max(1, n_limbs - 1)
            z0 = f_z + (trunk_top - f_z) * (0.04 + 0.92 * frac)
            root_xy = lean * (z0 / trunk_top)
            a = float(base_angles[i] + rng.uniform(-0.20, 0.20))
            dir_xy = np.array([np.cos(a), np.sin(a)])
            # Lower limbs reach wider; upper limbs curve up into a full rounded dome.
            reach = params["reach"] * rng.uniform(0.80, 1.12) * (1.06 - 0.32 * frac)
            z_tip = float(np.clip(params["fork"] + 0.18 + (params["top"] - params["fork"] - 0.16) * (0.20 + 0.68 * frac + rng.uniform(-0.08, 0.12)), 0.36, 0.88))
            p0 = up(root_xy[0] - dir_xy[0] * thick * 0.22, root_xy[1] - dir_xy[1] * thick * 0.22, z0 - 0.015)
            mid_z = z0 + (z_tip - z0) * (0.50 if kind == "lime" else 0.44) + params["crown_bias"]
            gnarl = rng.normal(0, params["gnarl"], 3)
            p1 = up(root_xy[0] + dir_xy[0] * reach * 0.52 + gnarl[0], root_xy[1] + dir_xy[1] * reach * 0.52 + gnarl[1], mid_z + gnarl[2] * 0.5)
            p2 = up(root_xy[0] + dir_xy[0] * reach, root_xy[1] + dir_xy[1] * reach, z_tip)
            r0 = thick * (0.54 - 0.08 * frac)
            if detailed:
                branch_tube(bark, [p0, p1, p2], [r0 * 1.14, r0 * 0.58, 0.0045], sides=5, ao_ends=(0.34, 0.44))
            elif i < (2 if kind == "plum" else 3):
                branch_tube(bark, [p0, p2 * 0.85 + p0 * 0.15], [r0, 0.005], sides=4, ao_ends=(0.34, 0.44))

            for sub in (-1, 1):
                sa = a + sub * rng.uniform(0.42, 0.78)
                s_dir = np.array([np.cos(sa), np.sin(sa)])
                s_reach = reach * rng.uniform(0.38, 0.58)
                # One sub-branch drapes gently outward/lower so crowns don't look cropped flat underneath; the other rises into the dome.
                s_dz = rng.uniform(-0.06, 0.06) if sub < 0 else rng.uniform(0.08, 0.20)
                s_bend = rng.uniform(0.01, 0.04)
                s_root = p1 if sub < 0 else (p1 * 0.45 + p2 * 0.55)
                s_tip = s_root + up(s_dir[0] * s_reach, s_dir[1] * s_reach, s_dz)
                s_tip[2] = float(np.clip(s_tip[2], 0.28, 0.92))
                if detailed:
                    s_mid = (s_root + s_tip) * 0.5 + up(0, 0, s_bend)
                    branch_tube(bark, [s_root, s_mid, s_tip], [r0 * 0.44, r0 * 0.24, 0.0028], sides=4, ao_ends=(0.32, 0.48))
                r_xy = rng.uniform(0.115, 0.155) * (1.10 if kind == "oak" else 1.00)
                lobes.append((s_tip, r_xy, r_xy * (0.78 if kind == "oak" else 0.88), "outer"))
            r_xy = rng.uniform(0.125, 0.165) * (1.10 if kind == "oak" else 1.02)
            lobes.append((p2 + up(0, 0, 0.02), r_xy, r_xy * (0.82 if kind == "oak" else 0.90), "outer"))

        # Ascending central leaders + coherent mid-crown mass (always 2 tubes of identical topology so shape 0 & 1 share one InstancedMesh).
        tops = (
            [(np.array([0.01, -0.01]), 0.03, 0.165, 0.13, "crown"), (np.array([-0.05, 0.04]), -0.22, 0.175, 0.14, "inner")]
            if shape == 0 else
            [(np.array([-0.09, 0.06]), 0.03, 0.155, 0.125, "crown"), (np.array([0.10, -0.05]), -0.04, 0.155, 0.125, "crown")]
        )
        for off, dz, rxy, rz, ltag in tops:
            p_top = up(lean[0] + off[0], lean[1] + off[1], params["top"] + dz)
            if detailed:
                p_mid = (t_pts_near[-1] + p_top) * 0.5 + up(off[0] * 0.25, off[1] * 0.25, 0.01)
                branch_tube(bark, [t_pts_near[-1], p_mid, p_top], [thick * 0.42, thick * 0.23, 0.003], sides=4, ao_ends=(0.32, 0.48))
            lobes.append((p_top, rxy, rz, ltag))
        # Coherent central upper-mid body lobe so crowns read as billowing masses with sky windows rather than separate pom-poms.
        lobes.append((up(lean[0] * 0.8, lean[1] * 0.8, (params["fork"] + params["top"]) * 0.56), 0.17, 0.14, "inner"))

    elif kind == "birch":
        lean = np.array([0.024, -0.015]) + rng.normal(0, 0.008, 2)
        zs = (-0.02, 0.16, 0.38, 0.62, 0.84, 0.95) if detailed else (-0.02, 0.22, 0.52, 0.80, 0.94)
        t_pts = [up(lean[0] * z * z, lean[1] * z * z, z) for z in zs]
        t_rad = [0.024, 0.0165, 0.013, 0.0095, 0.0055, 0.002] if detailed else [0.024, 0.016, 0.011, 0.006, 0.002]
        branch_tube(bark, t_pts, t_rad, sides=7 if detailed else 5, flare=0.26 if detailed else 0.14, ao_ends=(0.48, 0.58))
        n_b = 11
        for i in range(n_b):
            z = 0.28 + 0.60 * (i / max(1, n_b - 1))
            a = i * 2.399 + rng.uniform(-0.25, 0.25)
            out = 0.25 * np.sin(np.pi * (0.20 + 0.72 * (z - 0.26) / 0.68)) * rng.uniform(0.78, 1.15)
            root = up(lean[0] * z * z, lean[1] * z * z, z - 0.03)
            mid = root + up(np.cos(a) * out * 0.55, np.sin(a) * out * 0.55, 0.085)
            tip = root + up(np.cos(a) * out, np.sin(a) * out, 0.05)
            if detailed:
                branch_tube(bark, [root, mid, tip], [0.0055, 0.0032, 0.0014], sides=4, ao_ends=(0.44, 0.60))
            lobes.append((tip, rng.uniform(0.085, 0.12), rng.uniform(0.09, 0.125), "outer"))
        lobes.append((up(lean[0] * 0.9, lean[1] * 0.9, 0.92), 0.08, 0.085, "crown"))

    elif kind == "willow":
        thick = 0.030
        lean = np.array([0.022, 0.014]) + rng.normal(0, 0.008, 2)
        if detailed:
            t_pts = [up(0, 0, -0.02), up(lean[0] * 0.3, lean[1] * 0.3, 0.12), up(lean[0] * 0.75, lean[1] * 0.75, 0.28), up(lean[0], lean[1], 0.42)]
            branch_tube(bark, t_pts, [thick * 1.48, thick * 1.08, thick * 0.92, thick * 0.52], sides=8, flare=0.35, ao_ends=(0.45, 0.32))
        else:
            t_pts = [up(0, 0, -0.02), up(lean[0] * 0.5, lean[1] * 0.5, 0.22), up(lean[0], lean[1], 0.44)]
            branch_tube(bark, t_pts, [thick * 1.42, thick * 0.96, thick * 0.20], sides=6, flare=0.18, ao_ends=(0.45, 0.32))
        n_limbs = 5
        for i in range(n_limbs):
            frac = i / max(1, n_limbs - 1)
            z0 = 0.28 + 0.13 * frac
            a = i * (2 * np.pi / n_limbs) + rng.uniform(-0.28, 0.28)
            d_xy = np.array([np.cos(a), np.sin(a)])
            reach = rng.uniform(0.28, 0.38)
            peak_z = rng.uniform(0.75, 0.88)
            droop = rng.uniform(0.08, 0.15)
            p0 = up(lean[0] * (z0 / 0.42) - d_xy[0] * 0.01, lean[1] * (z0 / 0.42) - d_xy[1] * 0.01, z0)
            p1 = up(lean[0] + d_xy[0] * reach * 0.52, lean[1] + d_xy[1] * reach * 0.52, peak_z)
            p2 = up(lean[0] + d_xy[0] * reach, lean[1] + d_xy[1] * reach, peak_z - droop)
            if detailed:
                branch_tube(bark, [p0, p1, p2], [thick * 0.52, thick * 0.30, 0.005], sides=5, ao_ends=(0.30, 0.42))
            elif i < 3:
                branch_tube(bark, [p0, p1 * 0.85 + p0 * 0.15], [thick * 0.44, 0.006], sides=4, ao_ends=(0.30, 0.42))
            lobes.append((p1, 0.145, 0.14, "dome"))
            lobes.append((p2, 0.135, 0.28, "tress"))
            sa = a + (0.55 if i % 2 == 0 else -0.55)
            s_tip = p1 + up(np.cos(sa) * 0.15, np.sin(sa) * 0.15, -0.05)
            if detailed:
                branch_tube(bark, [p1, s_tip], [thick * 0.22, 0.0035], sides=4, ao_ends=(0.32, 0.42))
            lobes.append((s_tip, 0.125, 0.24, "tress"))
        lobes.append((up(lean[0], lean[1], 0.88), 0.18, 0.11, "dome"))

    else:
        # Conifer: lush tapered spire with 14 overlapping whorled tiers of sweeping boughs from base to spire tip.
        t_pts = [up(0, 0, -0.02), up(0, 0, 0.14), up(0.005, 0, 0.52), up(0, 0.005, 0.95)]
        t_rad = [0.028, 0.020, 0.011, 0.0025]
        branch_tube(bark, t_pts, t_rad, sides=7 if detailed else 5, flare=0.22 if detailed else 0.10, ao_ends=(0.42, 0.28))
        n_tiers = 14
        for tier in range(n_tiers):
            f = tier / max(1, n_tiers - 1)
            z = 0.05 + 0.88 * (f ** 0.94)
            r_tier = 0.35 * ((1.0 - f * 0.91) ** 0.78) * rng.uniform(0.90, 1.10)
            n_w = 5 if f < 0.72 else 4
            twist = tier * 0.75
            for w in range(n_w):
                a = twist + w * (2 * np.pi / n_w) + rng.uniform(-0.20, 0.20)
                b_len = r_tier * rng.uniform(0.86, 1.12)
                droop = -0.042 * (1.0 - f) + 0.032 * f
                tip = up(np.cos(a) * b_len, np.sin(a) * b_len, z + droop)
                if detailed and tier < 9 and w % 2 == 0:
                    branch_tube(bark, [up(0, 0, z), tip * [0.78, 0.78, 1.0]], [0.0065 * (1.0 - f * 0.6), 0.002], sides=4, ao_ends=(0.26, 0.34))
                lobes.append((tip, max(0.045, b_len * 0.48), 0.055, f))
        lobes.append((up(0, 0, 0.96), 0.045, 0.07, 1.0))

    return lobes


def _add_card(leaves, shade, p, x, y, w, h, soft, uv_corner, uv_span, inner, flip_u=False):
    """Append one leaf quad with subtle per-corner openness gradient for micro-volume."""
    base = len(leaves["position"]) * 4
    n = soft / max(float(np.linalg.norm(soft)), 1e-6)
    leaves["position"].append(np.array([p - x * w - y * h, p + x * w - y * h, p + x * w + y * h, p - x * w + y * h], "f4"))
    leaves["normal"].append(np.repeat(n[None], 4, 0).astype("f4"))
    u0, u1 = (1.0, 0.0) if flip_u else (0.0, 1.0)
    leaves["uv"].append((uv_corner + uv_span * np.array([[u0, 0.0], [u1, 0.0], [u1, 1.0], [u0, 1.0]])).astype("f4"))
    leaves["index"].append(np.array([[0, 1, 2], [0, 2, 3]], "u4") + base)
    lo = float(np.clip(inner * 0.88, 0.08, 1.0))
    hi = float(np.clip(inner * 1.08, 0.12, 1.0))
    shade.extend((lo, lo, hi, hi))


def tree(kind, seed, cards, card, detailed=True, shape=0):
    """Build one tree model (1 m tall, ~0.7 m nominal crown width) with hierarchical limbs, volumetric shading and photographic UVs."""
    rng = np.random.default_rng(seed)
    bark = {k: [] for k in ("position", "normal", "uv", "index", "ao")}
    leaves = {k: [] for k in ("position", "normal", "uv", "index")}
    lobes = _skeleton(kind, shape, rng, detailed, bark)
    shade = []
    # For far_oak, generate UV coordinates in lime's row so far_lime's shader shifts v by -0.25 for oak seamlessly.
    uv_kind = "lime" if (not detailed and kind == "oak") else kind
    uv_cells = [cell_uv(c, r) for c, r in CELLS[uv_kind]]
    crown_mid = np.array([0.0, 0.0, 0.56 if kind != "conifer" else 0.44], "f4")
    max_r = max((np.hypot(c[0], c[1]) + rxy for c, rxy, _, _ in lobes), default=0.35)

    for k in range(cards):
        uv_c, uv_s = uv_cells[k % len(uv_cells)]
        flip_u = bool(rng.random() < 0.5)
        c, rxy, rz, tag = lobes[k % len(lobes)]

        if kind == "conifer":
            tier_f = float(tag)
            dir_xy = np.array([c[0], c[1], 0.0], "f4")
            r_c = float(np.hypot(c[0], c[1]))
            out = dir_xy / max(r_c, 1e-4) if r_c > 0.02 else np.array([np.cos(k * 2.4), np.sin(k * 2.4), 0.0], "f4")
            radial = rng.uniform(0.32, 1.06) if detailed else rng.uniform(0.28, 0.92)
            jitter = np.array([rng.normal(0, rxy * 0.42), rng.normal(0, rxy * 0.42), rng.normal(0, 0.022)], "f4")
            p = np.array([c[0] * radial, c[1] * radial, c[2]], "f4") + jitter
            p[2] = float(np.clip(p[2], 0.04, 0.97))
            # Mix sweeping tiered fan boughs and angled exterior pads so the spire is full and layered from every view angle.
            if k % 2 == 0:
                y = out * rng.uniform(0.55, 0.85) + np.array([0.0, 0.0, -0.35 + 0.58 * tier_f], "f4")
                y /= max(float(np.linalg.norm(y)), 1e-5)
                x = np.cross(y, np.array([0.0, 0.0, 1.0]) + rng.normal(0, 0.22, 3))
            else:
                y = np.array([out[0] * 0.25 + rng.normal(0, 0.18), out[1] * 0.25 + rng.normal(0, 0.18), 1.0], "f4")
                y /= float(np.linalg.norm(y))
                x = np.cross(y, out + rng.normal(0, 0.40, 3))
            x /= max(float(np.linalg.norm(x)), 1e-5)
            w = card * rng.uniform(0.78, 1.20) * (1.12 - 0.50 * tier_f) * 0.5
            h = w * rng.uniform(0.95, 1.22)
            soft = out * 0.72 + np.array([0.0, 0.0, 0.45 + 0.25 * tier_f], "f4")
            rad_share = np.clip(np.hypot(p[0], p[1]) / max(r_c * 1.10, 0.08), 0.0, 1.0)
            inner = float(np.clip(0.16 + 0.62 * (rad_share ** 1.1) + 0.24 * tier_f, 0.10, 1.0))

        elif kind == "willow":
            d = rng.normal(size=3)
            d /= max(float(np.linalg.norm(d)), 1e-5)
            if tag == "dome":
                p = c + d * np.array([rxy, rxy, rz * 0.72]) * (rng.uniform(0.2, 1.0) ** 0.55)
                hang_mult = rng.uniform(1.05, 1.38)
            else:
                drop = (rng.random() ** 1.12) * max(0.05, c[2] - 0.18)
                p = np.array([c[0] + rng.normal(0, rxy * 0.60), c[1] + rng.normal(0, rxy * 0.60), c[2] - drop], "f4")
                hang_mult = rng.uniform(1.30, 1.75)
            out = np.array([p[0], p[1], 0.0], "f4")
            r_xy_p = float(np.hypot(p[0], p[1]))
            out = out / max(r_xy_p, 1e-4)
            y = np.array([out[0] * rng.uniform(-0.14, 0.08) + rng.normal(0, 0.08), out[1] * rng.uniform(-0.14, 0.08) + rng.normal(0, 0.08), 1.0], "f4")
            y /= float(np.linalg.norm(y))
            az = rng.uniform(0, np.pi)
            x_dir = np.array([np.cos(az), np.sin(az), 0.0], "f4")
            x = np.cross(y, np.cross(x_dir, y))
            x /= max(float(np.linalg.norm(x)), 1e-5)
            w = card * rng.uniform(0.80, 1.18) * 0.5
            h = w * hang_mult
            if p[2] - h < 0.10:
                p[2] = 0.10 + h
            soft = out * 0.72 + np.array([0.0, 0.0, 0.52], "f4")
            rad_share = np.clip(r_xy_p / max(max_r * 0.92, 0.15), 0.0, 1.0)
            z_share = np.clip((p[2] - 0.16) / 0.72, 0.0, 1.0)
            inner = float(np.clip(0.18 + 0.54 * (rad_share ** 1.1) + 0.30 * z_share, 0.12, 1.0))

        elif kind == "birch":
            d = rng.normal(size=3)
            d /= max(float(np.linalg.norm(d)), 1e-5)
            far = rng.uniform(0.25, 1.0) ** 0.55 if detailed else rng.uniform(0.18, 0.90) ** 0.60
            p = c + d * np.array([rxy, rxy, rz]) * far
            n = d * 0.55 + rng.normal(0, 0.55, 3) + np.array([0.0, 0.0, 0.25])
            n /= max(float(np.linalg.norm(n)), 1e-5)
            y = np.array([rng.normal(0, 0.35), rng.normal(0, 0.35), 1.0], "f4")
            y /= float(np.linalg.norm(y))
            x = np.cross(y, n)
            if float(np.linalg.norm(x)) < 1e-3:
                x = np.cross(y, np.array([1.0, 0.0, 0.0]))
            x /= float(np.linalg.norm(x))
            y = np.cross(n, x)
            y /= max(float(np.linalg.norm(y)), 1e-5)
            w = card * rng.uniform(0.76, 1.22) * 0.5
            h = w * rng.uniform(0.95, 1.20)
            crown_out = (p - crown_mid) / max(float(np.linalg.norm(p - crown_mid)), 1e-4)
            soft = crown_out * 0.62 + d * 0.38 + np.array([0.0, 0.0, 0.22], "f4")
            inner = float(np.clip(0.24 + 0.42 * np.clip((p[2] - 0.24) / 0.68, 0, 1) + 0.36 * far * max(0.0, d[2] * 0.5 + 0.5), 0.18, 1.0))

        else:
            d = rng.normal(size=3)
            d /= max(float(np.linalg.norm(d)), 1e-5)
            # Match far's outer lobe envelope tightly without letting lone peripheral cards stick out past the crown.
            far = rng.uniform(0.28, 1.0) ** 0.48 if detailed else rng.uniform(0.18, 0.80) ** 0.55
            p = c + d * np.array([rxy, rxy, rz]) * far
            n = d * 0.60 + rng.normal(0, 0.54, 3) + np.array([0.0, 0.0, 0.22])
            n /= max(float(np.linalg.norm(n)), 1e-5)
            ref = rng.normal(size=3)
            x = np.cross(n, ref)
            if float(np.linalg.norm(x)) < 1e-3:
                x = np.cross(n, np.array([0.0, 0.0, 1.0]))
            x /= float(np.linalg.norm(x))
            y = np.cross(n, x)
            # Smaller, finer cards on the outer perimeter for feathery sky silhouettes; fuller cards deeper inside for volume.
            edge_scale = (1.14 - 0.26 * far) if detailed else 1.0
            w = card * edge_scale * rng.uniform(0.80, 1.20) * 0.5
            h = w * rng.uniform(0.90, 1.12)
            crown_out = (p - crown_mid) / max(float(np.linalg.norm(p - crown_mid)), 1e-4)
            soft = crown_out * 0.55 + d * 0.45 + np.array([0.0, 0.0, 0.22], "f4")
            crown_dist = np.clip(np.hypot(p[0], p[1]) / max(max_r * 0.95, 0.18), 0.0, 1.0)
            z_open = np.clip((p[2] - 0.26) / 0.64, 0.0, 1.0)
            lobe_open = far * (0.45 + 0.55 * max(0.0, d[2] * 0.5 + 0.5))
            core_pen = 0.72 if tag == "inner" else 1.0
            # Per-card subtle brightness flutter keeps shaded undersides lively instead of flat.
            flutter = rng.uniform(0.88, 1.12)
            inner = float(np.clip((0.14 + 0.34 * crown_dist + 0.32 * z_open + 0.28 * lobe_open) * core_pen * flutter, 0.12, 1.0))

        _add_card(leaves, shade, p, x, y, w, h, soft, uv_c, uv_s, inner, flip_u=flip_u)

    bark_part = {k: np.concatenate(bark[k]) for k in ("position", "normal", "uv", "index")}
    bark_ao = np.concatenate(bark["ao"])
    leaf_part = {k: np.concatenate(leaves[k]) for k in ("position", "normal", "uv", "index")}
    count = len(bark_part["position"])
    leaf_part["index"] = leaf_part["index"] + count
    whole = {k: np.concatenate([bark_part[k], leaf_part[k]]) for k in bark_part}
    # Red is 1 for bark and 0 for leaves, green is 1 for white birch bark, and blue is sky openness / cavity AO.
    whole["colour"] = np.zeros((len(whole["position"]), 4), "f4") + [0, 0, 0, 1]
    whole["colour"][:count, 0] = 1.0
    whole["colour"][:count, 1] = float(kind == "birch")
    whole["colour"][:count, 2] = bark_ao
    whole["colour"][count:, 2] = shade
    return {"tree": whole}


# Cards and their size, near to and far away. Budgets keep detailed trees <= +20% of baseline and simple trees <= baseline.
MODELS = {
    "lime": (1060, 0.114, 56, 0.315),
    "oak": (1120, 0.122, 56, 0.325),
    "birch": (660, 0.115, 64, 0.255),
    "conifer": (920, 0.152, 62, 0.280),
    "willow": (760, 0.114, 60, 0.270),
    "plum": (700, 0.116, 46, 0.305),
}
TRUNK = {"lime": .021 * 1.25, "oak": .027 * 1.25, "birch": .0165, "conifer": .022, "willow": .028 * 1.25, "plum": .022 * 1.25}
SOLID_WITHIN = 60.0
SLIM = {"birch": .72, "conifer": .62, "willow": 1.25, "oak": 1.08}


def choose(tree, wet, urban, rng):
    """What kind of tree this is likely to be, from its height, its spread and how close it is to water."""
    _, _, height, radius = tree
    spread = radius * 2 / height
    if urban:
        return rng.choices(("lime", "birch"), (.8, .2))[0]
    if wet and height > 5.5 and rng.random() < .62:
        return "willow"
    if height < 6:
        return rng.choices(("plum", "birch", "conifer", "lime"), (.20, .25, .20, .35))[0]
    if spread < .5:
        return rng.choices(("birch", "conifer", "lime"), (.45, .38, .17))[0]
    return rng.choices(("lime", "oak", "birch", "conifer"), (.40, .40, .12, .08) if height < 14 else (.38, .54, .02, .06))[0]


def build_models(root, write_hedge=False):
    """Write public/assets/textures/leaves.webp and public/assets/trees.glb without touching trees.json."""
    root = Path(root)
    assets = root / "public" / "assets"
    leaf_texture(assets / "textures" / "leaves.webp", root=root)
    if write_hedge:
        hedge_texture(assets / "textures")
    nodes = []
    for i, (kind, (cards, size, few, big)) in enumerate(MODELS.items()):
        nodes.append(dict(name=f"near_{kind}", parts=tree(kind, 100 + i, cards, size, detailed=True, shape=0)))
        if kind in ("lime", "oak"):
            nodes.append(dict(name=f"near_{kind}_b", parts=tree(kind, 200 + i, cards, size, detailed=True, shape=1)))
        nodes.append(dict(name=f"far_{kind}", parts=tree(kind, 100 + i, few, big, detailed=False, shape=0)))
        if kind in ("lime", "oak"):
            nodes.append(dict(name=f"far_{kind}_b", parts=tree(kind, 200 + i, few, big, detailed=False, shape=1)))
    raw = root / "out" / "trees_raw.glb"
    raw.parent.mkdir(exist_ok=True)
    glb.write(raw, nodes, {"tree": {}})
    subprocess.run(["node", root / "tools" / "optimise.mjs", raw, assets / "trees.glb"], check=True, stdout=subprocess.DEVNULL)
    for node in nodes:
        part = node["parts"]["tree"]
        print(f"  {node['name']:14s} tris={len(part['index']):5d} verts={len(part['position']):5d}")


def build(world, line, height, root, lanes, blocked, water, urban):
    """Write the models and where each tree goes. Returns the trunks that a car could reach, as (x, y, radius)."""
    import shapely
    assets = root / "public" / "assets"
    build_models(root, write_hedge=True)
    t = np.array(world["trees"])
    spots = shapely.points(t[:, :2])
    gap = shapely.distance(spots, line)
    near = (gap < 140) & ~shapely.contains(blocked, spots) & (gap > 3.6)
    far, wet = gap >= 140, shapely.distance(spots, water) < 9
    paved = shapely.contains(urban, spots)
    z, rng = height(t[:, :2]), random.Random(77)
    out = dict(near={k: [] for k in KINDS}, far={k: [] for k in KINDS})
    trunks, beside = [], shapely.distance(spots, lanes)
    for p, h, n, f, w, u, g, road in zip(t, z, near, far, wet, paved, gap, beside):
        kind = choose(p, w, u, rng)
        room = (road - 1.9) * 2
        if n and kind == "conifer" and room < p[2] * .3:
            kind = "lime" if p[2] > 6 else "birch"
        width = np.clip(p[3] * 2, p[2] * .45, p[2] * 1.05) * SLIM.get(kind, 1)
        if n and kind == "conifer":
            width = min(width, room)
        if n:
            width = min(width, (road - .35) * .7 / TRUNK[kind])
            if g < SOLID_WITHIN:
                trunks.append((round(float(p[0]), 1), round(float(p[1]), 1), round(float(width / .7 * TRUNK[kind]), 2)))
        if n or f:
            out["near" if n else "far"][kind].append([round(float(v), 1) for v in (*p[:2], h, p[2], width)])
    (assets / "trees.json").write_text(json.dumps(out, separators=(",", ":")))
    print("trees", {k: {kind: len(v) for kind, v in kinds.items()} for k, kinds in out.items()})
    return trunks


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent.parent
    if "--build" in sys.argv:
        build_models(root)
    else:
        leaf_texture("/tmp/leaves.webp", root=root)
        image = Image.open("/tmp/leaves.webp")
        Image.alpha_composite(Image.new("RGBA", image.size, (170, 190, 215, 255)), image).convert("RGB").save("/tmp/leaves.png")
