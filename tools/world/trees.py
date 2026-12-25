"""Tree models (public/assets/trees.glb), a photographic leaf-spray atlas, and where the LIDAR says each tree stands (trees.json)."""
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

KINDS = ("lime", "oak", "birch", "conifer", "willow", "plum")
# 4 x 4 grid of 512 x 512 cells on a 2048 x 2048 power-of-two sheet so mipmap levels never mix across cells.
GRID = 4
CELL = 512
SHEET = GRID * CELL
# Cell (col, row) positions for detailed sprays and whole-bough simple-model cells.
# Row 0 (lime) and row 1 (oak) share identical columns so far_lime's -0.25 v shift maps directly to far_oak.
NEAR_CELLS = {
    "lime": [(0, 0), (1, 0)],
    "oak": [(0, 1), (1, 1)],
    "conifer": [(0, 2)],
    "birch": [(2, 2)],
    "willow": [(0, 3)],
    "plum": [(2, 3)],
}
FAR_CELLS = {
    "lime": [(2, 0), (3, 0)],
    "oak": [(2, 1), (3, 1)],
    "conifer": [(1, 2)],
    "birch": [(3, 2)],
    "willow": [(1, 3)],
    "plum": [(3, 3)],
}
# CC0 ambientCG photographic leaf sets in assets-src/leaf-sets/: (assetId, rotate_deg_to_point_right, flip_h, narrow_y, target_rgb).
# Graded to clear mid June greens matching the scene's sunlit brightness without yellow-olive or chalky-sage cast.
PHOTO_SETS = {
    "lime": ("LeafSet023", 0, False, 1.0, (74, 103, 44)),
    "oak": ("LeafSet016", -90, False, 1.0, (68, 96, 40)),
    "birch": ("LeafSet024", -90, False, 0.90, (82, 112, 48)),
    "conifer": ("LeafSet019", 0, True, 1.0, (44, 68, 34)),
    "willow": ("LeafSet022", -90, False, 0.44, (82, 106, 56)),
    "plum": ("LeafSet024", -90, False, 0.85, (88, 40, 46)),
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
        sat = 0.96 if kind != "conifer" else 0.95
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
    # Crisp vein/edge micro-contrast plus natural leaf-to-leaf sparkle without crushing the average tone.
    warm = rng.uniform(-0.07, 0.08)
    tint = np.array([1.0 + warm, 1.0 + warm * 0.35, 1.0 - warm * 0.70], "f4") * shade * rng.uniform(0.86, 1.15)
    arr[..., :3] = np.clip(arr[..., :3] * tint, 0, 255)
    tinted = Image.fromarray(arr.astype("u1"), "RGBA")
    pad = int(np.hypot(nw, nh)) + 6
    box = Image.new("RGBA", (pad * 2, pad * 2), (0, 0, 0, 0))
    box.paste(tinted, (pad, pad - nh // 2))
    rot = box.rotate(-np.degrees(angle_rad), resample=Image.BICUBIC)
    dx, dy = int(round(stalk_xy[0] - pad)), int(round(stalk_xy[1] - pad))
    if shadow:
        s_a = rot.getchannel("A").filter(ImageFilter.GaussianBlur(max(1.0, length_px * 0.045)))
        sh = Image.new("RGBA", rot.size, (20, 32, 14, 0))
        sh.putalpha(s_a.point(lambda v: int(v * 0.28)))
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
        # Multi-forked compact-rounded branch with 160-210 true-scale leaves (8-12 cm on a 12 m tree) and dappled sky gaps.
        stem_x = s * rng.uniform(0.42, 0.58)
        stem_y = s * rng.uniform(0.86, 0.90)
        base_a = -np.pi / 2 + rng.uniform(-0.18, 0.18)
        main_pts, _ = _grow_twig(rng, (stem_x, stem_y), base_a, s * rng.uniform(0.68, 0.74), 10, rng.uniform(-0.025, 0.025), 0.10)
        twigs.append((main_pts, s * 0.0080, s * 0.0026))
        branches = [main_pts]
        # 7 spreading lateral limbs + secondary forklets kept inside a balanced rounded-irregular envelope so no prong sticks out.
        n_lat = 7 if kind != "plum" else 6
        for i in range(n_lat):
            idx = max(1, min(len(main_pts) - 2, int(1 + i * (len(main_pts) - 2) / n_lat)))
            side = 1 if (i + variant) % 2 == 0 else -1
            seg_d = main_pts[idx] - main_pts[idx - 1]
            seg_a = np.arctan2(seg_d[1], seg_d[0])
            ba = seg_a + side * rng.uniform(0.55, 1.12)
            reach_f = 0.92 - 0.50 * ((idx / len(main_pts)) ** 1.25)
            blen = s * rng.uniform(0.30, 0.40) * reach_f
            bpts, _ = _grow_twig(rng, main_pts[idx], ba, blen, 6, side * rng.uniform(-0.04, 0.04), 0.12)
            twigs.append((bpts, s * 0.0048, s * 0.0018))
            branches.append(bpts)
            for fork_at in (2, 4):
                if blen > s * 0.18 and fork_at < len(bpts) - 1:
                    s_side = -side if fork_at == 2 else side
                    sa = ba + s_side * rng.uniform(0.45, 0.88)
                    spts, _ = _grow_twig(rng, bpts[fork_at], sa, blen * rng.uniform(0.45, 0.65), 4, 0.0, 0.14)
                    twigs.append((spts, s * 0.0030, s * 0.0013))
                    branches.append(spts)

        # True-scale leaves: on a 12 m tree (~1.30-1.36 m near card), 0.062-0.088 / 0.059-0.084 of cell yields 8-12 cm leaves.
        leaf_long = {"lime": (0.062, 0.088), "oak": (0.059, 0.084), "plum": (0.056, 0.082)}[kind]
        density = {"lime": 20, "oak": 18, "plum": 17}[kind]
        min_gap = s * {"lime": 0.023, "oak": 0.026, "plum": 0.024}[kind]
        placed_centres = []
        cell_centre = np.array([s * 0.5, s * 0.5])
        max_rad = s * 0.455
        for bpts in branches:
            total_l = sum(np.linalg.norm(b - a) for a, b in zip(bpts[:-1], bpts[1:]))
            count = max(6, int(round(density * (total_l / (s * 0.32)))))
            for j in range(count):
                f = (j + rng.uniform(0.10, 0.90)) / count
                seg_f = f * (len(bpts) - 1)
                si = min(len(bpts) - 2, int(seg_f))
                u = seg_f - si
                at = bpts[si] * (1 - u) + bpts[si + 1] * u
                d = bpts[si + 1] - bpts[si]
                ta = np.arctan2(d[1], d[0])
                sides = (1, -1) if (f > 0.72 and rng.random() < 0.75) else (1 if j % 2 == 0 else -1,)
                for side in sides:
                    la = ta + side * rng.uniform(0.32, 1.22) if f < 0.92 else ta + rng.uniform(-0.42, 0.42)
                    lpx = s * rng.uniform(*leaf_long) * (0.86 + 0.22 * (1.0 - abs(f - 0.60)))
                    centre = at + np.array([np.cos(la), np.sin(la)]) * (lpx * 0.5)
                    tip = at + np.array([np.cos(la), np.sin(la)]) * lpx
                    if not (inside(at) and inside(tip)):
                        continue
                    # Keep outer leaf tips within a soft rounded envelope so no lone prong juts out against the sky.
                    if np.hypot(*(tip - cell_centre)) > max_rad * rng.uniform(0.92, 1.04):
                        continue
                    if sum(1 for c in placed_centres if np.hypot(*(centre - c)) < min_gap) >= 2:
                        continue
                    placed_centres.append(centre)
                    depth = rng.random() * 0.65 + 0.35 * f
                    shade = 0.74 + 0.42 * depth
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
                        placements.append((depth, at, la, lpx, 0.82 + 0.32 * depth))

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
                        placements.append((depth, at, la, lpx, 0.80 + 0.32 * depth))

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
                    shade = 0.74 + 0.40 * min(1.0, depth)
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


def _rasterise_bough(kind, variant, sheet_arr, size=CELL):
    """
    Orthographically render an actual multi-lobed outer bough from the detailed tree model into a whole-bough cell
    for the simple model. Preserves exact physical leaf scale, real branching gaps between sub-lobes, feathered
    perimeter leaves, and two-scale 3D self-shadowing that stays crisp across mip levels 1-4.
    """
    cards, near_card, _, far_card = MODELS[kind]
    kind_idx = KINDS.index(kind)
    seed = (100 if variant == 0 else 200) + kind_idx
    shape = variant if kind in ("lime", "oak") else 0
    det_part, lobes = _build_tree(kind, seed, cards, near_card, detailed=True, shape=shape)

    pos = det_part["position"]
    uvs = det_part["uv"]
    col = det_part["colour"]
    idx = det_part["index"]
    is_bark_v = col[:, 0] > 0.5
    tri_is_bark = is_bark_v[idx[:, 0]]
    bark_tris = idx[tri_is_bark]
    leaf_tris = idx[~tri_is_bark]
    n_quads = len(leaf_tris) // 2
    leaf_quads = leaf_tris.reshape(n_quads, 2, 3)
    quad_v = np.stack([leaf_quads[:, 0, 0], leaf_quads[:, 0, 1], leaf_quads[:, 0, 2], leaf_quads[:, 1, 2]], axis=1)
    quad_pos = pos[quad_v]  # (Q, 4, 3)
    quad_cen = quad_pos.mean(axis=1)
    quad_lobe = np.arange(n_quads) % len(lobes)
    q_fn = np.cross(quad_pos[:, 1] - quad_pos[:, 0], quad_pos[:, 2] - quad_pos[:, 0])
    q_fn /= np.maximum(np.linalg.norm(q_fn, axis=1, keepdims=True), 1e-6)

    uv_span = 1.0 - 2.0 * 0.0025 * GRID
    aspect = 1.42 if kind == "willow" else 1.0
    half_w = (far_card / uv_span) * 0.5
    half_h = half_w * aspect
    depth_mult = {"lime": 0.85, "oak": 0.85, "plum": 0.85, "conifer": 0.80, "birch": 0.82, "willow": 1.00}[kind]
    depth_half = half_w * depth_mult

    def _frame_for(centre):
        v_raw = np.array([centre[0], centre[1], 0.22 if kind == "conifer" else 0.12], "f4")
        vn = float(np.linalg.norm(v_raw))
        v_axis = v_raw / vn if vn > 1e-4 else np.array([1.0, 0.0, 0.1], "f4")
        v_axis /= float(np.linalg.norm(v_axis))
        up_w = np.array([0.0, 0.0, 1.0], "f4")
        u_axis = up_w - v_axis * float(np.dot(up_w, v_axis))
        u_axis /= max(float(np.linalg.norm(u_axis)), 1e-5)
        r_axis = np.cross(v_axis, u_axis)
        return r_axis, u_axis, v_axis

    # For lime/oak/plum, render a whole primary limb (its 3 branching sub-lobes) so real branching sky gaps & multi-tuft
    # structure span ~85% of the cell rather than collapsing into a single solid puffball.
    selected_lobes = None
    if kind in ("lime", "oak", "plum"):
        n_limbs = 4 if kind == "plum" else 5
        limb_idx = (1 + variant * 2) % n_limbs
        selected_lobes = {limb_idx * 3, limb_idx * 3 + 1, limb_idx * 3 + 2}
        l_pts = np.array([lobes[li][0] for li in selected_lobes], "f4")
        centre = l_pts.mean(axis=0)
    elif kind == "conifer":
        # Pick 3 adjacent mid-lower whorl lobes so the far cell shows a wide layered feathery conifer bough.
        mid_lobes = [(li, np.asarray(lc, "f4")) for li, (lc, _, _, tag) in enumerate(lobes) if 0.18 <= float(tag) <= 0.50]
        anchor = mid_lobes[len(mid_lobes) // 3][1]
        anchor_ang = float(np.arctan2(anchor[1], anchor[0]))
        near_w = [
            (li, lc) for li, lc in mid_lobes
            if abs(((np.arctan2(lc[1], lc[0]) - anchor_ang + np.pi) % (2 * np.pi)) - np.pi) < 0.95
        ]
        selected_lobes = {li for li, _ in near_w}
        centre = np.mean([lc for _, lc in near_w], axis=0)
    elif kind == "willow":
        # Pick one outer weeping limb (its dome lobe + 2 cascading tress lobes).
        selected_lobes = {0, 1, 2}
        centre = np.mean([lobes[li][0] for li in selected_lobes], axis=0)
        centre[2] = max(0.38, centre[2] - 0.14)
    else:
        # Birch: 3-4 adjacent mid-crown outer branchlets.
        outer_b = [(li, np.asarray(lc, "f4")) for li, (lc, _, _, tag) in enumerate(lobes) if tag == "outer"]
        anchor = outer_b[len(outer_b) // 2][1]
        anchor_ang = float(np.arctan2(anchor[1], anchor[0]))
        near_b = [
            (li, lc) for li, lc in outer_b
            if abs(((np.arctan2(lc[1], lc[0]) - anchor_ang + np.pi) % (2 * np.pi)) - np.pi) < 1.15
        ]
        selected_lobes = {li for li, _ in near_b}
        centre = np.mean([lc for _, lc in near_b], axis=0)

    R, U, V = _frame_for(centre)
    lobe_mask = np.isin(quad_lobe, list(selected_lobes))
    if lobe_mask.sum() >= 10:
        rel_l = quad_cen[lobe_mask] - centre
        centre = centre + R * float(np.median(rel_l @ R)) + U * float(np.median(rel_l @ U))
        R, U, V = _frame_for(centre)

    S = size * 2
    margin = S * 0.022
    rel_v = pos - centre
    vx = (rel_v @ R) / half_w
    vy = (rel_v @ U) / half_h
    vz = rel_v @ V
    px = (vx * 0.5 + 0.5) * S
    py = (0.5 - vy * 0.5) * S

    q_px = px[quad_v]
    q_py = py[quad_v]
    q_vz = vz[quad_v].mean(axis=1)
    q_rx = vx[quad_v].mean(axis=1)
    q_ry = vy[quad_v].mean(axis=1)
    face_ok = np.abs(q_fn @ V) >= (0.26 if kind == "willow" else 0.34)
    inside_cell = (q_px.min(axis=1) >= margin) & (q_px.max(axis=1) <= S - margin) & (q_py.min(axis=1) >= margin) & (q_py.max(axis=1) <= S - margin)
    # Keep cards belonging to this primary limb's sub-lobes (plus immediate depth neighbours) with a wide organic silhouette.
    if kind == "willow":
        top_arch = 0.72 - 0.30 * (q_rx ** 2)
        env_ok = (np.abs(q_rx) <= 0.86) & (q_ry <= top_arch) & (q_ry >= -0.88)
    else:
        q_ang = np.arctan2(q_ry, q_rx)
        phase = kind_idx * 1.7 + variant * 2.5
        max_rad = 0.84 + 0.12 * np.cos(3.0 * q_ang + phase) + 0.08 * np.sin(5.0 * q_ang - phase * 0.7)
        env_ok = np.hypot(q_rx, q_ry) <= max_rad

    in_bough = inside_cell & face_ok & env_ok & lobe_mask & (np.abs(q_vz) <= depth_half)
    kept_quads = np.nonzero(in_bough)[0]
    if len(kept_quads) < 18:
        in_bough = inside_cell & face_ok & env_ok & (np.abs(q_vz) <= depth_half)
        kept_quads = np.nonzero(in_bough)[0]

    # Cap density per sub-lobe so natural dappled sky windows remain open inside the bough instead of filling solid.
    max_cards = {"lime": 42, "oak": 40, "plum": 34, "conifer": 44, "birch": 24, "willow": 42}[kind]
    if len(kept_quads) > max_cards:
        # Spatial + depth stride keeps the wide multi-sub-lobe footprint while leaving internal dappled gaps.
        order = np.lexsort((q_vz[kept_quads], np.round(q_rx[kept_quads] * 4), np.round(q_ry[kept_quads] * 4)))
        pick = np.linspace(0, len(order) - 1, max_cards).round().astype(int)
        kept_quads = kept_quads[order[pick]]

    # Collect interior woody branch twigs deep inside the bough so they peek through gaps without protruding past the foliage edge.
    if kind == "birch":
        kept_bark = np.array([], dtype=int)
    else:
        b_px = px[bark_tris]
        b_py = py[bark_tris]
        b_vz = vz[bark_tris].mean(axis=1)
        b_r = np.hypot(vx[bark_tris].mean(axis=1), vy[bark_tris].mean(axis=1))
        kept_bark = np.nonzero(
            (b_px.min(axis=1) >= margin * 4) & (b_px.max(axis=1) <= S - margin * 4)
            & (b_py.min(axis=1) >= margin * 4) & (b_py.max(axis=1) <= S - margin * 4)
            & (np.abs(b_vz) <= depth_half * 0.75) & (b_r <= 0.42)
        )[0]

    out_rgb = np.zeros((S, S, 3), "f4")
    out_a = np.zeros((S, S), "f4")
    zbuf = np.full((S, S), -1e9, "f4")
    bark_base = np.array([76.0, 64.0, 50.0], "f4")
    sh_h, sh_w = sheet_arr.shape[:2]

    def _draw_tri(v0, v1, v2, is_bark_tri, card_jitter=1.0):
        x0, y0 = px[v0], py[v0]
        x1, y1 = px[v1], py[v1]
        x2, y2 = px[v2], py[v2]
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-4:
            return
        bx0 = max(0, int(np.floor(min(x0, x1, x2))))
        bx1 = min(S, int(np.ceil(max(x0, x1, x2))) + 1)
        by0 = max(0, int(np.floor(min(y0, y1, y2))))
        by1 = min(S, int(np.ceil(max(y0, y1, y2))) + 1)
        if bx1 <= bx0 or by1 <= by0:
            return
        gx = np.arange(bx0, bx1, dtype="f4") + 0.5
        gy = np.arange(by0, by1, dtype="f4") + 0.5
        inv_d = 1.0 / denom
        w0 = ((y1 - y2) * (gx[None, :] - x2) + (x2 - x1) * (gy[:, None] - y2)) * inv_d
        w1 = ((y2 - y0) * (gx[None, :] - x2) + (x0 - x2) * (gy[:, None] - y2)) * inv_d
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not inside.any():
            return
        z = w0 * vz[v0] + w1 * vz[v1] + w2 * vz[v2]
        z_slice = zbuf[by0:by1, bx0:bx1]
        front = inside & (z > z_slice)
        if not front.any():
            return
        d_norm = np.clip((z / max(depth_half, 1e-4)) * 0.5 + 0.5, 0.0, 1.0)
        u_norm = np.clip(1.0 - (gy[:, None] / S), 0.0, 1.0)
        if is_bark_tri:
            shade = (0.64 + 0.30 * d_norm + 0.10 * u_norm)[front]
            z_slice[front] = z[front]
            out_rgb[by0:by1, bx0:bx1][front] = np.clip(bark_base * shade[:, None], 0, 255)
            out_a[by0:by1, bx0:bx1][front] = 1.0
            return
        tu = w0 * uvs[v0, 0] + w1 * uvs[v1, 0] + w2 * uvs[v2, 0]
        tv = w0 * uvs[v0, 1] + w1 * uvs[v1, 1] + w2 * uvs[v2, 1]
        sx = np.clip(tu[front] * (sh_w - 1), 0.0, sh_w - 1.001)
        sy = np.clip((1.0 - tv[front]) * (sh_h - 1), 0.0, sh_h - 1.001)
        ix, iy = sx.astype("i4"), sy.astype("i4")
        fx, fy = (sx - ix)[:, None], (sy - iy)[:, None]
        c00 = sheet_arr[iy, ix]
        c10 = sheet_arr[iy, ix + 1]
        c01 = sheet_arr[iy + 1, ix]
        c11 = sheet_arr[iy + 1, ix + 1]
        samp = (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (c01 * (1.0 - fx) + c11 * fx) * fy
        pass_a = samp[:, 3] >= 0.44
        if not pass_a.any():
            return
        fy_idx, fx_idx = np.nonzero(front)
        fy_idx, fx_idx = fy_idx[pass_a], fx_idx[pass_a]
        dn = d_norm[fy_idx, fx_idx]
        un = u_norm[fy_idx, 0]
        # Distinct depth-layered light and shade between sunlit outer sub-clusters and recessed inner clusters.
        bough_shade = ((0.56 + 0.46 * dn + 0.18 * un) * card_jitter)[:, None]
        warm = np.stack([1.0 + 0.05 * (dn - 0.5), 1.0 + 0.02 * (dn - 0.5), 1.0 - 0.06 * (dn - 0.5)], axis=1)
        z_slice[fy_idx, fx_idx] = z[fy_idx, fx_idx]
        out_rgb[by0:by1, bx0:bx1][fy_idx, fx_idx] = np.clip(samp[pass_a, :3] * bough_shade * warm, 0, 255)
        out_a[by0:by1, bx0:bx1][fy_idx, fx_idx] = 1.0

    for bi in kept_bark:
        _draw_tri(int(bark_tris[bi, 0]), int(bark_tris[bi, 1]), int(bark_tris[bi, 2]), True)
    b_rng = random.Random(700 + kind_idx * 31 + variant * 13)
    for qi in kept_quads:
        cj = b_rng.uniform(0.80, 1.20)
        t0, t1 = leaf_quads[qi, 0], leaf_quads[qi, 1]
        _draw_tri(int(t0[0]), int(t0[1]), int(t0[2]), False, cj)
        _draw_tri(int(t1[0]), int(t1[1]), int(t1[2]), False, cj)

    # Two-scale 3D bough self-shadowing from the z-buffer:
    # 1) Sub-cluster tuft scale (sigma=26 px) survives mip 2-4 so distant crowns keep crisp sunlit/shaded leafy clumping.
    # 2) Fine leaf-pocket scale (sigma=6 px) adds crisp local crevice depth close up.
    opaque = out_a > 0.5
    if opaque.any():
        z_min = float(np.percentile(zbuf[opaque], 5))
        z_fill = np.where(opaque, zbuf, z_min)
        z_tuft = ndimage.gaussian_filter(z_fill, sigma=26.0)
        z_fine = ndimage.gaussian_filter(z_fill, sigma=6.0)
        z_sun = ndimage.gaussian_filter(np.roll(np.roll(z_fill, 14, axis=0), -10, axis=1), sigma=9.0)
        occ_tuft = np.clip((z_tuft - zbuf) / max(depth_half * 0.75, 1e-4), 0.0, 1.0)
        occ_fine = np.clip((z_fine - zbuf) / max(depth_half * 0.45, 1e-4), 0.0, 1.0)
        occ_sun = np.clip((z_sun - zbuf) / max(depth_half * 0.65, 1e-4), 0.0, 1.0)
        protrude = np.clip((zbuf - z_tuft) / max(depth_half * 0.65, 1e-4), 0.0, 1.0)
        cav = np.clip(1.0 + 0.14 * protrude - 0.36 * occ_tuft - 0.24 * occ_fine - 0.30 * occ_sun, 0.44, 1.20)
        # Keep recessed pockets lush deep green rather than grey-black.
        cav_rgb = np.stack([cav * (0.91 + 0.09 * cav), cav, cav * (0.88 + 0.12 * cav)], axis=2)
        out_rgb[opaque] = np.clip(out_rgb[opaque] * cav_rgb[opaque], 0, 255)

        # Match luminance of visible bough pixels to the near spray cells (slightly -4% deeper on broadleaves to match
        # the extra self-shadowing of 1,000-card detailed crowns).
        b_lum = float((out_rgb[opaque] @ np.array([0.2126, 0.7152, 0.0722], "f4")).mean())
        nc, nr = NEAR_CELLS[kind][0]
        near_tile = sheet_arr[nr * size:(nr + 1) * size, nc * size:(nc + 1) * size]
        nm = near_tile[..., 3] >= 0.44
        n_lum = float((near_tile[nm, :3] @ np.array([0.2126, 0.7152, 0.0722], "f4")).mean()) if nm.any() else b_lum
        match_ratio = 0.96 if kind in ("lime", "oak") else 1.0
        gain = float(np.clip((n_lum * match_ratio) / max(b_lum, 1.0), 0.85, 1.32))
        out_rgb[opaque] = np.clip(out_rgb[opaque] * gain, 0, 255)

    rgba_hi = np.concatenate([np.clip(out_rgb, 0, 255), np.clip(out_a * 255.0, 0, 255)[..., None]], axis=2).astype("u1")
    out = Image.fromarray(rgba_hi, "RGBA").resize((size, size), Image.LANCZOS)
    rgb = out.convert("RGB").filter(ImageFilter.UnsharpMask(radius=1.1, percent=85, threshold=2))
    return Image.merge("RGBA", (*rgb.split(), out.getchannel("A")))


def leaf_texture(path, root=None):
    """Compose all 16 cells onto a 2048 x 2048 sheet: photographic detailed sprays first, then far whole-bough cells rendered from detailed boughs."""
    root = Path(root) if root is not None else Path(__file__).resolve().parent.parent.parent
    sheet = Image.new("RGBA", (SHEET, SHEET), (0, 0, 0, 0))
    for kind in KINDS:
        photos = _extract_photo_leaves(root, kind)
        fallback = PHOTO_SETS[kind][4]
        for v_idx, (col, row) in enumerate(NEAR_CELLS[kind]):
            tile = bled(spray(kind, v_idx, photos, size=CELL), fallback)
            sheet.paste(tile, (col * CELL, row * CELL))
    sheet_arr = np.asarray(sheet, "f4")
    sheet_arr[..., 3] /= 255.0
    for kind in KINDS:
        fallback = PHOTO_SETS[kind][4]
        for v_idx, (col, row) in enumerate(FAR_CELLS[kind]):
            bough = bled(_rasterise_bough(kind, v_idx, sheet_arr, size=CELL), fallback)
            sheet.paste(bough, (col * CELL, row * CELL))
    sheet.save(path, quality=92, method=6, exact=True)


def hedge_texture(root, folder, size=1024, seed=8):
    """
    Clipped hedge, seamless and 1 m square, from photographed leaves on sprigs laid from the dark inside outwards: hedge_c.webp,
    hedge_n.webp and hedge_r.webp (how open to the sky each point is, and roughness).
    """
    rng = random.Random(seed)
    small = lambda im, long: np.asarray(im.resize((long, max(6, round(long * im.height / im.width * .8))), Image.LANCZOS), "f4")
    leaves = [[small(im, long) for long in (26, 32, 38)] for im in _extract_photo_leaves(root, "birch")]
    colour = np.zeros((size, size, 3), "f4") + (9, 11, 6)
    normal = np.zeros((size, size, 2), "f4")
    height = np.zeros((size, size), "f4")
    # Sprigs crowd together in places and leave gaps in others.
    crowd = ndimage.gaussian_filter(np.random.default_rng(seed).normal(size=(size, size)), size * .035, mode="wrap")
    crowd = (crowd - crowd.min()) / np.ptp(crowd)

    def lay(patch, alpha, x, y, tilt, level):
        h, w = alpha.shape
        at = np.ix_((np.arange(h) + round(y) - h // 2) % size, (np.arange(w) + round(x) - w // 2) % size)
        # Each leaf shades what's just below it.
        under = np.ix_((np.arange(h) + round(y) - h // 2 + 5) % size, (np.arange(w) + round(x) - w // 2 + 2) % size)
        colour[under] *= 1 - .42 * alpha[..., None]
        colour[at] = colour[at] * (1 - alpha[..., None]) + patch * alpha[..., None]
        normal[at] = normal[at] * (1 - alpha[..., None]) + np.array(tilt) * alpha[..., None]
        height[at] = np.maximum(height[at], level * (alpha > .5))

    count, laid = 1500, 0
    while laid < count:
        x, y = rng.uniform(0, size), rng.uniform(0, size)
        depth = laid / count
        if rng.random() > .25 + 1.1 * crowd[int(y), int(x)] ** (1 + depth):
            laid += .35
            continue
        laid += 1
        turn, long = rng.uniform(0, 2 * np.pi), rng.uniform(45, 85)
        way = np.array([np.cos(turn), np.sin(turn)])
        light = .20 + .86 * depth ** 1.25
        young = rng.random() < .22 * depth
        tone = np.array((1.28, 1.20, .92) if young else (rng.uniform(.84, 1.08), rng.uniform(.92, 1.06), rng.uniform(.75, 1))) * light
        for k in range(int(long)):
            px, py = np.array([x, y]) + way * (k - long / 2)
            twig = np.ones((3, 3), "f4")
            lay(np.zeros((3, 3, 3), "f4") + np.array((92, 74, 52)) * light, twig * .8, px, py, (0, 0), depth)
        for k in range(rng.randint(5, 9)):
            along, side = (k / 7 - .5) * long, 1 if k % 2 else -1
            spin = turn + side * rng.uniform(.5, 1.2)
            sprite = rng.choice(leaves)[rng.randrange(3)]
            turned = np.asarray(Image.fromarray(sprite.astype("u1"), "RGBA").rotate(-np.degrees(spin), expand=True, resample=Image.BICUBIC), "f4")
            reach = sprite.shape[1] * .5
            px, py = np.array([x, y]) + way * along + np.array([np.cos(spin), np.sin(spin)]) * reach
            tilt = (rng.gauss(0, .34), rng.gauss(.12, .34))
            lay(turned[..., :3] * tone * rng.uniform(.82, 1.18), turned[..., 3] / 255, px, py, tilt, min(depth + .04 * k / 7, 1))
    save = lambda a, name, quality: Image.fromarray(np.clip(a, 0, 255).astype("u1")).save(folder / f"hedge_{name}.webp", quality=quality, method=6)
    save(colour, "c", 86)
    z = ndimage.gaussian_filter(height, 1.2, mode="wrap") * 9
    gx, gy = (np.roll(z, -1, 1) - np.roll(z, 1, 1)) / 2, (np.roll(z, -1, 0) - np.roll(z, 1, 0)) / 2
    n = np.dstack([normal[..., 0] - gx, normal[..., 1] + gy, np.ones_like(z)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    save(n * 127.5 + 127.5, "n", 86)
    buried = ndimage.gaussian_filter(height, 14, mode="wrap") - height
    open_ = np.clip(.35 + .75 * height - 1.3 * np.maximum(buried, 0), .12, 1)
    save(np.dstack([open_ * 255, 150 + 60 * (1 - height), np.zeros_like(height)]), "r", 82)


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
            branch_tube(bark, t_pts_far, [thick * 1.34, thick * 0.88, thick * 0.14], sides=5, flare=0.18, ao_ends=(0.48, 0.34))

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
                branch_tube(bark, [p0, p2 * 0.85 + p0 * 0.15], [r0, 0.005], sides=3, ao_ends=(0.34, 0.44))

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


# How far the direction a card is lit from turns for each metre across it, on a tree 1 m tall.
LIGHT_CURVE = 1.9


def _add_card(leaves, shade, p, x, y, w, h, soft, uv_corner, uv_span, inner, flip_u=False):
    """Append one leaf quad with subtle per-corner openness gradient for micro-volume."""
    base = len(leaves["position"]) * 4
    # Turn the light gradually across the card, as over the rounded crown it's part of, so its edges don't show.
    n = soft[None] + LIGHT_CURVE * np.array([-x * w - y * h, x * w - y * h, x * w + y * h, -x * w + y * h])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
    leaves["position"].append(np.array([p - x * w - y * h, p + x * w - y * h, p + x * w + y * h, p - x * w + y * h], "f4"))
    leaves["normal"].append(n.astype("f4"))
    u0, u1 = (1.0, 0.0) if flip_u else (0.0, 1.0)
    leaves["uv"].append((uv_corner + uv_span * np.array([[u0, 0.0], [u1, 0.0], [u1, 1.0], [u0, 1.0]])).astype("f4"))
    leaves["index"].append(np.array([[0, 1, 2], [0, 2, 3]], "u4") + base)
    lo = float(np.clip(inner * 0.88, 0.08, 1.0))
    hi = float(np.clip(inner * 1.08, 0.12, 1.0))
    shade.extend((lo, lo, hi, hi))


def _build_tree(kind, seed, cards, card, detailed=True, shape=0):
    """Build one tree model (1 m tall, ~0.7 m nominal crown width), returning (mesh_part, lobes)."""
    rng = np.random.default_rng(seed)
    bark = {k: [] for k in ("position", "normal", "uv", "index", "ao")}
    leaves = {k: [] for k in ("position", "normal", "uv", "index")}
    lobes = _skeleton(kind, shape, rng, detailed, bark)
    shade = []
    # For far_oak, generate UV coordinates in far_lime's cells so far_lime's shader shifts v by -0.25 to far_oak seamlessly.
    uv_kind = "lime" if (not detailed and kind == "oak") else kind
    cell_table = NEAR_CELLS if detailed else FAR_CELLS
    uv_cells = [cell_uv(c, r) for c, r in cell_table[uv_kind]]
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
            radial = rng.uniform(0.32, 1.04) if detailed else rng.uniform(0.24, 0.78)
            jitter = np.array([rng.normal(0, rxy * (0.40 if detailed else 0.25)), rng.normal(0, rxy * (0.40 if detailed else 0.25)), rng.normal(0, 0.020)], "f4")
            p = np.array([c[0] * radial, c[1] * radial, c[2]], "f4") + jitter
            p[2] = float(np.clip(p[2], 0.05, 0.95))
            if k % 2 == 0:
                y = out * rng.uniform(0.55, 0.85) + np.array([0.0, 0.0, -0.35 + 0.58 * tier_f], "f4")
                y /= max(float(np.linalg.norm(y)), 1e-5)
                x = np.cross(y, np.array([0.0, 0.0, 1.0]) + rng.normal(0, 0.22, 3))
            else:
                y = np.array([out[0] * 0.25 + rng.normal(0, 0.16), out[1] * 0.25 + rng.normal(0, 0.16), 1.0], "f4")
                y /= float(np.linalg.norm(y))
                x = np.cross(y, out + rng.normal(0, 0.35, 3))
            x /= max(float(np.linalg.norm(x)), 1e-5)
            w = card * rng.uniform(0.82, 1.16) * (1.12 - 0.50 * tier_f) * 0.5
            h = w * rng.uniform(0.95, 1.18)
            soft = out * 0.72 + np.array([0.0, 0.0, 0.45 + 0.25 * tier_f], "f4")
            rad_share = np.clip(np.hypot(p[0], p[1]) / max(r_c * 1.08, 0.08), 0.0, 1.0)
            inner = float(np.clip(0.26 + 0.54 * (rad_share ** 1.05) + 0.22 * tier_f, 0.22, 1.0))

        elif kind == "willow":
            d = rng.normal(size=3)
            d /= max(float(np.linalg.norm(d)), 1e-5)
            if tag == "dome":
                scale_f = rng.uniform(0.2, 0.92) ** 0.55 if detailed else rng.uniform(0.12, 0.62) ** 0.60
                p = c + d * np.array([rxy, rxy, rz * 0.72]) * scale_f
                hang_mult = rng.uniform(1.05, 1.35) if detailed else rng.uniform(1.22, 1.48)
            else:
                drop = (rng.random() ** 1.12) * max(0.05, c[2] - 0.18)
                spread_f = 0.58 if detailed else 0.36
                p = np.array([c[0] + rng.normal(0, rxy * spread_f), c[1] + rng.normal(0, rxy * spread_f), c[2] - drop], "f4")
                hang_mult = rng.uniform(1.30, 1.72) if detailed else rng.uniform(1.32, 1.56)
            out = np.array([p[0], p[1], 0.0], "f4")
            r_xy_p = float(np.hypot(p[0], p[1]))
            out = out / max(r_xy_p, 1e-4)
            y = np.array([out[0] * rng.uniform(-0.12, 0.08) + rng.normal(0, 0.07), out[1] * rng.uniform(-0.12, 0.08) + rng.normal(0, 0.07), 1.0], "f4")
            y /= float(np.linalg.norm(y))
            az = rng.uniform(0, np.pi)
            x_dir = np.array([np.cos(az), np.sin(az), 0.0], "f4")
            x = np.cross(y, np.cross(x_dir, y))
            x /= max(float(np.linalg.norm(x)), 1e-5)
            w = card * rng.uniform(0.84, 1.14) * 0.5
            h = w * hang_mult
            if p[2] - h < 0.10:
                p[2] = 0.10 + h
            soft = out * 0.72 + np.array([0.0, 0.0, 0.52], "f4")
            rad_share = np.clip(r_xy_p / max(max_r * 0.92, 0.15), 0.0, 1.0)
            z_share = np.clip((p[2] - 0.16) / 0.72, 0.0, 1.0)
            inner = float(np.clip(0.28 + 0.48 * (rad_share ** 1.05) + 0.26 * z_share, 0.24, 1.0))

        elif kind == "birch":
            d = rng.normal(size=3)
            d /= max(float(np.linalg.norm(d)), 1e-5)
            far = rng.uniform(0.22, 0.94) ** 0.55 if detailed else rng.uniform(0.12, 0.60) ** 0.62
            p = c + d * np.array([rxy, rxy, rz]) * far
            crown_out = (p - crown_mid) / max(float(np.linalg.norm(p - crown_mid)), 1e-4)
            if detailed:
                n = d * 0.52 + crown_out * 0.25 + rng.normal(0, 0.48, 3) + np.array([0.0, 0.0, 0.22])
            else:
                n = crown_out * 0.70 + d * 0.30 + rng.normal(0, 0.30, 3) + np.array([0.0, 0.0, 0.18])
            n /= max(float(np.linalg.norm(n)), 1e-5)
            y = np.array([rng.normal(0, 0.30), rng.normal(0, 0.30), 1.0], "f4")
            y /= float(np.linalg.norm(y))
            x = np.cross(y, n)
            if float(np.linalg.norm(x)) < 1e-3:
                x = np.cross(y, np.array([1.0, 0.0, 0.0]))
            x /= float(np.linalg.norm(x))
            y = np.cross(n, x)
            y /= max(float(np.linalg.norm(y)), 1e-5)
            w = card * rng.uniform(0.84, 1.14) * 0.5
            h = w * rng.uniform(0.95, 1.15)
            soft = crown_out * 0.62 + d * 0.38 + np.array([0.0, 0.0, 0.22], "f4")
            inner = float(np.clip(0.32 + 0.38 * np.clip((p[2] - 0.24) / 0.68, 0, 1) + 0.32 * far * max(0.0, d[2] * 0.5 + 0.5), 0.28, 1.0))

        else:
            d = rng.normal(size=3)
            d /= max(float(np.linalg.norm(d)), 1e-5)
            # Keep far card centres pulled gently inward so far_card radius + offset matches near's silhouette without protruding cards.
            far = rng.uniform(0.22, 0.94) ** 0.52 if detailed else rng.uniform(0.14, 0.62) ** 0.58
            p = c + d * np.array([rxy, rxy, rz]) * far
            if not detailed:
                inward = p - crown_mid
                in_len = float(np.linalg.norm(inward))
                if in_len > 0.10:
                    p = p - (inward / in_len) * min(in_len * 0.12, 0.036)
                p[2] = float(np.clip(p[2], 0.30, 0.92))
            crown_out = (p - crown_mid) / max(float(np.linalg.norm(p - crown_mid)), 1e-4)
            # Bias peripheral card normals outward so cards wrap the crown surface instead of jutting edge-on into the sky.
            if detailed:
                out_bias = 0.20 + 0.45 * max(0.0, (far - 0.55) / 0.45)
                n = crown_out * out_bias + d * (0.62 - 0.22 * out_bias) + rng.normal(0, 0.46 - 0.12 * out_bias, 3) + np.array([0.0, 0.0, 0.20])
            else:
                n = crown_out * 0.68 + d * 0.32 + rng.normal(0, 0.34, 3) + np.array([0.0, 0.0, 0.18])
            n /= max(float(np.linalg.norm(n)), 1e-5)
            ref = rng.normal(size=3)
            x = np.cross(n, ref)
            if float(np.linalg.norm(x)) < 1e-3:
                x = np.cross(n, np.array([0.0, 0.0, 1.0]))
            x /= float(np.linalg.norm(x))
            y = np.cross(n, x)
            # Finer cards on the outer perimeter for feathery sky silhouettes; fuller cards deeper inside for volume.
            edge_scale = (1.12 - 0.30 * far) if detailed else 1.0
            w = card * edge_scale * rng.uniform(0.86, 1.12) * 0.5
            h = w * rng.uniform(0.92, 1.08)
            soft = crown_out * 0.80 + d * 0.20 + np.array([0.0, 0.0, 0.22], "f4")
            crown_dist = np.clip(np.hypot(p[0], p[1]) / max(max_r * 0.95, 0.18), 0.0, 1.0)
            z_open = np.clip((p[2] - 0.26) / 0.64, 0.0, 1.0)
            lobe_open = far * (0.45 + 0.55 * max(0.0, d[2] * 0.5 + 0.5))
            core_pen = 0.84 if tag == "inner" else 1.0
            flutter = rng.uniform(0.92, 1.08)
            inner = float(np.clip((0.28 + 0.30 * crown_dist + 0.26 * z_open + 0.22 * lobe_open) * core_pen * flutter, 0.26, 1.0))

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
    return whole, lobes


def tree(kind, seed, cards, card, detailed=True, shape=0):
    """Build one tree model (1 m tall, ~0.7 m nominal crown width) with hierarchical limbs, volumetric shading and photographic UVs."""
    whole, _ = _build_tree(kind, seed, cards, card, detailed=detailed, shape=shape)
    return {"tree": whole}


# Cards and their size, near to and far away. Budgets keep detailed trees <= +20% of baseline and simple trees <= baseline.
MODELS = {
    "lime": (1060, 0.112, 61, 0.285),
    "oak": (1120, 0.118, 61, 0.295),
    "birch": (660, 0.114, 64, 0.245),
    "conifer": (920, 0.150, 62, 0.265),
    "willow": (760, 0.114, 60, 0.260),
    "plum": (700, 0.114, 50, 0.280),
}
TRUNK = {"lime": .021 * 1.25, "oak": .027 * 1.25, "birch": .0165, "conifer": .022, "willow": .028 * 1.25, "plum": .022 * 1.25}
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
        hedge_texture(root, assets / "textures")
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


def place(trees, layout, height):
    """Which kind each tree is, how high its foot is and how wide its crown: {kind: [[x, y, z, height, width]]}, and the trunks as (x, y, radius)."""
    import shapely
    from scipy.spatial import cKDTree

    from streets import seeded
    out, trunks = {}, []
    t = np.array(trees)
    spots = shapely.points(t[:, :2])
    blocked = shapely.union_all([layout.lanes.buffer(.6), layout.solid, layout.decks.buffer(5), layout.ballast.buffer(1), layout.water.buffer(-1), *(d[0] for d in layout.drives)])
    shapely.prepare(blocked)
    # Those that the survey puts in the road overhang it from beside it, and are left out.
    keep = ~shapely.contains(blocked, spots) & (shapely.distance(spots, layout.lanes) > .9)
    wet, urban = shapely.distance(spots, layout.water) < 9, shapely.contains(layout.town.buffer(22), spots)
    beside, z = shapely.distance(spots, layout.lanes), height(t[:, :2])
    # Trees in a wood grow tall and narrow, each with only as much room as its neighbours leave it.
    space = cKDTree(t[:, :2]).query(t[:, :2], 3)[0][:, 1:].mean(1)
    for p, h, w, u, road, gap in zip(t[keep], z[keep], wet[keep], urban[keep], beside[keep], space[keep]):
        rng = seeded("tree", *p[:2].tolist())
        kind, room = choose(p, w, u, rng), (road - 1.9) * 2
        if kind == "conifer" and room < p[2] * .3:
            kind = "lime" if p[2] > 6 else "birch"
        width = np.clip(min(p[3] * 2, max(gap * 1.5, p[2] * .3)), p[2] * .3, p[2] * 1.05) * SLIM.get(kind, 1)
        if kind == "conifer":
            width = min(width, room)
        width = min(width, (road - .35) * .7 / TRUNK[kind])
        trunks.append((round(float(p[0]), 1), round(float(p[1]), 1), round(float(width / .7 * TRUNK[kind]), 2)))
        out.setdefault(kind, []).append([round(float(v), 1) for v in (*p[:2], h, p[2], width)])
    return out, trunks


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent.parent
    if "--build" in sys.argv:
        build_models(root)
    elif "--hedge" in sys.argv:
        hedge_texture(root, root / "public" / "assets" / "textures")
    else:
        leaf_texture("/tmp/leaves.webp", root=root)
        image = Image.open("/tmp/leaves.webp")
        Image.alpha_composite(Image.new("RGBA", image.size, (170, 190, 215, 255)), image).convert("RGB").save("/tmp/leaves.png")
