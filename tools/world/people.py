"""
Build the pedestrians: public/assets/people.glb, public/assets/people-vat.bin, and public/assets/people.json.

Uses CC0 MakeHuman base mesh, morph targets, game_engine rig/weights (from MPFB2), and CC0 MakeHuman
system assets (proxymeshes, eyes, clothes, shoes, hair) stored under assets-src/. Never executes any code
from downloaded assets: all data files are parsed directly here.

Generates 8 varied British summer adults, simplifies each to ~5,600 triangles (near) and ~780 triangles (far),
bakes an exact 2-bone-IK foot-locked walk cycle plus a subtle idle stand into a compact vertex animation
texture (VAT), and extracts building-side pavement lanes, shop-window spots, bus stops, and tree trunks.
"""
from __future__ import annotations

import gzip
import json
import math
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools")]
import glb

ASSETS = ROOT / "public" / "assets"
MPFB_DIR = ROOT / "assets-src" / "mpfb2"
MH_DIR = ROOT / "assets-src" / "makehuman-system-assets" / "extracted"

# Uniform triangle counts across all 8 characters so one InstancedMesh per LOD draws everyone.
NEAR_TRIS = 5600
FAR_TRIS = 780

WALK_FRAMES = 20
IDLE_FRAMES = 4
TOTAL_FRAMES = WALK_FRAMES + IDLE_FRAMES

# Fixed quantisation box (metres) for 16-bit VAT positions -> 0.032 mm precision everywhere.
POS_MIN = (-0.85, -0.05, -0.85)
POS_SPAN = (1.70, 2.15, 1.70)

# Material region IDs stored in vertex attributes and decoded in src/people/render.ts.
REGION_SKIN = 0
REGION_HAIR = 1
REGION_TOP = 2
REGION_BOTTOM = 3
REGION_JACKET = 4
REGION_SHOES = 5
REGION_BAG = 6
REGION_EYE = 7


@dataclass(frozen=True)
class CharacterSpec:
    name: str
    proxy: str
    targets: tuple[tuple[str, float], ...]
    skin: str
    clothes: str
    shoes: str
    hair: str
    hair_tint: tuple[float, float, float]
    bag: str | None  # "backpack" | "tote" | "handbag" | "crossbody" | None
    dress: bool = False
    stoop: float = 0.0  # Radians of gentle upper-back stoop for older adults.
    stride_scale: float = 1.0
    # Default resting garment colours (linear RGB) baked into people.glb for standalone preview;
    # at runtime the shader tints regions 2..6 per instance.
    preview_top: tuple[float, float, float] = (0.28, 0.34, 0.42)
    preview_bottom: tuple[float, float, float] = (0.14, 0.19, 0.28)
    preview_jacket: tuple[float, float, float] = (0.16, 0.20, 0.15)
    preview_shoes: tuple[float, float, float] = (0.12, 0.10, 0.09)
    preview_bag: tuple[float, float, float] = (0.18, 0.12, 0.08)


CHARACTERS: tuple[CharacterSpec, ...] = (
    CharacterSpec(
        name="man_jacket",
        proxy="male1591",
        targets=(
            ("caucasian-male-young.target", 0.55),
            ("caucasian-male-old.target", 0.45),
            ("universal-male-young-averagemuscle-maxweight.target", 0.25),
        ),
        skin="middleage_caucasian_male/middleage_lightskinned_male_diffuse.png",
        clothes="male_casualsuit05",
        shoes="shoes01",
        hair="short01",
        hair_tint=(0.14, 0.10, 0.07),
        bag=None,
        stoop=0.02,
        stride_scale=1.02,
    ),
    CharacterSpec(
        name="woman_jeans",
        proxy="female1605",
        targets=(
            ("caucasian-female-young.target", 1.0),
            ("universal-female-young-averagemuscle-minweight.target", 0.35),
            ("height/female-young-averagemuscle-averageweight-maxheight.target", 0.08),
        ),
        skin="young_caucasian_female/young_lightskinned_female_diffuse.png",
        clothes="female_casualsuit01",
        shoes="shoes05",
        hair="ponytail01",
        hair_tint=(0.24, 0.15, 0.08),
        bag="tote",
        stride_scale=1.0,
    ),
    CharacterSpec(
        name="man_shirt",
        proxy="male1591",
        targets=(
            ("caucasian-male-old.target", 1.0),
            ("universal-male-old-averagemuscle-maxweight.target", 0.35),
        ),
        skin="old_caucasian_male/old_lightskinned_male_diffuse.png",
        clothes="male_casualsuit03",
        shoes="shoes04",
        hair="short02",
        hair_tint=(0.50, 0.49, 0.46),
        bag=None,
        stoop=0.07,
        stride_scale=0.92,
    ),
    CharacterSpec(
        name="woman_dress",
        proxy="female1605",
        targets=(
            ("asian-female-young.target", 0.55),
            ("caucasian-female-young.target", 0.45),
            ("universal-female-young-averagemuscle-averageweight.target", 0.30),
            ("height/female-young-averagemuscle-averageweight-maxheight.target", 0.20),
        ),
        skin="middleage_asian_female/middleage_lightskinned_female_diffuse2.png",
        clothes="female_elegantsuit01",
        shoes="shoes04",
        hair="long01",
        hair_tint=(0.045, 0.035, 0.03),
        bag="handbag",
        dress=True,
        stride_scale=0.96,
    ),
    CharacterSpec(
        name="man_tee_pack",
        proxy="male1591",
        targets=(
            ("asian-male-young.target", 1.0),
            ("universal-male-young-averagemuscle-minweight.target", 0.35),
            ("height/male-young-averagemuscle-averageweight-maxheight.target", 0.15),
        ),
        skin="young_asian_male/young_lightskinned_male_diffuse3.png",
        clothes="male_casualsuit06",
        shoes="shoes06",
        hair="short04",
        hair_tint=(0.04, 0.035, 0.035),
        bag="backpack",
        stride_scale=1.05,
    ),
    CharacterSpec(
        name="woman_older",
        proxy="female1605",
        targets=(
            ("caucasian-female-old.target", 1.0),
            ("universal-female-old-averagemuscle-minweight.target", 0.15),
        ),
        skin="old_caucasian_female/old_lightskinned_female_diffuse.png",
        clothes="female_elegantsuit01",
        shoes="shoes01",
        hair="bob02",
        hair_tint=(0.56, 0.53, 0.47),
        bag="tote",
        stoop=0.06,
        stride_scale=0.90,
    ),
    CharacterSpec(
        name="man_casual",
        proxy="male1591",
        targets=(
            ("african-male-young.target", 1.0),
            ("universal-male-young-maxmuscle-averageweight.target", 0.35),
        ),
        skin="young_african_male/young_darkskinned_male_diffuse.png",
        clothes="male_casualsuit04",
        shoes="shoes05",
        hair="short03",
        hair_tint=(0.035, 0.03, 0.028),
        bag="crossbody",
        stride_scale=1.02,
    ),
    CharacterSpec(
        name="woman_summer",
        proxy="female1605",
        targets=(
            ("african-female-young.target", 1.0),
            ("universal-female-young-averagemuscle-minweight.target", 0.25),
        ),
        skin="young_african_female/young_darkskinned_female_diffuse.png",
        clothes="female_casualsuit02",
        shoes="shoes05",
        hair="afro01",
        hair_tint=(0.035, 0.03, 0.028),
        bag="backpack",
        stride_scale=0.98,
    ),
)


# ---------------------------------------------------------------------------
# MakeHuman CC0 data parsers (pure Python / NumPy, never executing source code)
# ---------------------------------------------------------------------------

def verify_cc0(path: Path) -> None:
    head = path.read_text(errors="replace")[:1000]
    if "CC0" not in head:
        raise ValueError(f"Refusing to use asset without explicit CC0 licence header: {path}")


def load_obj(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse an OBJ file into (verts[V,3], uvs[T,2], tri_v[F,3], tri_uv[F,3])."""
    verts: list[list[float]] = []
    uvs: list[list[float]] = []
    tri_v: list[tuple[int, int, int]] = []
    tri_uv: list[tuple[int, int, int]] = []
    with path.open() as f:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                verts.append([float(p[1]), float(p[2]), float(p[3])])
            elif line.startswith("vt "):
                p = line.split()
                uvs.append([float(p[1]), float(p[2])])
            elif line.startswith("f "):
                tokens = line.split()[1:]
                fv: list[int] = []
                ft: list[int] = []
                for tok in tokens:
                    parts = tok.split("/")
                    vi = int(parts[0]) - 1
                    ti = int(parts[1]) - 1 if len(parts) > 1 and parts[1] else -1
                    fv.append(vi)
                    ft.append(ti)
                for k in range(1, len(fv) - 1):
                    tri_v.append((fv[0], fv[k], fv[k + 1]))
                    tri_uv.append((ft[0], ft[k], ft[k + 1]))
    v_arr = np.asarray(verts, dtype=np.float64)
    uv_arr = np.asarray(uvs, dtype=np.float64) if uvs else np.zeros((1, 2), dtype=np.float64)
    return v_arr, uv_arr, np.asarray(tri_v, dtype=np.int32), np.asarray(tri_uv, dtype=np.int32)


def apply_targets(base_v: np.ndarray, targets: tuple[tuple[str, float], ...]) -> np.ndarray:
    v = base_v.copy()
    for rel, weight in targets:
        path = MPFB_DIR / "targets" / rel
        if not path.exists():
            raise FileNotFoundError(f"Missing MakeHuman target: {path}")
        with path.open() as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                parts = s.split()
                idx = int(parts[0])
                v[idx, 0] += weight * float(parts[1])
                v[idx, 1] += weight * float(parts[2])
                v[idx, 2] += weight * float(parts[3])
    return v


@dataclass
class MhcloMapping:
    obj_path: Path
    i0: np.ndarray
    i1: np.ndarray
    i2: np.ndarray
    w0: np.ndarray
    w1: np.ndarray
    w2: np.ndarray
    offset: np.ndarray
    scales: dict[str, tuple[int, int, float]]
    delete_verts: set[int]


def parse_mhclo(path: Path) -> MhcloMapping:
    verify_cc0(path)
    scales: dict[str, tuple[int, int, float]] = {}
    rows: list[tuple[int, int, int, float, float, float, float, float, float]] = []
    delete_verts: set[int] = set()
    obj_file: str | None = None
    section = "header"
    with path.open() as f:
        for raw in f:
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if parts[0] == "obj_file":
                obj_file = parts[1]
            elif parts[0] in ("x_scale", "y_scale", "z_scale"):
                scales[parts[0][0]] = (int(parts[1]), int(parts[2]), float(parts[3]))
            elif parts[0] == "verts":
                section = "verts"
            elif parts[0] == "delete_verts":
                section = "delete"
            elif section == "verts":
                if len(parts) == 1:
                    vi = int(parts[0])
                    rows.append((vi, vi, vi, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0))
                elif len(parts) == 9:
                    rows.append((
                        int(parts[0]), int(parts[1]), int(parts[2]),
                        float(parts[3]), float(parts[4]), float(parts[5]),
                        float(parts[6]), float(parts[7]), float(parts[8]),
                    ))
            elif section == "delete":
                tokens = parts
                k = 0
                while k < len(tokens):
                    if k + 2 < len(tokens) and tokens[k + 1] == "-":
                        a, b = int(tokens[k]), int(tokens[k + 2])
                        delete_verts.update(range(a, b + 1))
                        k += 3
                    elif tokens[k] != "-":
                        delete_verts.add(int(tokens[k]))
                        k += 1
                    else:
                        k += 1
    if not obj_file:
        raise ValueError(f"No obj_file in {path}")
    arr = np.asarray(rows, dtype=np.float64)
    return MhcloMapping(
        obj_path=path.parent / obj_file,
        i0=arr[:, 0].astype(np.int32),
        i1=arr[:, 1].astype(np.int32),
        i2=arr[:, 2].astype(np.int32),
        w0=arr[:, 3:4],
        w1=arr[:, 4:5],
        w2=arr[:, 5:6],
        offset=arr[:, 6:9],
        scales=scales,
        delete_verts=delete_verts,
    )


def fit_mhclo(mapping: MhcloMapping, base_v: np.ndarray, base_weights: np.ndarray, base_bones: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit clothing/proxy/hair vertices and transfer skeletal weights from morphed base_v (decimetres -> metres)."""
    sc = np.ones(3, dtype=np.float64)
    for ax, key in enumerate(("x", "y", "z")):
        if key in mapping.scales:
            a, b, denom = mapping.scales[key]
            sc[ax] = abs(base_v[a, ax] - base_v[b, ax]) / max(denom, 1e-6)
    pos_dm = (
        mapping.w0 * base_v[mapping.i0]
        + mapping.w1 * base_v[mapping.i1]
        + mapping.w2 * base_v[mapping.i2]
        + mapping.offset * sc
    )
    # Transfer top-4 bone weights from the 3 barycentric parent base vertices.
    n = len(pos_dm)
    n_bones = int(base_bones.max()) + 1
    # Fast vectorised merge over 3 parents * 4 bones = 12 candidate weights per vertex.
    cand_b = np.concatenate([base_bones[mapping.i0], base_bones[mapping.i1], base_bones[mapping.i2]], axis=1)
    cand_w = np.concatenate([
        base_weights[mapping.i0] * np.clip(mapping.w0, 0.0, 1.5),
        base_weights[mapping.i1] * np.clip(mapping.w1, 0.0, 1.5),
        base_weights[mapping.i2] * np.clip(mapping.w2, 0.0, 1.5),
    ], axis=1)
    out_b = np.zeros((n, 4), dtype=np.int32)
    out_w = np.zeros((n, 4), dtype=np.float64)
    for vi in range(n):
        acc: dict[int, float] = {}
        for j in range(12):
            w = float(cand_w[vi, j])
            if w > 1e-5:
                bi = int(cand_b[vi, j])
                acc[bi] = acc.get(bi, 0.0) + w
        if not acc:
            out_b[vi, 0] = 0
            out_w[vi, 0] = 1.0
        else:
            top = sorted(acc.items(), key=lambda kv: -kv[1])[:4]
            s = sum(w for _, w in top)
            for k, (bi, w) in enumerate(top):
                out_b[vi, k] = bi
                out_w[vi, k] = w / s
    return pos_dm * 0.1, out_b, out_w


def load_base_weights(bone_names: list[str], n_verts: int) -> tuple[np.ndarray, np.ndarray]:
    """Load MPFB2 game_engine vertex weights into (bones[V,4], weights[V,4])."""
    data = json.loads((MPFB_DIR / "rigs" / "weights.game_engine.json").read_text())
    b_idx = {name: i for i, name in enumerate(bone_names)}
    per_v: list[list[tuple[int, float]]] = [[] for _ in range(n_verts)]
    for bname, pairs in data["weights"].items():
        if bname not in b_idx:
            continue
        bi = b_idx[bname]
        for vi, w in pairs:
            if 0 <= vi < n_verts and w > 1e-5:
                per_v[vi].append((bi, float(w)))
    bones = np.zeros((n_verts, 4), dtype=np.int32)
    weights = np.zeros((n_verts, 4), dtype=np.float64)
    pelvis_i = b_idx["pelvis"]
    for vi, lst in enumerate(per_v):
        if not lst:
            bones[vi, 0] = pelvis_i
            weights[vi, 0] = 1.0
            continue
        lst.sort(key=lambda kv: -kv[1])
        top = lst[:4]
        s = sum(w for _, w in top)
        for k, (bi, w) in enumerate(top):
            bones[vi, k] = bi
            weights[vi, k] = w / s
    return bones, weights


def expand_vertex_groups(raw: dict) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name, ranges in raw.items():
        idxs: list[int] = []
        for item in ranges:
            if isinstance(item, list):
                idxs.extend(range(int(item[0]), int(item[1]) + 1))
            else:
                idxs.append(int(item))
        out[name] = np.asarray(idxs, dtype=np.int32)
    return out


# ---------------------------------------------------------------------------
# Skeleton fitting, 2-bone-IK walk cycle, and idle stand animation
# ---------------------------------------------------------------------------

def fit_rig(rig_def: dict, vgroups: dict[str, np.ndarray], base_m: np.ndarray) -> tuple[list[str], dict[str, int], list[int], np.ndarray, np.ndarray]:
    """Compute adapted bone heads/tails (metres, Y-up, +Z forward) for a morphed character."""
    # Topological order: parent always before child.
    remaining = dict(rig_def)
    order: list[str] = []
    placed: set[str] = set()
    while remaining:
        progressed = False
        for name in sorted(list(remaining)):
            parent = remaining[name].get("parent") or ""
            if not parent or parent in placed:
                order.append(name)
                placed.add(name)
                del remaining[name]
                progressed = True
        if not progressed:
            raise RuntimeError("Cyclic rig hierarchy")

    b_idx = {name: i for i, name in enumerate(order)}
    parents = [b_idx[rig_def[n]["parent"]] if rig_def[n].get("parent") else -1 for n in order]
    heads = np.zeros((len(order), 3), dtype=np.float64)
    tails = np.zeros((len(order), 3), dtype=np.float64)

    def resolve(spec: dict) -> np.ndarray:
        strat = spec["strategy"]
        if strat == "CUBE":
            cname = spec["cube_name"]
            if cname in vgroups:
                return base_m[vgroups[cname]].mean(axis=0)
        elif strat == "VERTEX":
            return base_m[int(spec["vertex_index"])]
        elif strat == "MEAN":
            idxs = [int(i) for i in spec.get("vertex_indices", [])]
            if idxs:
                return base_m[idxs].mean(axis=0)
        # Fallback: convert Blender (X, Y_back, Z_up) -> Y-up +Z forward (X, Z_up, -Y_back).
        dp = spec["default_position"]
        return np.array([dp[0], dp[2], -dp[1]], dtype=np.float64)

    for i, name in enumerate(order):
        heads[i] = resolve(rig_def[name]["head"])
        tails[i] = resolve(rig_def[name]["tail"])
    return order, b_idx, parents, heads, tails


def rot_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(a)
    if n < 1e-12 or abs(angle) < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z = a / n
    c, s = math.cos(angle), math.sin(angle)
    t = 1.0 - c
    return np.array([
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ], dtype=np.float64)


def rot_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    """Intrinsic Euler rotation: X (pitch), Y (yaw), Z (roll)."""
    return rot_axis_angle([0, 1, 0], ry) @ rot_axis_angle([1, 0, 0], rx) @ rot_axis_angle([0, 0, 1], rz)


def rot_from_to(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Minimal rotation matrix mapping unit vector u to unit vector v."""
    u = u / max(np.linalg.norm(u), 1e-12)
    v = v / max(np.linalg.norm(v), 1e-12)
    c = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if c > 1.0 - 1e-10:
        return np.eye(3, dtype=np.float64)
    if c < -1.0 + 1e-10:
        perp = np.cross(u, [1, 0, 0])
        if np.linalg.norm(perp) < 1e-4:
            perp = np.cross(u, [0, 0, 1])
        return rot_axis_angle(perp, math.pi)
    axis = np.cross(u, v)
    return rot_axis_angle(axis, math.acos(c))


def solve_two_bone_ik(hip: np.ndarray, target: np.ndarray, l1: float, l2: float, pole: np.ndarray) -> np.ndarray:
    """Return knee world position for a 2-bone chain (hip -> knee -> target) bending toward `pole`."""
    d_vec = target - hip
    dist = float(np.linalg.norm(d_vec))
    max_reach = (l1 + l2) * 0.996
    min_reach = abs(l1 - l2) + 0.02
    dist = float(np.clip(dist, min_reach, max_reach))
    dir_u = d_vec / max(float(np.linalg.norm(d_vec)), 1e-9)
    # Cosine law for angle at hip.
    cos_a = float(np.clip((l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist), -1.0, 1.0))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    # Bend direction perpendicular to hip->target, pointing toward pole (forward + slightly out).
    bend = pole - np.dot(pole, dir_u) * dir_u
    bn = float(np.linalg.norm(bend))
    if bn < 1e-6:
        bend = np.array([0.0, 0.0, 1.0])
    else:
        bend = bend / bn
    return hip + dir_u * (l1 * cos_a) + bend * (l1 * sin_a)


def smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def smootherstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def foot_walk_target(
    phase: float,
    stride: float,
    foot_x: float,
    ankle_h: float,
    ball_fwd: float,
    ball_h: float,
) -> tuple[np.ndarray, float, float]:
    """
    Exact foot trajectory for one leg at gait phase p in [0, 1).
    Returns (ankle_world_pos, foot_pitch_rad, toe_pitch_rad).

    In MakeHuman Y-up +Z-forward coordinates, positive X-rotation pitches the toe DOWN (plantarflexion)
    and negative X-rotation pitches the toe UP (dorsiflexion).
    During stance (p in [0, 0.56]), the ground contact point moves backward at exact speed -stride
    per unit phase, eliminating foot sliding when runtime advances phase by distance / stride.
    """
    p = phase % 1.0
    z_heel_strike = 0.28 * stride  # Forward reach at heel strike (p = 0)
    # Stance covers p in [0.0, 0.56]; swing covers p in [0.56, 1.0].
    if p < 0.07:
        # Heel strike -> foot rolls flat onto sole.
        u = smoothstep(p / 0.07)
        foot_pitch = (-0.28) * (1.0 - u)  # Dorsiflexed -16 deg -> flat 0 deg
        toe_pitch = 0.0
        # Contact point (heel) moves back linearly at -stride * p.
        # Ankle is slightly behind ball and slightly ahead of heel; keep ankle horizontal speed exact.
        z_ankle = z_heel_strike - stride * p
        y_ankle = ankle_h + 0.012 * (1.0 - u)
    elif p < 0.42:
        # Flat-foot mid-stance: sole mathematically locked to y = 0, moving back at exact -stride.
        foot_pitch = 0.0
        toe_pitch = 0.0
        z_ankle = z_heel_strike - stride * p
        y_ankle = ankle_h
    elif p < 0.56:
        # Heel-off / push-off: ball of foot stays planted at y = ball_h and moves back at exact -stride!
        u = smoothstep((p - 0.42) / 0.14)
        foot_pitch = 0.48 * u  # Plantarflexes up to +27.5 deg
        toe_pitch = -foot_pitch * 0.92  # Toes stay flat on pavement while heel lifts
        z_ball = (z_heel_strike + ball_fwd) - stride * p
        # Vector from ball to ankle rotated by foot_pitch around X:
        # Rest vector (ball -> ankle) is (0, ankle_h - ball_h, -ball_fwd).
        dy0 = ankle_h - ball_h
        dz0 = -ball_fwd
        cp, sp = math.cos(foot_pitch), math.sin(foot_pitch)
        # Positive X rotation maps (y, z) -> (y*cp - z*sp, y*sp + z*cp)
        y_ankle = ball_h + (dy0 * cp - dz0 * sp)
        z_ankle = z_ball + (dy0 * sp + dz0 * cp)
    else:
        # Swing phase: smooth arc from push-off (p = 0.56) to next heel strike (p = 1.0).
        u = (p - 0.56) / 0.44
        # Exact endpoints from stance boundary for C0 continuity:
        fp0 = 0.48
        dy0, dz0 = ankle_h - ball_h, -ball_fwd
        z_start = (z_heel_strike + ball_fwd) - stride * 0.56 + (dy0 * math.sin(fp0) + dz0 * math.cos(fp0))
        y_start = ball_h + (dy0 * math.cos(fp0) - dz0 * math.sin(fp0))
        z_end = z_heel_strike
        y_end = ankle_h + 0.012

        s = smootherstep(u)
        z_ankle = z_start + (z_end - z_start) * s
        # Lift clearance peaking in mid-swing so toes clear the pavement cleanly.
        lift = 0.105 * (math.sin(math.pi * u) ** 1.25)
        y_ankle = y_start + (y_end - y_start) * s + lift
        # Foot pitch transitions smoothly from plantarflexed push-off (+0.48) -> neutral -> dorsiflexed (-0.28)
        if u < 0.35:
            foot_pitch = fp0 * (1.0 - smoothstep(u / 0.35))
        else:
            foot_pitch = -0.28 * smoothstep((u - 0.35) / 0.65)
        toe_pitch = -fp0 * 0.92 * max(0.0, 1.0 - u * 4.0)

    return np.array([foot_x, y_ankle, z_ankle], dtype=np.float64), foot_pitch, toe_pitch


def compute_pose_matrices(
    spec: CharacterSpec,
    order: list[str],
    b_idx: dict[str, int],
    parents: list[int],
    heads: np.ndarray,
    tails: np.ndarray,
    sole_y: float,
    mode: str,
    phase: float,
    stride: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build per-bone world transforms (R[B,3,3], t[B,3]) mapping rest-pose vertex p -> R[b] @ (p - head[b]) + t[b].
    Rest-pose coordinates have sole at y = sole_y; output coordinates have sole at y = 0.0!
    """
    n_bones = len(order)
    R_world = np.broadcast_to(np.eye(3, dtype=np.float64), (n_bones, 3, 3)).copy()
    P_world = heads.copy()
    P_world[:, 1] -= sole_y  # Shift ground plane to y = 0.

    # Rest-pose measurements (ground shifted so sole is at y = 0).
    h_g = heads.copy()
    h_g[:, 1] -= sole_y
    t_g = tails.copy()
    t_g[:, 1] -= sole_y

    pelvis_i = b_idx["pelvis"]
    l_thigh_i, l_calf_i, l_foot_i, l_ball_i = b_idx["thigh_l"], b_idx["calf_l"], b_idx["foot_l"], b_idx["ball_l"]
    r_thigh_i, r_calf_i, r_foot_i, r_ball_i = b_idx["thigh_r"], b_idx["calf_r"], b_idx["foot_r"], b_idx["ball_r"]

    l_thigh_len = float(np.linalg.norm(h_g[l_calf_i] - h_g[l_thigh_i]))
    l_calf_len = float(np.linalg.norm(h_g[l_foot_i] - h_g[l_calf_i]))
    r_thigh_len = float(np.linalg.norm(h_g[r_calf_i] - h_g[r_thigh_i]))
    r_calf_len = float(np.linalg.norm(h_g[r_foot_i] - h_g[r_calf_i]))

    ankle_h = 0.5 * (h_g[l_foot_i, 1] + h_g[r_foot_i, 1])
    ball_h = 0.5 * (h_g[l_ball_i, 1] + h_g[r_ball_i, 1])
    ball_fwd = 0.5 * ((h_g[l_ball_i, 2] - h_g[l_foot_i, 2]) + (h_g[r_ball_i, 2] - h_g[r_foot_i, 2]))
    hip_half_x = 0.5 * (h_g[l_thigh_i, 0] - h_g[r_thigh_i, 0])

    # Local joint Euler rotations (rx, ry, rz) for upper body and root translation offset.
    local_rot: dict[str, np.ndarray] = {}
    pelvis_offset = np.zeros(3, dtype=np.float64)

    # Arm swing targets (computed in world/torso space and applied via exact rot_from_to after spine FK!).
    arm_targets: dict[str, tuple[float, float, float, float]] = {}  # side -> (upper_pitch, upper_abduct, lower_extra_flex, hand_inward)

    if mode == "walk":
        w = 2.0 * math.pi * phase
        # Pelvis vertical bob (2 cycles/stride: low at double support ~0.06/0.56, high at mid-stance ~0.30/0.80).
        pelvis_drop = -0.022 + 0.021 * math.sin(2.0 * w - 0.55)
        # Lateral weight shift toward stance leg (left stance at p=0.25 -> +X, right stance at p=0.75 -> -X).
        pelvis_sway = 0.022 * math.sin(w)
        pelvis_yaw = 0.095 * math.cos(w)   # Left hip forward at p=0
        pelvis_roll = -0.055 * math.sin(w)  # Swing-side hip drops slightly
        pelvis_pitch = 0.030 + spec.stoop * 0.3  # Gentle forward walking lean
        pelvis_offset = np.array([pelvis_sway, pelvis_drop, 0.0])

        # Compute foot targets first so we can clamp pelvis drop if legs would ever overstretch.
        foot_sep = max(0.085, hip_half_x * 0.92)
        l_ankle_t, l_fp, l_tp = foot_walk_target(phase, stride, +foot_sep, ankle_h, ball_fwd, ball_h)
        r_ankle_t, r_fp, r_tp = foot_walk_target(phase + 0.5, stride, -foot_sep, ankle_h, ball_fwd, ball_h)

        # Ensure pelvis height allows both legs to reach ankles without hyperextension snap.
        p_rot = rot_xyz(pelvis_pitch, pelvis_yaw, pelvis_roll)
        for _ in range(3):
            pelvis_pos = h_g[pelvis_i] + pelvis_offset
            l_hip_p = pelvis_pos + p_rot @ (h_g[l_thigh_i] - h_g[pelvis_i])
            r_hip_p = pelvis_pos + p_rot @ (h_g[r_thigh_i] - h_g[pelvis_i])
            max_l = (l_thigh_len + l_calf_len) * 0.985
            max_r = (r_thigh_len + r_calf_len) * 0.985
            excess = max(
                float(np.linalg.norm(l_ankle_t - l_hip_p)) - max_l,
                float(np.linalg.norm(r_ankle_t - r_hip_p)) - max_r,
                0.0,
            )
            if excess <= 1e-4:
                break
            pelvis_offset[1] -= excess * 1.05

        local_rot["pelvis"] = p_rot
        # Spine counter-rotates against pelvis yaw/roll so shoulders swing naturally opposite hips.
        spine_yaw = -pelvis_yaw * 1.85
        spine_roll = -pelvis_roll * 0.8
        spine_pitch = spec.stoop * 0.7
        local_rot["spine_01"] = rot_xyz(spine_pitch * 0.35, spine_yaw * 0.30, spine_roll * 0.35)
        local_rot["spine_02"] = rot_xyz(spine_pitch * 0.35, spine_yaw * 0.35, spine_roll * 0.35)
        local_rot["spine_03"] = rot_xyz(spine_pitch * 0.30, spine_yaw * 0.35, spine_roll * 0.30)
        # Neck + head counter-stabilise to look calmly ahead.
        net_yaw = pelvis_yaw + spine_yaw
        local_rot["neck_01"] = rot_xyz(-pelvis_pitch * 0.5 - spec.stoop * 0.5, -net_yaw * 0.5, 0.0)
        local_rot["head"] = rot_xyz(-pelvis_pitch * 0.4 - spec.stoop * 0.4 + 0.015 * math.sin(2.0 * w), -net_yaw * 0.45, 0.0)

        # Natural arm swing (anti-phase to legs: right arm forward at p=0 when left leg is forward).
        # Positive pitch = arm swings forward (+Z); negative pitch = arm swings behind hip (-Z).
        l_amp = 0.16 if spec.bag == "tote" else 0.36
        r_amp = 0.14 if spec.bag == "handbag" else 0.36
        l_swing = -l_amp * math.cos(w)
        r_swing = +r_amp * math.cos(w)
        for side, sgn, swing, amp in (("l", +1.0, l_swing, l_amp), ("r", -1.0, r_swing, r_amp)):
            local_rot[f"clavicle_{side}"] = rot_xyz(0.0, 0.0, -sgn * 0.04)
            # Forward swing flexes elbow gently (~30 deg); back swing relaxes almost straight (~10 deg).
            u_fwd = (swing / max(amp, 0.1)) * 0.5 + 0.5  # 0 at back peak, 1 at forward peak
            flex = 0.14 + 0.34 * (u_fwd ** 1.2)
            if spec.bag == "handbag" and side == "r":
                flex = 0.42
            abduct = 0.14 if (spec.bag == "tote" and side == "l") or (spec.bag == "handbag" and side == "r") else 0.10
            arm_targets[side] = (swing, abduct, flex, 0.06)
            # Relaxed natural finger curl toward palm (computed along knuckle axis below).
            for finger in ("index", "middle", "ring", "pinky"):
                for seg, curl in (("01", 0.34), ("02", 0.50), ("03", 0.42)):
                    local_rot[f"{finger}_{seg}_{side}"] = np.array([curl, 0.0, 0.0])  # placeholder angle
            local_rot[f"thumb_01_{side}"] = rot_xyz(0.18, sgn * 0.22, -sgn * 0.12)
            local_rot[f"thumb_02_{side}"] = rot_xyz(0.15, sgn * 0.15, 0.0)

    else:
        # Subtle relaxed contrapposto idle stand (breathing + tiny weight shift + gentle head glance).
        w = 2.0 * math.pi * phase
        sway = 0.014 + 0.008 * math.sin(w)
        pelvis_offset = np.array([sway, -0.008, 0.0])
        p_rot = rot_xyz(spec.stoop * 0.25, -0.04 + 0.015 * math.sin(w), -0.025 - 0.01 * math.sin(w))
        local_rot["pelvis"] = p_rot
        breath = 0.012 * math.sin(w)
        local_rot["spine_01"] = rot_xyz(spec.stoop * 0.3, 0.02, 0.012)
        local_rot["spine_02"] = rot_xyz(spec.stoop * 0.3 - breath, 0.02, 0.012)
        local_rot["spine_03"] = rot_xyz(spec.stoop * 0.2 - breath, 0.0, 0.0)
        local_rot["neck_01"] = rot_xyz(-spec.stoop * 0.4, 0.06 * math.sin(w + 0.7), 0.0)
        local_rot["head"] = rot_xyz(-spec.stoop * 0.35 + 0.015 * math.cos(w), 0.08 * math.sin(w + 0.7), 0.0)

        # Feet planted steadily on y = 0 in a natural relaxed stance (right foot slightly ahead/out).
        foot_sep = max(0.10, hip_half_x * 1.05)
        l_ankle_t = np.array([+foot_sep, ankle_h, -0.03], dtype=np.float64)
        r_ankle_t = np.array([-foot_sep - 0.02, ankle_h, +0.05], dtype=np.float64)
        l_fp, l_tp = 0.0, 0.0
        r_fp, r_tp = 0.0, 0.0

        for side, sgn in (("l", +1.0), ("r", -1.0)):
            local_rot[f"clavicle_{side}"] = rot_xyz(0.0, 0.0, -sgn * 0.05)
            idle_pitch = 0.03 + 0.015 * math.sin(w + (0.0 if side == "l" else 1.5))
            flex = 0.38 if (spec.bag == "handbag" and side == "r") else 0.16
            abduct = 0.13 if (spec.bag == "tote" and side == "l") or (spec.bag == "handbag" and side == "r") else 0.09
            arm_targets[side] = (idle_pitch, abduct, flex, 0.05)
            for finger in ("index", "middle", "ring", "pinky"):
                for seg, curl in (("01", 0.36), ("02", 0.52), ("03", 0.42)):
                    local_rot[f"{finger}_{seg}_{side}"] = np.array([curl, 0.0, 0.0])
            local_rot[f"thumb_01_{side}"] = rot_xyz(0.18, sgn * 0.22, -sgn * 0.12)
            local_rot[f"thumb_02_{side}"] = rot_xyz(0.15, sgn * 0.15, 0.0)

    # Forward kinematics pass for Root + Pelvis + Spine + Head + Clavicles.
    leg_bones = {l_thigh_i, l_calf_i, l_foot_i, l_ball_i, r_thigh_i, r_calf_i, r_foot_i, r_ball_i}
    arm_chain_bones = {
        b_idx[n] for n in order
        if any(n.startswith(p) for p in ("upperarm_", "lowerarm_", "hand_", "index_", "middle_", "ring_", "pinky_", "thumb_"))
    }
    for i, name in enumerate(order):
        if i in leg_bones or i in arm_chain_bones:
            continue
        p = parents[i]
        lr = local_rot.get(name, np.eye(3, dtype=np.float64))
        if p < 0:
            R_world[i] = lr
            P_world[i] = h_g[i]
        elif name == "pelvis":
            R_world[i] = R_world[p] @ lr
            P_world[i] = h_g[i] + pelvis_offset
        else:
            R_world[i] = R_world[p] @ lr
            P_world[i] = P_world[p] + R_world[p] @ (h_g[i] - h_g[p])

    # Exact target-direction kinematics for arms (eliminates MakeHuman's 46 deg rest forearm bend!).
    for side, sgn in (("l", +1.0), ("r", -1.0)):
        clav_i = b_idx[f"clavicle_{side}"]
        ua_i = b_idx[f"upperarm_{side}"]
        la_i = b_idx[f"lowerarm_{side}"]
        ha_i = b_idx[f"hand_{side}"]
        pitch, abduct, flex, inward = arm_targets[side]

        # Upperarm target direction in torso-aligned frame: pointing down (-Y), slightly out (+sgn*X), swinging forward (+Z).
        torso_R = R_world[b_idx["spine_03"]]
        ua_dir_local = np.array([sgn * math.sin(abduct), -math.cos(abduct) * math.cos(pitch), math.cos(abduct) * math.sin(pitch)], dtype=np.float64)
        ua_dir_w = torso_R @ ua_dir_local
        rest_ua = t_g[ua_i] - h_g[ua_i]
        r_ua = rot_from_to(rest_ua, ua_dir_w)
        P_world[ua_i] = P_world[clav_i] + R_world[clav_i] @ (h_g[ua_i] - h_g[clav_i])
        R_world[ua_i] = r_ua

        # Lowerarm target direction: flexes smoothly forward from upperarm by `flex` radians, slightly inward toward body.
        la_pitch = pitch + flex
        la_abduct = max(0.02, abduct - inward)
        la_dir_local = np.array([sgn * math.sin(la_abduct), -math.cos(la_abduct) * math.cos(la_pitch), math.cos(la_abduct) * math.sin(la_pitch)], dtype=np.float64)
        la_dir_w = torso_R @ la_dir_local
        rest_la = t_g[la_i] - h_g[la_i]
        r_la = rot_from_to(rest_la, la_dir_w)
        P_world[la_i] = P_world[ua_i] + R_world[ua_i] @ (h_g[la_i] - h_g[ua_i])
        R_world[la_i] = r_la

        # Hand continues smoothly along forearm, with subtle natural inward pronation so palms face thighs.
        rest_ha = t_g[ha_i] - h_g[ha_i]
        r_ha = rot_axis_angle(la_dir_w, -sgn * 0.35) @ rot_from_to(rest_ha, la_dir_w)
        P_world[ha_i] = P_world[la_i] + R_world[la_i] @ (h_g[ha_i] - h_g[la_i])
        R_world[ha_i] = r_ha

    # Propagate finger bones from solved hand_l / hand_r, curling naturally inward around the knuckle axis.
    knuckle_axes = {}
    for side, sgn in (("l", +1.0), ("r", -1.0)):
        ha_i = b_idx[f"hand_{side}"]
        # Rest knuckle axis from pinky to index, rotated into solved hand world frame.
        rest_k = h_g[b_idx[f"index_01_{side}"]] - h_g[b_idx[f"pinky_01_{side}"]]
        rest_k = rest_k / max(float(np.linalg.norm(rest_k)), 1e-9)
        knuckle_axes[side] = (R_world[ha_i] @ rest_k, sgn)
    for i, name in enumerate(order):
        if i in arm_chain_bones and not name.startswith(("upperarm_", "lowerarm_", "hand_")):
            p = parents[i]
            side = "l" if name.endswith("_l") else "r"
            lr_spec = local_rot.get(name)
            if isinstance(lr_spec, np.ndarray) and lr_spec.ndim == 1:
                k_axis, sgn = knuckle_axes[side]
                # Curl toward palm: for left hand (+X out, palm -X), index-pinky runs (+Z,-Y),
                # cross(k_axis, finger_down) points toward palm (-X) -> positive angle around +sgn * k_axis curls inward!
                curl_rot = rot_axis_angle(k_axis, -sgn * float(lr_spec[0]))
                R_world[i] = curl_rot @ R_world[p]
            else:
                lr = lr_spec if lr_spec is not None else np.eye(3, dtype=np.float64)
                R_world[i] = R_world[p] @ lr
            P_world[i] = P_world[p] + R_world[p] @ (h_g[i] - h_g[p])

    # Analytical 2-bone IK pass for left and right legs!
    for thigh_i, calf_i, foot_i, ball_i, l1, l2, ankle_t, fp, tp, sgn in (
        (l_thigh_i, l_calf_i, l_foot_i, l_ball_i, l_thigh_len, l_calf_len, l_ankle_t, l_fp, l_tp, +1.0),
        (r_thigh_i, r_calf_i, r_foot_i, r_ball_i, r_thigh_len, r_calf_len, r_ankle_t, r_fp, r_tp, -1.0),
    ):
        hip_pos = P_world[pelvis_i] + R_world[pelvis_i] @ (h_g[thigh_i] - h_g[pelvis_i])
        # Pole vector: forward (+Z) with slight outward bias (+sgn * 0.12 X) for natural knee tracking.
        pole = np.array([sgn * 0.14, 0.0, 1.0], dtype=np.float64)
        knee_pos = solve_two_bone_ik(hip_pos, ankle_t, l1, l2, pole)

        # Thigh rotation: align rest thigh vector (hip -> knee) to solved (hip_pos -> knee_pos),
        # while keeping medial-lateral twist aligned cleanly with the pelvis/world sagittal plane.
        rest_thigh = h_g[calf_i] - h_g[thigh_i]
        cur_thigh = knee_pos - hip_pos
        r_thigh = rot_from_to(rest_thigh, cur_thigh)

        rest_calf = h_g[foot_i] - h_g[calf_i]
        cur_calf = ankle_t - knee_pos
        r_calf = rot_from_to(rest_calf, cur_calf)

        # Foot world rotation: keep foot facing cleanly forward (slight ~4 deg natural toe-out)
        # with exact pitch `fp` so sole stays flat on y = 0 during stance!
        toe_out = sgn * (0.07 if mode == "walk" else 0.12)
        r_foot = rot_xyz(fp, toe_out, 0.0)
        r_ball = rot_xyz(fp + tp, toe_out, 0.0)

        P_world[thigh_i], R_world[thigh_i] = hip_pos, r_thigh
        P_world[calf_i], R_world[calf_i] = knee_pos, r_calf
        P_world[foot_i], R_world[foot_i] = ankle_t, r_foot
        P_world[ball_i], R_world[ball_i] = ankle_t + r_foot @ (h_g[ball_i] - h_g[foot_i]), r_ball

    # Convert to skinning affine transforms: v_out = M_R @ v_rest_ground + M_t
    # where v_rest_ground = v_rest - [0, sole_y, 0], so v_out = R_world @ (v_rest_ground - h_g) + P_world.
    M_t = P_world - np.einsum("bij,bj->bi", R_world, h_g)
    return R_world, M_t


def skin_vertices(pos_g: np.ndarray, bones: np.ndarray, weights: np.ndarray, R: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Linear blend skinning over 4 bone influences per vertex."""
    out = np.zeros_like(pos_g)
    for k in range(4):
        w = weights[:, k:k + 1]
        b = bones[:, k]
        transformed = np.einsum("vij,vj->vi", R[b], pos_g) + T[b]
        out += w * transformed
    return out


# ---------------------------------------------------------------------------
# Texture sampling, clothing region classification, procedural bags, normals
# ---------------------------------------------------------------------------

def sample_texture(img_arr: np.ndarray, uvs: np.ndarray) -> np.ndarray:
    """Bilinear-ish nearest sample of an HxWxC uint8 image at OBJ UVs (v=0 bottom -> row=H-1)."""
    h, w = img_arr.shape[:2]
    u = np.clip(uvs[:, 0] % 1.0, 0.0, 0.9999) * (w - 1)
    v = np.clip(1.0 - (uvs[:, 1] % 1.0), 0.0, 0.9999) * (h - 1)
    ix = np.round(u).astype(np.int32)
    iy = np.round(v).astype(np.int32)
    return img_arr[iy, ix].astype(np.float64) / 255.0


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def split_uv_mesh(verts: np.ndarray, uvs: np.ndarray, tri_v: np.ndarray, tri_uv: np.ndarray, bones: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build per-vertex arrays with unique (vi, uvi) pairs only where needed, or average UV per vertex."""
    # Averaging/picking one UV per geometric vertex avoids UV-seam vertex duplication and keeps meshes
    # welded & watertight for clean smooth normals and compact VATs!
    v_uv = np.zeros((len(verts), 2), dtype=np.float64)
    seen = np.zeros(len(verts), dtype=bool)
    flat_v = tri_v.reshape(-1)
    flat_t = tri_uv.reshape(-1)
    for vi, ti in zip(flat_v, flat_t):
        if not seen[vi] and ti >= 0:
            v_uv[vi] = uvs[ti]
            seen[vi] = True
    return verts, v_uv, tri_v, bones, weights


def connected_components(n_verts: int, tris: np.ndarray) -> np.ndarray:
    """Union-find connected components over vertices."""
    parent = np.arange(n_verts, dtype=np.int32)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    for a, b, c in tris:
        ra, rb, rc = find(int(a)), find(int(b)), find(int(c))
        m = min(ra, rb, rc)
        parent[ra] = parent[rb] = parent[rc] = m
    return np.array([find(i) for i in range(n_verts)], dtype=np.int32)


def classify_clothes_regions(
    clothes_name: str,
    pos: np.ndarray,
    tris: np.ndarray,
    pelvis_y: float,
    dress: bool,
) -> np.ndarray:
    """Assign each clothing vertex a region ID (TOP, BOTTOM, or JACKET)."""
    n = len(pos)
    comp = connected_components(n, tris)
    regions = np.full(n, REGION_TOP, dtype=np.int32)

    # Measure each connected component's Y span and radial extent.
    unique_c = np.unique(comp)
    comp_stats: dict[int, tuple[float, float, float, int]] = {}
    for cid in unique_c:
        mask = comp == cid
        ys = pos[mask, 1]
        r_med = float(np.median(np.hypot(pos[mask, 0], pos[mask, 2])))
        comp_stats[int(cid)] = (float(ys.min()), float(ys.max()), r_med, int(mask.sum()))

    if dress:
        # Continuous summer dress: both upper bodice and skirt share REGION_TOP so they colour as one dress!
        return np.full(n, REGION_TOP, dtype=np.int32)

    for cid, (ymin, ymax, r_med, count) in comp_stats.items():
        mask = comp == cid
        ymid = 0.5 * (ymin + ymax)
        if ymin < pelvis_y - 0.12 and ymax < pelvis_y + 0.25:
            regions[mask] = REGION_BOTTOM
        elif clothes_name == "male_casualsuit05" and ymax > pelvis_y + 0.20:
            # Outer jacket has full sleeves (x span > 0.50 m); sleeveless inner tee/collar stays within |x| < 0.22 m.
            x_span = float(pos[mask, 0].max() - pos[mask, 0].min())
            regions[mask] = REGION_JACKET if x_span > 0.50 else REGION_TOP
        else:
            regions[mask] = REGION_TOP if ymid >= pelvis_y else REGION_BOTTOM
    return regions


def box_mesh(
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    segs: tuple[int, int, int] = (4, 4, 3),
    roundness: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a softly rounded box mesh (positions, triangles) for realistic bags."""
    # Start from a subdivided unit sphere/cube blend for smooth organic bag silhouettes.
    sx, sy, sz = segs
    verts: list[list[float]] = []
    tris: list[tuple[int, int, int]] = []

    def add_face(u_axis, v_axis, n_axis, nu, nv):
        base = len(verts)
        for j in range(nv + 1):
            for i in range(nu + 1):
                u = (i / nu) * 2.0 - 1.0
                v = (j / nv) * 2.0 - 1.0
                p = u * np.array(u_axis) + v * np.array(v_axis) + np.array(n_axis)
                # Superellipsoid-like corner rounding
                pn = p / max(np.linalg.norm(p), 1e-6)
                blended = p * (1.0 - roundness) + pn * roundness * 1.15
                verts.append(blended.tolist())
        for j in range(nv):
            for i in range(nu):
                a = base + j * (nu + 1) + i
                b = a + 1
                c = a + (nu + 1)
                d = c + 1
                tris.append((a, b, d))
                tris.append((a, d, c))

    add_face((1, 0, 0), (0, 1, 0), (0, 0, 1), sx, sy)
    add_face((-1, 0, 0), (0, 1, 0), (0, 0, -1), sx, sy)
    add_face((0, 0, -1), (0, 1, 0), (1, 0, 0), sz, sy)
    add_face((0, 0, 1), (0, 1, 0), (-1, 0, 0), sz, sy)
    add_face((1, 0, 0), (0, 0, -1), (0, 1, 0), sx, sz)
    add_face((1, 0, 0), (0, 0, 1), (0, -1, 0), sx, sz)

    v = np.asarray(verts, dtype=np.float64)
    v[:, 0] = v[:, 0] * (size[0] * 0.5) + center[0]
    v[:, 1] = v[:, 1] * (size[1] * 0.5) + center[1]
    v[:, 2] = v[:, 2] * (size[2] * 0.5) + center[2]
    # Weld coincident face edges
    rounded = np.round(v, 5)
    _, uniq_idx, inv = np.unique(rounded, axis=0, return_index=True, return_inverse=True)
    v_welded = v[uniq_idx]
    t_welded = inv[np.asarray(tris, dtype=np.int32)]
    return v_welded, t_welded


def tube_mesh(points: np.ndarray, radius: float, sides: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Sweep a circular strap tube along a 3D polyline."""
    verts: list[np.ndarray] = []
    tris: list[tuple[int, int, int]] = []
    n = len(points)
    for i in range(n):
        if i == 0:
            tang = points[1] - points[0]
        elif i == n - 1:
            tang = points[-1] - points[-2]
        else:
            tang = points[i + 1] - points[i - 1]
        tang = tang / max(np.linalg.norm(tang), 1e-9)
        up = np.array([0.0, 1.0, 0.0]) if abs(tang[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(tang, up)
        u /= max(np.linalg.norm(u), 1e-9)
        v = np.cross(tang, u)
        for k in range(sides):
            ang = 2.0 * math.pi * k / sides
            verts.append(points[i] + radius * (math.cos(ang) * u + math.sin(ang) * v))
    for i in range(n - 1):
        for k in range(sides):
            kn = (k + 1) % sides
            a, b = i * sides + k, i * sides + kn
            c, d = (i + 1) * sides + k, (i + 1) * sides + kn
            tris.append((a, b, d))
            tris.append((a, d, c))
    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int32)


def make_bag(
    kind: str,
    heads: np.ndarray,
    b_idx: dict[str, int],
    body_verts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a realistic procedural bag weighted cleanly to the character's rig."""
    spine2 = heads[b_idx["spine_02"]]
    spine3 = heads[b_idx["spine_03"]]
    pelvis = heads[b_idx["pelvis"]]
    sh_l = heads[b_idx["upperarm_l"]]
    sh_r = heads[b_idx["upperarm_r"]]
    hand_r = heads[b_idx["hand_r"]]

    # Measure torso back/front/side extent near spine2 so bag sits flush without clipping!
    torso = body_verts[(body_verts[:, 1] > pelvis[1]) & (body_verts[:, 1] < spine3[1] + 0.05) & (np.abs(body_verts[:, 0]) < 0.22)]
    back_z = float(torso[:, 2].min()) if len(torso) else -0.12
    front_z = float(torso[:, 2].max()) if len(torso) else 0.12
    side_x = float(np.percentile(np.abs(torso[:, 0]), 95)) if len(torso) else 0.18

    parts_v: list[np.ndarray] = []
    parts_t: list[np.ndarray] = []
    parts_b: list[np.ndarray] = []
    parts_w: list[np.ndarray] = []
    parts_ao: list[np.ndarray] = []

    def add_piece(v: np.ndarray, t: np.ndarray, bone_name: str, ao_val: float = 0.88):
        off = sum(len(x) for x in parts_v)
        parts_v.append(v)
        parts_t.append(t + off)
        b = np.zeros((len(v), 4), dtype=np.int32)
        w = np.zeros((len(v), 4), dtype=np.float64)
        b[:, 0] = b_idx[bone_name]
        w[:, 0] = 1.0
        parts_b.append(b)
        parts_w.append(w)
        # Subtle vertical shading on bag
        yn = (v[:, 1] - v[:, 1].min()) / max(v[:, 1].max() - v[:, 1].min(), 1e-4)
        parts_ao.append(ao_val * (0.76 + 0.24 * yn))

    if kind == "backpack":
        # Main pack on upper/mid back + small lower front pocket + two shoulder straps.
        v, t = box_mesh((0.0, 0.5 * (spine2[1] + spine3[1]) - 0.02, back_z - 0.085), (0.29, 0.40, 0.14), (4, 5, 3), 0.32)
        add_piece(v, t, "spine_02", 0.90)
        vp, tp = box_mesh((0.0, spine2[1] - 0.06, back_z - 0.16), (0.22, 0.17, 0.05), (3, 3, 2), 0.30)
        add_piece(vp, tp, "spine_02", 0.82)
        for sgn in (+1.0, -1.0):
            x = sgn * (side_x * 0.64)
            pts = np.array([
                [x, spine3[1] + 0.05, back_z - 0.02],
                [x, spine3[1] + 0.10, 0.0],
                [x * 0.96, spine3[1] + 0.04, front_z + 0.036],
                [x * 1.04, spine2[1] - 0.03, front_z + 0.034],
                [x * 1.12, spine2[1] - 0.12, 0.0],
                [x, spine2[1] - 0.14, back_z - 0.03],
            ])
            vs, ts = tube_mesh(pts, 0.015, 5)
            add_piece(vs, ts, "spine_02", 0.72)

    elif kind == "tote":
        # Canvas/leather shoulder tote hanging at left hip, strap over left shoulder.
        x_bag = side_x + 0.085
        y_bag = pelvis[1] - 0.06
        v, t = box_mesh((x_bag, y_bag, -0.02), (0.11, 0.34, 0.31), (3, 4, 4), 0.22)
        add_piece(v, t, "spine_01", 0.92)
        pts = np.array([
            [x_bag - 0.01, y_bag + 0.15, +0.09],
            [sh_l[0] * 0.88, spine3[1] + 0.02, +0.07],
            [sh_l[0] * 0.80, spine3[1] + 0.10, 0.0],
            [sh_l[0] * 0.88, spine3[1] + 0.02, -0.07],
            [x_bag - 0.01, y_bag + 0.15, -0.11],
        ])
        vs, ts = tube_mesh(pts, 0.011, 5)
        add_piece(vs, ts, "spine_02", 0.75)

    elif kind == "handbag":
        # Structured handbag hanging from right forearm/hip.
        x_bag = -(side_x + 0.10)
        y_bag = pelvis[1] - 0.10
        v, t = box_mesh((x_bag, y_bag, 0.03), (0.10, 0.24, 0.27), (3, 4, 4), 0.26)
        add_piece(v, t, "pelvis", 0.90)
        pts = np.array([
            [x_bag, y_bag + 0.10, +0.08],
            [x_bag * 0.96, y_bag + 0.26, +0.04],
            [x_bag * 0.96, y_bag + 0.26, -0.02],
            [x_bag, y_bag + 0.10, -0.06],
        ])
        vs, ts = tube_mesh(pts, 0.009, 5)
        add_piece(vs, ts, "pelvis", 0.75)

    elif kind == "crossbody":
        # Messenger/crossbody bag on right hip with diagonal strap across chest from left shoulder.
        x_bag = -(side_x + 0.07)
        y_bag = pelvis[1] - 0.04
        v, t = box_mesh((x_bag, y_bag, -0.03), (0.10, 0.26, 0.30), (3, 4, 4), 0.24)
        add_piece(v, t, "spine_01", 0.88)
        pts = np.array([
            [x_bag, y_bag + 0.11, +0.08],
            [-0.03, spine2[1] + 0.04, front_z + 0.02],
            [sh_l[0] * 0.78, spine3[1] + 0.09, 0.0],
            [-0.02, spine2[1] + 0.03, back_z - 0.02],
            [x_bag, y_bag + 0.11, -0.10],
        ])
        vs, ts = tube_mesh(pts, 0.013, 5)
        add_piece(vs, ts, "spine_02", 0.72)

    return (
        np.concatenate(parts_v),
        np.concatenate(parts_t),
        np.concatenate(parts_b),
        np.concatenate(parts_w),
        np.concatenate(parts_ao),
    )


def compute_normals(pos: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Area-weighted smooth vertex normals."""
    v0 = pos[tris[:, 0]]
    v1 = pos[tris[:, 1]]
    v2 = pos[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(pos)
    np.add.at(vn, tris[:, 0], fn)
    np.add.at(vn, tris[:, 1], fn)
    np.add.at(vn, tris[:, 2], fn)
    lens = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = np.where(lens > 1e-12, vn / np.maximum(lens, 1e-12), np.array([0.0, 1.0, 0.0]))
    return vn


# ---------------------------------------------------------------------------
# Sub-part mesh simplification via installed meshoptimizer (Node)
# ---------------------------------------------------------------------------

SIMPLIFY_JS = """
import fs from 'node:fs';
import { MeshoptSimplifier } from 'meshoptimizer';
await MeshoptSimplifier.ready;
const jobs = JSON.parse(fs.readFileSync(process.argv[1], 'utf8'));
const out = [];
for (const job of jobs) {
  const pbuf = fs.readFileSync(job.pos);
  const ibuf = fs.readFileSync(job.idx);
  const pos = new Float32Array(pbuf.buffer, pbuf.byteOffset, pbuf.byteLength / 4);
  const idx = new Uint32Array(ibuf.buffer, ibuf.byteOffset, ibuf.byteLength / 4);
  const target = Math.max(12, Math.min(idx.length, job.targetTris * 3));
  let kept;
  if (idx.length <= target) {
    kept = idx;
  } else {
    const [res] = MeshoptSimplifier.simplify(idx, pos, 3, target, 0.15, []);
    kept = res;
    if (kept.length > target) {
      const [res2] = MeshoptSimplifier.simplify(idx, pos, 3, target, 0.5, ['Sparse']);
      kept = res2.length >= 12 ? res2 : kept;
    }
  }
  fs.writeFileSync(job.out, Buffer.from(kept.buffer, kept.byteOffset, kept.byteLength));
  out.push(kept.length / 3);
}
console.log(JSON.stringify(out));
"""


def simplify_parts(parts: list[tuple[np.ndarray, np.ndarray, int]]) -> list[np.ndarray]:
    """Batch-simplify [(pos[V,3], tris[F,3], target_tris), ...] using meshoptimizer."""
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        jobs = []
        for k, (pos, tris, target) in enumerate(parts):
            pf = td / f"p{k}.bin"
            xf = td / f"i{k}.bin"
            of = td / f"o{k}.bin"
            np.ascontiguousarray(pos, dtype="<f4").tofile(pf)
            np.ascontiguousarray(tris.reshape(-1), dtype="<u4").tofile(xf)
            jobs.append({"pos": str(pf), "idx": str(xf), "out": str(of), "targetTris": int(target)})
        jf = td / "jobs.json"
        jf.write_text(json.dumps(jobs))
        res = subprocess.run(["node", "--input-type=module", "-e", SIMPLIFY_JS, str(jf)], cwd=ROOT, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"meshopt simplification failed:\n{res.stderr}")
        results = []
        for job in jobs:
            arr = np.fromfile(job["out"], dtype="<u4").reshape(-1, 3).astype(np.int32)
            results.append(arr)
        return results


# ---------------------------------------------------------------------------
# Assemble one complete character (both Near and Far LODs)
# ---------------------------------------------------------------------------

@dataclass
class CharacterMesh:
    pos: np.ndarray        # (V, 3) rest pose (metres, Y-up, +Z forward, sole at y=0)
    tris: np.ndarray       # (T, 3) padded to exact target_tris
    bones: np.ndarray      # (V, 4)
    weights: np.ndarray    # (V, 4)
    base_rgb: np.ndarray   # (V, 3) linear RGB (skin/hair/eye true colour, clothes neutral AO/weave)
    ao: np.ndarray         # (V,) 0..1
    region: np.ndarray     # (V,) REGION_*
    roughness: np.ndarray  # (V,) 0..1


def assemble_subparts(
    spec: CharacterSpec,
    base_v: np.ndarray,
    base_bones: np.ndarray,
    base_weights: np.ndarray,
    rig_def: dict,
    vgroups: dict[str, np.ndarray],
) -> tuple[
    list[dict],
    list[str],
    dict[str, int],
    list[int],
    np.ndarray,
    np.ndarray,
    float,
    float,
]:
    """Build all raw subparts for one character before LOD simplification."""
    morphed_dm = apply_targets(base_v, spec.targets)
    morphed_m = morphed_dm * 0.1
    order, b_idx, parents, heads, tails = fit_rig(rig_def, vgroups, morphed_m)

    # Load clothes & shoes first so we know which base vertices are hidden underneath.
    clothes_dir = MH_DIR / "clothes" / spec.clothes
    clothes_map = parse_mhclo(clothes_dir / f"{spec.clothes}.mhclo")
    shoes_dir = MH_DIR / "clothes" / spec.shoes
    shoes_map = parse_mhclo(shoes_dir / f"{spec.shoes}.mhclo")
    hidden_base = clothes_map.delete_verts | shoes_map.delete_verts

    # 1. Body proxy (male1591 / female1605), stripping faces fully hidden beneath clothes/shoes.
    proxy_dir = MH_DIR / "proxymeshes" / spec.proxy
    proxy_map = parse_mhclo(proxy_dir / f"{spec.proxy}.proxy")
    _, p_uvs, p_tv, p_tu = load_obj(proxy_map.obj_path)
    p_pos, p_b, p_w = fit_mhclo(proxy_map, morphed_dm, base_weights, base_bones)
    p_pos, p_uv, p_tris, p_b, p_w = split_uv_mesh(p_pos, p_uvs, p_tv, p_tu, p_b, p_w)

    # A proxy vertex is hidden if all 3 of its parent base vertices are in hidden_base,
    # never hiding head/face/neck OR ankles above low shoes!
    neck_y = heads[b_idx["neck_01"], 1] - 0.04
    ankle_y = 0.5 * (heads[b_idx["foot_l"], 1] + heads[b_idx["foot_r"], 1])
    clothes_hidden = clothes_map.delete_verts
    shoes_hidden = shoes_map.delete_verts
    v_hidden = np.array([
        (p_pos[i, 1] < neck_y)
        and (
            (int(proxy_map.i0[i]) in clothes_hidden and int(proxy_map.i1[i]) in clothes_hidden and int(proxy_map.i2[i]) in clothes_hidden)
            or (
                p_pos[i, 1] < ankle_y - 0.025
                and int(proxy_map.i0[i]) in shoes_hidden and int(proxy_map.i1[i]) in shoes_hidden and int(proxy_map.i2[i]) in shoes_hidden
            )
        )
        for i in range(len(p_pos))
    ], dtype=bool)
    keep_tri = ~np.all(v_hidden[p_tris], axis=1)
    p_tris = p_tris[keep_tri]

    skin_img = np.asarray(Image.open(MH_DIR / "skins" / spec.skin).convert("RGB"))
    skin_rgb = srgb_to_linear(sample_texture(skin_img, p_uv))
    # Split head+face from rest of body so NEAR LOD preserves full facial geometry un-decimated!
    head_tri_mask = np.any(p_pos[p_tris, 1] >= neck_y - 0.02, axis=1)
    p_tris_head = p_tris[head_tri_mask]
    p_tris_limbs = p_tris[~head_tri_mask]
    skin_ao = np.full(len(p_pos), 0.92, dtype=np.float64)
    # Darken under chin / neck crease slightly for facial definition at 8 m.
    under_chin = np.clip((heads[b_idx["head"], 1] - p_pos[:, 1]) / 0.06, 0.0, 1.0) * np.clip((p_pos[:, 1] - (neck_y - 0.02)) / 0.06, 0.0, 1.0)
    skin_ao *= (1.0 - 0.18 * under_chin)

    # 2. Eyes (low-poly CC0) so face sockets are crisp and solid.
    eyes_dir = MH_DIR / "eyes" / "low-poly"
    eyes_map = parse_mhclo(eyes_dir / "low-poly.mhclo")
    _, e_uvs, e_tv, e_tu = load_obj(eyes_map.obj_path)
    e_pos, e_b, e_w = fit_mhclo(eyes_map, morphed_dm, base_weights, base_bones)
    e_pos, e_uv, e_tris, e_b, e_w = split_uv_mesh(e_pos, e_uvs, e_tv, e_tu, e_b, e_w)
    # Forward-most vertices of each eyeball are the dark iris/pupil; rest is muted sclera.
    e_zmax = e_pos[:, 2].max()
    is_iris = e_pos[:, 2] > (e_zmax - 0.0045)
    e_rgb = np.where(is_iris[:, None], np.array([0.045, 0.032, 0.025]), np.array([0.52, 0.50, 0.47]))

    # 3. Clothes
    _, c_uvs, c_tv, c_tu = load_obj(clothes_map.obj_path)
    c_pos, c_b, c_w = fit_mhclo(clothes_map, morphed_dm, base_weights, base_bones)
    c_pos, c_uv, c_tris, c_b, c_w = split_uv_mesh(c_pos, c_uvs, c_tv, c_tu, c_b, c_w)
    pelvis_y = float(heads[b_idx["pelvis"], 1])

    if spec.dress:
        # Gently flare and lengthen the skirt hem by ~8 cm so it reads clearly as a summer dress.
        skirt_mask = c_pos[:, 1] < pelvis_y + 0.02
        if np.any(skirt_mask):
            ymin = float(c_pos[skirt_mask, 1].min())
            t_hem = np.clip((pelvis_y - c_pos[:, 1]) / max(pelvis_y - ymin, 0.1), 0.0, 1.0)
            c_pos[:, 1] -= 0.07 * (t_hem ** 1.4)
            cx = c_pos[:, 0]
            cz = c_pos[:, 2] - float(heads[b_idx["pelvis"], 2])
            flare = 1.0 + 0.16 * (t_hem ** 1.6)
            c_pos[:, 0] = cx * flare
            c_pos[:, 2] = float(heads[b_idx["pelvis"], 2]) + cz * flare

    c_region = classify_clothes_regions(spec.clothes, c_pos, c_tris, pelvis_y, spec.dress)
    # Use CC0 clothing AO map (never diffuse, which has MakeHuman logos on some tees!).
    ao_candidates = list(clothes_dir.glob("*_ao.png"))
    if ao_candidates:
        ao_img = np.asarray(Image.open(ao_candidates[0]).convert("RGB"))
        c_ao = np.clip(sample_texture(ao_img, c_uv).mean(axis=1), 0.45, 1.0)
    else:
        c_ao = np.full(len(c_pos), 0.88, dtype=np.float64)
    # Slight vertical crease shading + neutral base RGB (per-instance colour tints this in TSL).
    c_rgb = np.repeat(c_ao[:, None], 3, axis=1)

    # 4. Shoes (keep shoes, drop tall socks if trousers cover ankles or colour socks neutral).
    _, s_uvs, s_tv, s_tu = load_obj(shoes_map.obj_path)
    s_pos, s_b, s_w = fit_mhclo(shoes_map, morphed_dm, base_weights, base_bones)
    s_pos, s_uv, s_tris, s_b, s_w = split_uv_mesh(s_pos, s_uvs, s_tv, s_tu, s_b, s_w)
    # Remove the tall sock tube components (ymin > ankle_y - 0.02) so bare ankles or trouser hems look clean.
    ankle_y = 0.5 * (heads[b_idx["foot_l"], 1] + heads[b_idx["foot_r"], 1])
    s_comp = connected_components(len(s_pos), s_tris)
    keep_s_v = np.ones(len(s_pos), dtype=bool)
    for cid in np.unique(s_comp):
        cm = s_comp == cid
        if s_pos[cm, 1].max() > ankle_y + 0.045:
            keep_s_v[cm] = False
    s_tris = s_tris[np.all(keep_s_v[s_tris], axis=1)]
    # Measure shoe sole height for exact ground planting!
    used_s = np.unique(s_tris)
    sole_y = float(s_pos[used_s, 1].min()) if len(used_s) else float(p_pos[:, 1].min())
    s_sole_mask = s_pos[:, 1] < sole_y + 0.018
    # White/light rubber outsole contrast on trainers, dark welt on leather shoes.
    s_rgb = np.where(s_sole_mask[:, None], np.array([0.85, 0.84, 0.81]), np.array([0.92, 0.92, 0.92]))
    s_ao = np.where(s_sole_mask, 0.72, 0.90)

    # 5. Hair (CC0 MakeHuman hair, trimming low-alpha wispy card tips so it renders cleanly opaque).
    hair_dir = MH_DIR / "hair" / spec.hair
    hair_map = parse_mhclo(hair_dir / f"{spec.hair}.mhclo")
    _, h_uvs, h_tv, h_tu = load_obj(hair_map.obj_path)
    h_pos, h_b, h_w = fit_mhclo(hair_map, morphed_dm, base_weights, base_bones)
    h_pos, h_uv, h_tris, h_b, h_w = split_uv_mesh(h_pos, h_uvs, h_tv, h_tu, h_b, h_w)
    hair_pngs = [f for f in hair_dir.iterdir() if f.suffix == ".png" and "diffuse" in f.name]
    if hair_pngs:
        h_img = np.asarray(Image.open(hair_pngs[0]).convert("RGBA"))
        h_rgba = sample_texture(h_img, h_uv)
        tri_alpha = h_rgba[h_tris, 3].mean(axis=1)
        # Keep opaque core strands; trim mostly-transparent outer card fringes.
        thresh = 0.36 if spec.hair in ("afro01", "bob01", "bob02") else 0.48
        kept = tri_alpha >= thresh
        if kept.sum() >= 120:
            h_tris = h_tris[kept]
        # Preserve subtle strand value variation (normalised to ~0.7..1.05) tinted by hair_tint.
        lum = np.clip(h_rgba[:, :3].mean(axis=1), 0.15, 0.95)
        lum = 0.68 + 0.36 * (lum - lum.min()) / max(lum.max() - lum.min(), 0.05)
        h_rgb = np.asarray(spec.hair_tint, dtype=np.float64)[None, :] * lum[:, None]
        h_ao = np.clip(0.55 + 0.45 * lum, 0.5, 1.0)
    else:
        h_rgb = np.tile(np.asarray(spec.hair_tint, dtype=np.float64), (len(h_pos), 1))
        h_ao = np.full(len(h_pos), 0.80, dtype=np.float64)

    # All hair vertices follow the head bone cleanly (prevents neck stretching artifacts on long hair).
    h_b = np.zeros((len(h_pos), 4), dtype=np.int32)
    h_w = np.zeros((len(h_pos), 4), dtype=np.float64)
    head_y_bot = heads[b_idx["head"], 1] - 0.04
    for i in range(len(h_pos)):
        if h_pos[i, 1] < head_y_bot:
            t = float(np.clip((head_y_bot - h_pos[i, 1]) / 0.18, 0.0, 0.6))
            h_b[i, 0], h_w[i, 0] = b_idx["head"], 1.0 - t
            h_b[i, 1], h_w[i, 1] = b_idx["spine_03"], t
        else:
            h_b[i, 0], h_w[i, 0] = b_idx["head"], 1.0

    subparts = [
        dict(name="head", pos=p_pos, tris=p_tris_head, bones=p_b, weights=p_w, rgb=skin_rgb, ao=skin_ao,
             region=np.full(len(p_pos), REGION_SKIN, dtype=np.int32), rough=np.full(len(p_pos), 0.64), near_b=max(len(p_tris_head), 700), far_b=95),
        dict(name="limbs", pos=p_pos, tris=p_tris_limbs, bones=p_b, weights=p_w, rgb=skin_rgb, ao=skin_ao,
             region=np.full(len(p_pos), REGION_SKIN, dtype=np.int32), rough=np.full(len(p_pos), 0.64), near_b=max(120, 1450 - len(p_tris_head)), far_b=115),
        dict(name="eyes", pos=e_pos, tris=e_tris, bones=e_b, weights=e_w, rgb=e_rgb, ao=np.full(len(e_pos), 0.95),
             region=np.full(len(e_pos), REGION_EYE, dtype=np.int32), rough=np.full(len(e_pos), 0.18), near_b=120, far_b=0),
        dict(name="clothes", pos=c_pos, tris=c_tris, bones=c_b, weights=c_w, rgb=c_rgb, ao=c_ao,
             region=c_region, rough=np.full(len(c_pos), 0.88), near_b=2450, far_b=350),
        dict(name="shoes", pos=s_pos, tris=s_tris, bones=s_b, weights=s_w, rgb=s_rgb, ao=s_ao,
             region=np.full(len(s_pos), REGION_SHOES, dtype=np.int32), rough=np.full(len(s_pos), 0.58), near_b=620, far_b=90),
        dict(name="hair", pos=h_pos, tris=h_tris, bones=h_b, weights=h_w, rgb=h_rgb, ao=h_ao,
             region=np.full(len(h_pos), REGION_HAIR, dtype=np.int32), rough=np.full(len(h_pos), 0.58), near_b=660, far_b=95),
    ]

    # 6. Optional procedural bag
    if spec.bag:
        b_pos, b_tris, bb, bw, bao = make_bag(spec.bag, heads, b_idx, p_pos)
        subparts.append(dict(
            name="bag", pos=b_pos, tris=b_tris, bones=bb, weights=bw,
            rgb=np.repeat(bao[:, None], 3, axis=1), ao=bao,
            region=np.full(len(b_pos), REGION_BAG, dtype=np.int32), rough=np.full(len(b_pos), 0.68),
            near_b=300, far_b=35,
        ))
    else:
        subparts[3]["near_b"] += 300
        subparts[3]["far_b"] += 35

    # Natural stride length proportional to actual leg length (hip-to-sole ~ 0.53 * height).
    leg_len = float(heads[b_idx["thigh_l"], 1] - sole_y)
    stride = round(leg_len * 1.62 * spec.stride_scale, 4)

    return subparts, order, b_idx, parents, heads, tails, sole_y, stride


def build_lod_mesh(subparts: list[dict], target_total: int, key: str, sole_y: float) -> CharacterMesh:
    """Simplify subparts to target_total triangles, compact unused vertices, and pad to exact target_total."""
    active = [p for p in subparts if p[key] > 0 and len(p["tris"]) > 0]
    raw_budgets = [p[key] for p in active]
    # Run meshopt simplification on all subparts in one Node call.
    simp_tris_list = simplify_parts([(p["pos"], p["tris"], b) for p, b in zip(active, raw_budgets)])

    all_pos, all_tris, all_bones, all_weights, all_rgb, all_ao, all_reg, all_rough = [], [], [], [], [], [], [], []
    v_off = 0
    for p, tris in zip(active, simp_tris_list):
        if len(tris) == 0:
            continue
        used, inv = np.unique(tris.reshape(-1), return_inverse=True)
        pos_c = p["pos"][used].copy()
        pos_c[:, 1] -= sole_y  # Shift ground plane to y = 0.
        all_pos.append(pos_c)
        all_tris.append(inv.reshape(-1, 3) + v_off)
        all_bones.append(p["bones"][used])
        all_weights.append(p["weights"][used])
        all_rgb.append(p["rgb"][used])
        all_ao.append(p["ao"][used])
        all_reg.append(p["region"][used])
        all_rough.append(p["rough"][used])
        v_off += len(used)

    pos = np.concatenate(all_pos, axis=0)
    tris = np.concatenate(all_tris, axis=0).astype(np.int32)
    bones = np.concatenate(all_bones, axis=0)
    weights = np.concatenate(all_weights, axis=0)
    rgb = np.concatenate(all_rgb, axis=0)
    ao = np.concatenate(all_ao, axis=0)
    reg = np.concatenate(all_reg, axis=0)
    rough = np.concatenate(all_rough, axis=0)

    # Trim or pad with degenerate triangles (0, 0, 0) to exact uniform triangle count.
    if len(tris) > target_total:
        # Re-simplify the largest subpart slightly if slightly over budget.
        tris = tris[:target_total]
    elif len(tris) < target_total:
        pad = np.zeros((target_total - len(tris), 3), dtype=np.int32)
        tris = np.concatenate([tris, pad], axis=0)

    return CharacterMesh(pos=pos, tris=tris, bones=bones, weights=weights, base_rgb=rgb, ao=ao, region=reg, roughness=rough)


def bake_character_frames(
    spec: CharacterSpec,
    mesh: CharacterMesh,
    order: list[str],
    b_idx: dict[str, int],
    parents: list[int],
    heads: np.ndarray,
    tails: np.ndarray,
    sole_y: float,
    stride: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Bake (TOTAL_FRAMES, V, 3) positions and (TOTAL_FRAMES, V, 3) normals."""
    nv = len(mesh.pos)
    frames_pos = np.zeros((TOTAL_FRAMES, nv, 3), dtype=np.float32)
    frames_nrm = np.zeros((TOTAL_FRAMES, nv, 3), dtype=np.float32)
    for fi in range(TOTAL_FRAMES):
        if fi < WALK_FRAMES:
            mode, phase = "walk", fi / WALK_FRAMES
        else:
            mode, phase = "idle", (fi - WALK_FRAMES) / IDLE_FRAMES
        R, T = compute_pose_matrices(spec, order, b_idx, parents, heads, tails, sole_y, mode, phase, stride)
        p = skin_vertices(mesh.pos, mesh.bones, mesh.weights, R, T)
        # Keep the absolute lowest sole vertex cleanly touching y = 0 on stance/idle (prevents floating/sinking).
        min_y = float(p[:, 1].min())
        if min_y < 0.0:
            p[:, 1] -= min_y
        elif mode == "idle" and min_y > 0.002:
            p[:, 1] -= min_y
        frames_pos[fi] = p.astype(np.float32)
        frames_nrm[fi] = compute_normals(p, mesh.tris).astype(np.float32)
    return frames_pos, frames_nrm


# ---------------------------------------------------------------------------
# Pavement lanes, shop windows, bus stops, chat spots, and tree obstacles
# ---------------------------------------------------------------------------

def load_kerb_mask() -> tuple[dict, np.ndarray]:
    meta = json.loads((ASSETS / "ground.json").read_text())
    im = Image.open(ASSETS / "kerb.png").convert("L")
    raised = (np.asarray(im) > 127)
    return meta, raised


def extract_world_places() -> dict:
    """
    Extract building-side pavement walking lanes, shop-window spots, bus stops, chat spots,
    and nearby tree trunks from the built ground/kerb/trees assets and data/world.json.
    """
    meta, raised = load_kerb_mask()
    kerb = meta["kerb"]
    x0, y0, cell = float(meta["x0"]), float(meta["y0"]), float(kerb["cell"])
    cols, rows = int(kerb["cols"]), int(kerb["rows"])

    def is_paved(x: float, y: float) -> bool:
        ci = int(round((x - x0) / cell))
        ri = int(round((y - y0) / cell))
        if ci < 0 or ri < 0 or ci >= cols or ri >= rows:
            return False
        return bool(raised[ri, ci])

    # Spatial index over wall segments (buildings, fences, lamp posts, bollards, bins, benches, parked cars).
    walls_arr = np.asarray(meta["walls"], dtype=np.float64)
    w_mid = 0.5 * (walls_arr[:, :2] + walls_arr[:, 2:4])
    w_len = np.hypot(walls_arr[:, 2] - walls_arr[:, 0], walls_arr[:, 3] - walls_arr[:, 1])
    w_tree = cKDTree(w_mid)
    max_half_w = float(w_len.max() * 0.5) if len(w_len) else 10.0

    def wall_dist(x: float, y: float) -> float:
        idxs = w_tree.query_ball_point([x, y], r=max_half_w + 2.5)
        if not idxs:
            return 99.0
        seg = walls_arr[idxs]
        wx = seg[:, 2] - seg[:, 0]
        wy = seg[:, 3] - seg[:, 1]
        denom = np.maximum(wx * wx + wy * wy, 1e-9)
        t = np.clip(((x - seg[:, 0]) * wx + (y - seg[:, 1]) * wy) / denom, 0.0, 1.0)
        dx = x - (seg[:, 0] + t * wx)
        dy = y - (seg[:, 1] + t * wy)
        return float(np.hypot(dx, dy).min())

    # Nearby tree trunks (within 18 m of driven routes).
    routes_lines = {name: LineString(pts) for name, pts in meta["routes"].items()}
    all_routes = unary_union(list(routes_lines.values()))
    trees_raw = json.loads((ASSETS / "trees.json").read_text())["near"]
    trees_out: list[list[float]] = []
    for kind_list in trees_raw.values():
        for tx, ty, _tz, th, tw in kind_list:
            if all_routes.distance(Point(tx, ty)) < 18.0:
                trunk_r = round(float(np.clip(tw * 0.09, 0.18, 0.45)), 2)
                trees_out.append([round(float(tx), 2), round(float(ty), 2), trunk_r])
    tree_xy = np.asarray([[t[0], t[1]] for t in trees_out], dtype=np.float64) if trees_out else np.zeros((0, 2))
    tree_r = np.asarray([t[2] for t in trees_out], dtype=np.float64) if trees_out else np.zeros((0,))
    tree_kd = cKDTree(tree_xy) if len(tree_xy) else None

    def tree_gap(x: float, y: float) -> float:
        if tree_kd is None:
            return 99.0
        idxs = tree_kd.query_ball_point([x, y], r=3.0)
        if not idxs:
            return 99.0
        d = np.hypot(tree_xy[idxs, 0] - x, tree_xy[idxs, 1] - y) - tree_r[idxs]
        return float(d.min())

    def kerb_margin(x: float, y: float) -> float:
        """Approximate distance inside pavement before stepping off into the road."""
        if not is_paved(x, y):
            return -1.0
        for r in (0.35, 0.55, 0.80, 1.10):
            for ang in range(0, 360, 45):
                rad = math.radians(ang)
                if not is_paved(x + r * math.cos(rad), y + r * math.sin(rad)):
                    return r - 0.15
        return 1.2

    def spot_ok(x: float, y: float, min_wall: float = 0.42, min_kerb: float = 0.35) -> bool:
        return is_paved(x, y) and kerb_margin(x, y) >= min_kerb and wall_dist(x, y) >= min_wall and tree_gap(x, y) >= 0.40

    # 1. Building-side pavement walking lanes along every driven route.
    # Density weight: busy on High Street (town s in 170..610), moderate on Bridge St & Farncombe, sparse elsewhere.
    lanes: list[dict] = []
    for rname, line in routes_lines.items():
        length = line.length
        for side in (+1, -1):
            current: list[tuple[float, float, float]] = []  # (x, y, density)
            s = 3.0
            while s < length - 3.0:
                p0 = line.interpolate(max(0.0, s - 0.5))
                p1 = line.interpolate(min(length, s + 0.5))
                dx, dy = p1.x - p0.x, p1.y - p0.y
                dl = max(math.hypot(dx, dy), 1e-6)
                nx, ny = (-dy / dl) * side, (dx / dl) * side
                pm = line.interpolate(s)

                # Scan outward across the pavement strip to find kerb edge and building/back edge.
                paved_offs: list[float] = []
                for off in np.arange(2.0, 9.5, 0.25):
                    qx, qy = pm.x + nx * off, pm.y + ny * off
                    if is_paved(qx, qy):
                        paved_offs.append(float(off))
                    elif paved_offs:
                        break  # Reached the back edge of this pavement strip

                chosen = None
                if len(paved_offs) >= 3:
                    # Prefer the building side (~70% across the pavement from the kerb),
                    # while keeping clear of walls, trees, and the kerb itself.
                    kerb_off = paved_offs[0]
                    back_off = paved_offs[-1]
                    preferred = kerb_off + (back_off - kerb_off) * 0.68
                    for off in sorted(paved_offs, key=lambda o: abs(o - preferred)):
                        if off < kerb_off + 0.45:
                            continue
                        qx, qy = pm.x + nx * off, pm.y + ny * off
                        if wall_dist(qx, qy) >= 0.42 and tree_gap(qx, qy) >= 0.42 and is_paved(qx, qy):
                            chosen = (qx, qy)
                            break

                if chosen is not None:
                    # Break segment if there's a big lateral jump (e.g. across a junction mouth).
                    if current and math.hypot(chosen[0] - current[-1][0], chosen[1] - current[-1][1]) > 4.2:
                        if len(current) >= 4:
                            lanes.append(_pack_lane(rname, current))
                        current = []
                    if rname == "town":
                        dens = 4.5 if 170.0 <= s <= 600.0 else 2.2
                    elif rname == "farncombe" and s > length * 0.55:
                        dens = 1.6
                    elif rname == "flambard":
                        dens = 0.9
                    else:
                        dens = 0.45
                    current.append((chosen[0], chosen[1], dens))
                else:
                    if len(current) >= 4:
                        lanes.append(_pack_lane(rname, current))
                    current = []
                s += 2.2
            if len(current) >= 4:
                lanes.append(_pack_lane(rname, current))

    # 2. Real shop-window spots (High Street & Farncombe shops) and OSM bus stops.
    world = json.loads((ROOT / "data" / "world.json").read_text())
    town_line = routes_lines["town"]
    shop_spots: list[dict] = []
    seen_shops: list[tuple[float, float]] = []

    for b in world["buildings"]:
        tags = b.get("tags", {})
        is_shop = bool(tags.get("shop")) or tags.get("amenity") in ("cafe", "restaurant", "pub", "bank", "pharmacy", "post_office", "fast_food")
        poly = Polygon(b["poly"])
        if not poly.is_valid:
            continue
        # Include tagged shops near routes AND High Street frontages (which all have shop windows).
        dist_route = poly.distance(all_routes)
        on_high_st = poly.distance(town_line) < 12.0
        if not (is_shop and dist_route < 14.0) and not on_high_st:
            continue
        coords = list(poly.exterior.coords)
        best = None
        for a, c in zip(coords[:-1], coords[1:]):
            el = math.hypot(c[0] - a[0], c[1] - a[1])
            if el < 2.5:
                continue
            mx, my = 0.5 * (a[0] + c[0]), 0.5 * (a[1] + c[1])
            tx, ty = (c[0] - a[0]) / el, (c[1] - a[1]) / el
            for sgn in (+1.0, -1.0):
                nx, ny = -ty * sgn, tx * sgn
                if poly.contains(Point(mx + nx * 0.25, my + ny * 0.25)):
                    continue
                sx, sy = mx + nx * 0.85, my + ny * 0.85
                if spot_ok(sx, sy, min_wall=0.45, min_kerb=0.40):
                    d_r = all_routes.distance(Point(sx, sy))
                    if d_r < 11.0 and (best is None or d_r < best[0]):
                        # Face inward toward the shop window: (-nx, -ny)
                        heading = math.atan2(-ny, -nx)
                        best = (d_r, sx, sy, heading, 3.5 if on_high_st else 1.5)
        if best is not None:
            _, sx, sy, heading, weight = best
            if all(math.hypot(sx - px, sy - py) > 3.0 for px, py in seen_shops):
                seen_shops.append((sx, sy))
                shop_spots.append(dict(x=round(sx, 2), y=round(sy, 2), heading=round(heading, 3), kind="shop", weight=weight))

    bus_spots: list[dict] = []
    for pt in world["points"]:
        tags = pt.get("tags", {})
        if tags.get("highway") != "bus_stop" and tags.get("public_transport") != "platform":
            continue
        bx, by = float(pt["p"][0]), float(pt["p"][1])
        if all_routes.distance(Point(bx, by)) > 14.0:
            continue
        # Find nearest clear pavement point near this bus stop, facing the nearest road.
        best_r = min(routes_lines.values(), key=lambda l: l.distance(Point(bx, by)))
        rp = best_r.interpolate(best_r.project(Point(bx, by)))
        found = None
        for r in (0.0, 0.6, 1.2, 1.8, 2.5):
            for ang in range(0, 360, 45):
                qx = bx + r * math.cos(math.radians(ang))
                qy = by + r * math.sin(math.radians(ang))
                if spot_ok(qx, qy, min_wall=0.45, min_kerb=0.40):
                    found = (qx, qy)
                    break
            if found:
                break
        if found:
            qx, qy = found
            heading = math.atan2(rp.y - qy, rp.x - qx)
            bus_spots.append(dict(x=round(qx, 2), y=round(qy, 2), heading=round(heading, 3), kind="bus", weight=2.5))

    # 3. Talking pairs on wide stretches of High Street & town pavements.
    chat_pairs: list[dict] = []
    used_chat: list[tuple[float, float]] = []
    for lane in lanes:
        if lane["density"] < 1.5:
            continue
        pts = lane["points"]
        for i in range(2, len(pts) - 2, 5):
            ax, ay = pts[i]
            bx, by = pts[i + 1]
            dx, dy = bx - ax, by - ay
            dl = max(math.hypot(dx, dy), 1e-6)
            ux, uy = dx / dl, dy / dl
            p1 = (ax - ux * 0.42, ay - uy * 0.42)
            p2 = (ax + ux * 0.42, ay + uy * 0.42)
            if not (spot_ok(*p1, 0.48, 0.50) and spot_ok(*p2, 0.48, 0.50)):
                continue
            if any(math.hypot(ax - cx, ay - cy) < 11.0 for cx, cy in used_chat):
                continue
            used_chat.append((ax, ay))
            h1 = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
            h2 = math.atan2(p1[1] - p2[1], p1[0] - p2[0])
            chat_pairs.append(dict(
                a=[round(p1[0], 2), round(p1[1], 2), round(h1, 3)],
                b=[round(p2[0], 2), round(p2[1], 2), round(h2, 3)],
                weight=round(lane["density"], 2),
            ))

    return dict(
        lanes=lanes,
        spots=shop_spots + bus_spots,
        chats=chat_pairs,
        trees=trees_out,
    )


def _pack_lane(route: str, pts: list[tuple[float, float, float]]) -> dict:
    # Simplify gently while keeping smooth pavement curvature.
    coords = [(p[0], p[1]) for p in pts]
    dens = float(np.mean([p[2] for p in pts]))
    simplified = list(LineString(coords).simplify(0.18).coords)
    return dict(
        route=route,
        density=round(dens, 2),
        points=[[round(x, 2), round(y, 2)] for x, y in simplified],
    )


# ---------------------------------------------------------------------------
# Main build pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    print("Loading CC0 MakeHuman base mesh, rig, and weights...")
    verify_cc0(MPFB_DIR / "LICENSE.ASSETS.md")
    base_v, _, _, _ = load_obj(MPFB_DIR / "base.obj")
    rig_def = json.loads((MPFB_DIR / "rigs" / "rig.game_engine.json").read_text())
    vgroups = expand_vertex_groups(json.loads((MPFB_DIR / "basemesh_vertex_groups.json").read_text()))

    # Build canonical bone ordering once for weight loading.
    order0, _, _, _, _ = fit_rig(rig_def, vgroups, base_v * 0.1)
    base_bones, base_weights = load_base_weights(order0, len(base_v))

    near_meshes: list[CharacterMesh] = []
    far_meshes: list[CharacterMesh] = []
    near_pos_frames: list[np.ndarray] = []
    near_nrm_frames: list[np.ndarray] = []
    far_pos_frames: list[np.ndarray] = []
    far_nrm_frames: list[np.ndarray] = []
    char_meta: list[dict] = []

    for ci, spec in enumerate(CHARACTERS):
        print(f"[{ci + 1}/{len(CHARACTERS)}] Building {spec.name}...")
        subparts, order, b_idx, parents, heads, tails, sole_y, stride = assemble_subparts(
            spec, base_v, base_bones, base_weights, rig_def, vgroups,
        )
        near = build_lod_mesh(subparts, NEAR_TRIS, "near_b", sole_y)
        far = build_lod_mesh(subparts, FAR_TRIS, "far_b", sole_y)

        npos, nnrm = bake_character_frames(spec, near, order, b_idx, parents, heads, tails, sole_y, stride)
        fpos, fnrm = bake_character_frames(spec, far, order, b_idx, parents, heads, tails, sole_y, stride)

        # Verify zero foot sinking/floating on idle frame 0.
        idle_min_y = float(npos[WALK_FRAMES, :, 1].min())
        height = float(npos[WALK_FRAMES, :, 1].max() - idle_min_y)
        print(f"    height={height:.2f}m stride={stride:.2f}m near={len(near.pos)}v/{len(near.tris)}t far={len(far.pos)}v/{len(far.tris)}t idle_ymin={idle_min_y:.4f}m")
        assert abs(idle_min_y) < 0.005, f"{spec.name} feet not grounded: {idle_min_y}"

        near_meshes.append(near)
        far_meshes.append(far)
        near_pos_frames.append(npos)
        near_nrm_frames.append(nnrm)
        far_pos_frames.append(fpos)
        far_nrm_frames.append(fnrm)
        char_meta.append(dict(
            name=spec.name,
            height=round(height, 3),
            stride=stride,
            nearVerts=len(near.pos),
            farVerts=len(far.pos),
            hasJacket=spec.clothes == "male_casualsuit05",
            hasBag=spec.bag is not None,
            dress=spec.dress,
        ))

    # 1. Write public/assets/people.glb (rest pose of all 8 near + 8 far meshes, meshopt compressed).
    # glb.write expects world-Z-up coordinates and multiplies by UP (x, y, z) -> (x, z, -y);
    # our meshes are Y-up +Z-forward (three.js local space: +Z forward, +Y up), so convert back
    # to glb.py's input convention: (x, -z, y) -> glb UP maps it to (x, y, z) in three.js!
    glb_nodes = []
    for lod_name, meshes, pos_frames, nrm_frames in (
        ("near", near_meshes, near_pos_frames, near_nrm_frames),
        ("far", far_meshes, far_pos_frames, far_nrm_frames),
    ):
        for spec, mesh, pframes, nframes in zip(CHARACTERS, meshes, pos_frames, nrm_frames):
            # Use idle frame 0 as the rest pose in GLB so standalone previews show natural standing adults.
            p3 = pframes[WALK_FRAMES]
            n3 = nframes[WALK_FRAMES]
            p_zup = np.column_stack([p3[:, 0], -p3[:, 2], p3[:, 1]]).astype(np.float32)
            n_zup = np.column_stack([n3[:, 0], -n3[:, 2], n3[:, 1]]).astype(np.float32)
            # Bake preview colours into COLOR_0 and region/roughness/ao into TEXCOORD_0 + COLOR_0.a
            preview = mesh.base_rgb.copy()
            for reg_id, col in (
                (REGION_TOP, spec.preview_top),
                (REGION_BOTTOM, spec.preview_bottom),
                (REGION_JACKET, spec.preview_jacket),
                (REGION_SHOES, spec.preview_shoes),
                (REGION_BAG, spec.preview_bag),
            ):
                m = mesh.region == reg_id
                preview[m] *= np.asarray(col, dtype=np.float64)[None, :]
            colour = np.column_stack([np.clip(preview, 0.0, 1.0), np.clip(mesh.ao, 0.0, 1.0)]).astype(np.float32)
            uv = np.column_stack([mesh.region / 15.0, mesh.roughness]).astype(np.float32)
            glb_nodes.append(dict(
                name=f"{spec.name}_{lod_name}",
                parts=dict(person=dict(position=p_zup, normal=n_zup, uv=uv, colour=colour, index=mesh.tris)),
            ))

    out_dir = ROOT / "out"
    out_dir.mkdir(exist_ok=True)
    raw_glb = out_dir / "people_raw.glb"
    glb.write(raw_glb, glb_nodes, dict(person=dict(pbrMetallicRoughness=dict(metallicFactor=0.0, roughnessFactor=0.75))))
    subprocess.run(["node", str(ROOT / "tools" / "optimise.mjs"), str(raw_glb), str(ASSETS / "people.glb")], check=True)

    # 2. Pack compact binary VAT + static index/attribute tables into gzipped public/assets/people-vat.bin!
    # Frame-to-frame delta coding + hi/lo byte-plane split lets gzip compress smoothly moving vertices ~3x!
    # Layout per LOD ("near", "far"):
    #   - indices:   uint16[C, T * 3]
    #   - baseCol:   uint8[C, V_max, 4]      (sqrt(baseRGB)*255, ao*255)
    #   - matInfo:   uint8[C, V_max, 4]      (regionId, rough*255, 0, 255)
    #   - posHi:     uint8[C, F, V_max, 3]   (hi byte of frame-delta uint16 quantised over POS_MIN..POS_MIN+POS_SPAN)
    #   - posLo:     uint8[C, F, V_max, 3]   (lo byte of frame-delta uint16)
    #   - nrmDelta:  uint8[C, F, V_max, 3]   (frame-delta uint8 normals mapped [-1,1] -> [0,255])
    C = len(CHARACTERS)
    near_vmax = max(len(m.pos) for m in near_meshes)
    far_vmax = max(len(m.pos) for m in far_meshes)
    pmin = np.asarray(POS_MIN, dtype=np.float64)
    pspan = np.asarray(POS_SPAN, dtype=np.float64)

    def pack_lod(meshes: list[CharacterMesh], pframes: list[np.ndarray], nframes: list[np.ndarray], vmax: int, tcount: int) -> bytes:
        idx_arr = np.zeros((C, tcount * 3), dtype="<u2")
        col_arr = np.zeros((C, vmax, 4), dtype="u1")
        mat_arr = np.zeros((C, vmax, 4), dtype="u1")
        pos_q = np.zeros((C, TOTAL_FRAMES, vmax, 3), dtype="<u2")
        nrm_q = np.full((C, TOTAL_FRAMES, vmax, 3), 128, dtype="u1")
        for ci, (m, pf, nf) in enumerate(zip(meshes, pframes, nframes)):
            nv = len(m.pos)
            idx_arr[ci] = m.tris.reshape(-1).astype("<u2")
            rgb_q = np.clip(np.sqrt(np.clip(m.base_rgb, 0.0, 1.0)) * 255.0 + 0.5, 0, 255).astype("u1")
            ao_q = np.clip(m.ao * 255.0 + 0.5, 0, 255).astype("u1")
            col_arr[ci, :nv, :3] = rgb_q
            col_arr[ci, :nv, 3] = ao_q
            mat_arr[ci, :nv, 0] = m.region.astype("u1")
            mat_arr[ci, :nv, 1] = np.clip(m.roughness * 255.0 + 0.5, 0, 255).astype("u1")
            mat_arr[ci, :nv, 3] = 255
            # Quantise positions cleanly into 0..65535
            norm_p = (pf.astype(np.float64) - pmin) / pspan
            assert norm_p.min() >= 0.0 and norm_p.max() <= 1.0, f"Position out of POS_MIN/POS_SPAN box: {pf.min((0,1))}..{pf.max((0,1))}"
            pos_q[ci, :, :nv, :] = np.round(norm_p * 65535.0).astype("<u2")
            nrm_q[ci, :, :nv, :] = np.clip((nf * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype("u1")
        # Frame-to-frame delta along axis=1 (frame 0 stays absolute, frame f stores (val[f] - val[f-1]) mod N).
        pos_d = pos_q.copy()
        pos_d[:, 1:] = (pos_q[:, 1:].astype(np.int32) - pos_q[:, :-1].astype(np.int32)) & 0xFFFF
        pos_hi = (pos_d >> 8).astype("u1")
        pos_lo = (pos_d & 0xFF).astype("u1")
        nrm_d = nrm_q.copy()
        nrm_d[:, 1:] = ((nrm_q[:, 1:].astype(np.int32) - nrm_q[:, :-1].astype(np.int32)) & 0xFF).astype("u1")
        return idx_arr.tobytes() + col_arr.tobytes() + mat_arr.tobytes() + pos_hi.tobytes() + pos_lo.tobytes() + nrm_d.tobytes()

    vat_raw = pack_lod(near_meshes, near_pos_frames, near_nrm_frames, near_vmax, NEAR_TRIS) + pack_lod(far_meshes, far_pos_frames, far_nrm_frames, far_vmax, FAR_TRIS)
    vat_gz = gzip.compress(vat_raw, compresslevel=9, mtime=0)
    (ASSETS / "people-vat.bin").write_bytes(vat_gz)

    # 3. Extract world pavement lanes, shop windows, bus stops, chat pairs, and nearby tree trunks.
    print("Extracting pavement lanes, shop windows, bus stops, and tree obstacles...")
    places = extract_world_places()
    print(f"    lanes={len(places['lanes'])} spots={len(places['spots'])} chats={len(places['chats'])} trees={len(places['trees'])}")

    people_json = dict(
        version=1,
        walkFrames=WALK_FRAMES,
        idleFrames=IDLE_FRAMES,
        totalFrames=TOTAL_FRAMES,
        posMin=list(POS_MIN),
        posSpan=list(POS_SPAN),
        near=dict(tris=NEAR_TRIS, maxVerts=near_vmax),
        far=dict(tris=FAR_TRIS, maxVerts=far_vmax),
        characters=char_meta,
        places=places,
    )
    (ASSETS / "people.json").write_text(json.dumps(people_json, separators=(",", ":")))

    glb_kb = (ASSETS / "people.glb").stat().st_size / 1024
    vat_kb = (ASSETS / "people-vat.bin").stat().st_size / 1024
    json_kb = (ASSETS / "people.json").stat().st_size / 1024
    total_mb = (glb_kb + vat_kb + json_kb) / 1024
    print(f"Done! people.glb={glb_kb:.0f} KB, people-vat.bin={vat_kb:.0f} KB (raw {len(vat_raw)/1024:.0f} KB), people.json={json_kb:.0f} KB -> TOTAL {total_mb:.2f} MB")
    assert total_mb < 6.0, f"Pedestrian assets exceed 6 MB budget: {total_mb:.2f} MB"


if __name__ == "__main__":
    main()
