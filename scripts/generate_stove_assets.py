"""Generate smooth procedural binary STL meshes for the SousArm101 dual-burner hotplate stove."""

from __future__ import annotations

import math
import pathlib
import struct

import numpy as np

OUT_DIR = pathlib.Path("assets/kitchen_station/meshes")


def write_binary_stl(path: pathlib.Path, triangles: np.ndarray, header_text: str = "sousarm101") -> None:
    """Write an (N, 3, 3) float32 triangle array to binary STL."""
    tris = np.asarray(triangles, dtype=np.float32)
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    normals = np.cross(v1 - v0, v2 - v0)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, np.where(lens > 1e-12, lens, 1.0))

    header = header_text.encode("ascii", errors="ignore")[:80].ljust(80, b"\x00")
    with open(path, "wb") as f:
        f.write(header)
        f.write(struct.pack("<I", len(tris)))
        for i in range(len(tris)):
            f.write(struct.pack("<12fH", *normals[i], *v0[i], *v1[i], *v2[i], 0))
    print(f"  wrote {path.name:28s} ({len(tris):5d} tris, {path.stat().st_size / 1024:6.1f} KB)")


def revolve_profile(profile_rz: list[tuple[float, float]], segments: int = 48) -> np.ndarray:
    """Revolve a closed (r, z) polyline around the +Z axis into outward-facing triangles."""
    n = len(profile_rz)
    tris: list[list[list[float]]] = []
    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    for i in range(segments):
        a0, a1 = angles[i], angles[(i + 1) % segments]
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)
        for j in range(n):
            r0, z0 = profile_rz[j]
            r1, z1 = profile_rz[(j + 1) % n]
            p00 = [r0 * c0, r0 * s0, z0]
            p10 = [r0 * c1, r0 * s1, z0]
            p11 = [r1 * c1, r1 * s1, z1]
            p01 = [r1 * c0, r1 * s0, z1]
            if r0 > 1e-6 or r1 > 1e-6:
                tris.append([p00, p10, p11])
                tris.append([p00, p11, p01])
    return np.asarray(tris, dtype=np.float32)


def rounded_box_mesh(sx: float, sy: float, sz: float, radius: float = 0.012, corner_segs: int = 6) -> np.ndarray:
    """Create a sleek rounded-corner rectangular chassis (centered in X/Y, Z in [0, sz])."""
    hx, hy = sx / 2.0, sy / 2.0
    r = min(radius, hx * 0.4, hy * 0.4)
    # Build 2D rounded-rectangle perimeter CCW
    corners = [
        (hx - r, hy - r, 0.0, math.pi / 2),
        (-hx + r, hy - r, math.pi / 2, math.pi),
        (-hx + r, -hy + r, math.pi, 3 * math.pi / 2),
        (hx - r, -hy + r, 3 * math.pi / 2, 2 * math.pi),
    ]
    ring_xy: list[tuple[float, float]] = []
    for cx, cy, a_start, a_end in corners:
        for k in range(corner_segs + 1):
            a = a_start + (a_end - a_start) * (k / corner_segs)
            ring_xy.append((cx + r * math.cos(a), cy + r * math.sin(a)))

    # Slight top chamfer bevel for realistic stamped enameled metal look
    chamfer = min(0.006, sz * 0.15)
    layers: list[tuple[float, float]] = [
        (0.0, 0.992),
        (chamfer * 0.6, 1.0),
        (sz - chamfer, 1.0),
        (sz, 0.965),
    ]
    # Scale XY inward slightly near top/bottom bevel
    layer_pts: list[list[tuple[float, float, float]]] = []
    for z, scale in layers:
        layer_pts.append([(x * scale, y * scale, z) for (x, y) in ring_xy])

    tris: list[list[list[float]]] = []
    m = len(ring_xy)
    for li in range(len(layer_pts) - 1):
        bot, top = layer_pts[li], layer_pts[li + 1]
        for i in range(m):
            ni = (i + 1) % m
            tris.append([list(bot[i]), list(bot[ni]), list(top[ni])])
            tris.append([list(bot[i]), list(top[ni]), list(top[i])])

    # Bottom cap (normal -Z)
    b_center = [0.0, 0.0, 0.0]
    bot0 = layer_pts[0]
    for i in range(m):
        ni = (i + 1) % m
        tris.append([b_center, list(bot0[ni]), list(bot0[i])])

    # Top cap (normal +Z)
    t_center = [0.0, 0.0, sz]
    topn = layer_pts[-1]
    for i in range(m):
        ni = (i + 1) % m
        tris.append([t_center, list(topn[i]), list(topn[ni])])

    return np.asarray(tris, dtype=np.float32)


def sweep_tube(centerline: np.ndarray, tube_radius: float, sides: int = 12, cap_ends: bool = True) -> np.ndarray:
    """Sweep a circular tube along a 3D polyline (N, 3)."""
    n = len(centerline)
    angles = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    rings: list[np.ndarray] = []

    up_ref = np.array([0.0, 0.0, 1.0])
    for i in range(n):
        if i == 0:
            tangent = centerline[1] - centerline[0]
        elif i == n - 1:
            tangent = centerline[-1] - centerline[-2]
        else:
            tangent = centerline[i + 1] - centerline[i - 1]
        tangent = tangent / (np.linalg.norm(tangent) + 1e-12)
        ref = up_ref if abs(np.dot(tangent, up_ref)) < 0.92 else np.array([1.0, 0.0, 0.0])
        binorm = np.cross(tangent, ref)
        binorm /= np.linalg.norm(binorm) + 1e-12
        norm = np.cross(binorm, tangent)
        ring = np.array([
            centerline[i] + tube_radius * (math.cos(a) * norm + math.sin(a) * binorm)
            for a in angles
        ])
        rings.append(ring)

    tris: list[list[list[float]]] = []
    for i in range(n - 1):
        r0, r1 = rings[i], rings[i + 1]
        for j in range(sides):
            nj = (j + 1) % sides
            tris.append([r0[j].tolist(), r1[j].tolist(), r1[nj].tolist()])
            tris.append([r0[j].tolist(), r1[nj].tolist(), r0[nj].tolist()])

    if cap_ends:
        c0 = centerline[0].tolist()
        for j in range(sides):
            nj = (j + 1) % sides
            tris.append([c0, rings[0][nj].tolist(), rings[0][j].tolist()])
        c1 = centerline[-1].tolist()
        for j in range(sides):
            nj = (j + 1) % sides
            tris.append([c1, rings[-1][j].tolist(), rings[-1][nj].tolist()])

    return np.asarray(tris, dtype=np.float32)


def make_spiral_coil() -> np.ndarray:
    """Iconic electric hotplate spiral heating coil (2.75 turns + inner center lead)."""
    pts: list[list[float]] = []
    turns = 2.75
    steps = 110
    r_min, r_max = 0.018, 0.064
    z_top = 0.0085
    for i in range(steps):
        t = i / (steps - 1)
        ang = 2.0 * math.pi * turns * t
        r = r_min + (r_max - r_min) * t
        pts.append([r * math.cos(ang), r * math.sin(ang), z_top])
    # Drop tail slightly into drip bowl
    pts.append([r_max + 0.004, pts[-1][1] * 0.85, 0.003])
    return sweep_tube(np.asarray(pts, dtype=np.float32), tube_radius=0.0042, sides=10, cap_ends=True)


def make_drip_bowl() -> np.ndarray:
    """Stainless steel chrome drip bowl sitting around each electric coil."""
    profile = [
        (0.018, 0.000),
        (0.064, 0.000),
        (0.075, 0.009),
        (0.081, 0.010),
        (0.082, 0.007),
        (0.073, 0.005),
        (0.063, 0.002),
        (0.018, 0.002),
    ]
    return revolve_profile(profile, segments=48)


def make_cooking_pot() -> np.ndarray:
    """Smooth hollow dark anodized saucepan (Ø148 mm outer, Ø138 mm inner, 84 mm tall)."""
    profile = [
        (0.002, 0.000),
        (0.069, 0.000),
        (0.074, 0.005),  # Rounded bottom bevel
        (0.075, 0.082),  # Smooth vertical outer wall
        (0.077, 0.084),  # Subtle flared pour rim
        (0.073, 0.085),
        (0.070, 0.082),
        (0.069, 0.009),  # Inner wall
        (0.064, 0.006),  # Inner bottom fillet
        (0.002, 0.006),
    ]
    return revolve_profile(profile, segments=56)


def make_stove_knob() -> np.ndarray:
    """Classic skirted rotary stove knob facing -X (axis along X, base at x=0, extends to x=-0.030)."""
    # Revolve around +Z first (z in [0, 0.030]), then rotate -90 deg about Y so +Z -> -X!
    profile = [
        (0.002, 0.000),
        (0.021, 0.000),   # Wide outer skirt collar
        (0.021, 0.006),
        (0.017, 0.010),   # Tapered neck
        (0.0155, 0.027),  # Grippable cylinder drum
        (0.0135, 0.030),  # Chamfered dial face
        (0.002, 0.030),
    ]
    base_tris = revolve_profile(profile, segments=36)

    # Rotate -90 deg around Y: (x, y, z) -> (-z, y, x) so dial protrudes toward -X (the SO-101!)
    rot = np.empty_like(base_tris)
    rot[:, :, 0] = -base_tris[:, :, 2]
    rot[:, :, 1] = base_tris[:, :, 1]
    rot[:, :, 2] = base_tris[:, :, 0]

    # Add central molded vertical grip rib / pointer bar (so gripper pinches cleanly and 0/90 deg is obvious!)
    # Box at x in [-0.034, -0.008], y in [-0.0055, +0.0055], z in [-0.0185, +0.0185]
    rib = box_tris(-0.034, -0.008, -0.0055, 0.0055, -0.0185, 0.0185)
    return np.concatenate([rot, rib], axis=0)


def box_tris(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> np.ndarray:
    v = [
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ]
    idx = [
        (0, 2, 1), (0, 3, 2),  # -Z
        (4, 5, 6), (4, 6, 7),  # +Z
        (0, 1, 5), (0, 5, 4),  # -Y
        (2, 3, 7), (2, 7, 6),  # +Y
        (0, 4, 7), (0, 7, 3),  # -X
        (1, 2, 6), (1, 6, 5),  # +X
    ]
    return np.asarray([[v[a], v[b], v[c]] for (a, b, c) in idx], dtype=np.float32)


def make_spoon_rest() -> np.ndarray:
    """Rounded oval ceramic spoon rest dish."""
    raw = rounded_box_mesh(0.145, 0.078, 0.012, radius=0.028, corner_segs=8)
    # Add slightly raised rim ridge feel by keeping low profile
    return raw


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Generating stove STL meshes into {OUT_DIR}:")
    write_binary_stl(OUT_DIR / "stove_chassis.stl", rounded_box_mesh(0.200, 0.400, 0.056, radius=0.018, corner_segs=6), "stove_chassis")
    write_binary_stl(OUT_DIR / "drip_bowl.stl", make_drip_bowl(), "drip_bowl")
    write_binary_stl(OUT_DIR / "burner_coil.stl", make_spiral_coil(), "burner_coil")
    write_binary_stl(OUT_DIR / "cooking_pot.stl", make_cooking_pot(), "cooking_pot")
    write_binary_stl(OUT_DIR / "stove_knob.stl", make_stove_knob(), "stove_knob")
    write_binary_stl(OUT_DIR / "spoon_rest.stl", make_spoon_rest(), "spoon_rest")
    print("Done!")


if __name__ == "__main__":
    main()
