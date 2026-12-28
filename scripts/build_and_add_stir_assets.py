"""Generate procedural GLB + STL assets for an upright spoon holder and collared wooden spoon,
and add them as standalone twins to the live Cyberwave SousArm101 Kitchen environment.

Local asset coordinates follow MuJoCo / Cyberwave Z-up conventions:
- `spoon_holder`: base flush at z=0.000, height=0.095 m, outer_r=0.032 m, inner_r=0.025 m.
- `wooden_spoon`: bowl tip at z=0.000, collar center at z=0.170 m, handle tail at z=0.235 m.

Placed in Cyberwave world coordinates (countertop top surface z=0.040):
- `spoon_holder`: (0.020, -0.085, 0.040)  -- 8.8 cm clear of stove front face x=0.140
- `wooden_spoon`: (0.020, -0.085, 0.048)  -- collar center at z=0.218 m (wrist_roll=+90°!)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import struct
import time
import zipfile

import numpy as np
from dotenv import load_dotenv

OUT_DIR = pathlib.Path("assets/kitchen_station/stir")
MESH_DIR = OUT_DIR / "meshes"
ENV_UUID_DEFAULT = "143b12ac-5203-4c30-9abb-50c881c9d6a7"
HOLDER_XYZ = (0.020, -0.085, 0.040)
SPOON_XYZ = (0.020, -0.085, 0.049)
SPOON_COLLAR_Z_LOCAL = 0.170


def revolve_profile(profile_rz: list[tuple[float, float]], segments: int = 40) -> np.ndarray:
    """Revolve a closed (r, z) polyline around +Z into outward-facing triangles (N, 3, 3)."""
    n = len(profile_rz)
    tris: list[list[list[float]]] = []
    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    for i in range(segments):
        a0, a1 = float(angles[i]), float(angles[(i + 1) % segments])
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


def box_tris(cx: float, cy: float, cz: float, sx: float, sy: float, sz: float) -> np.ndarray:
    hx, hy, hz = sx / 2.0, sy / 2.0, sz / 2.0
    v = np.array([
        [cx - hx, cy - hy, cz - hz],
        [cx + hx, cy - hy, cz - hz],
        [cx + hx, cy + hy, cz - hz],
        [cx - hx, cy + hy, cz - hz],
        [cx - hx, cy - hy, cz + hz],
        [cx + hx, cy - hy, cz + hz],
        [cx + hx, cy + hy, cz + hz],
        [cx - hx, cy + hy, cz + hz],
    ], dtype=np.float32)
    faces = [
        (0, 2, 1), (0, 3, 2),
        (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4),
        (2, 3, 7), (2, 7, 6),
        (0, 4, 7), (0, 7, 3),
        (1, 2, 6), (1, 6, 5),
    ]
    return np.asarray([[v[a], v[b], v[c]] for a, b, c in faces], dtype=np.float32)


def ellipsoid_tris(cx: float, cy: float, cz: float, rx: float, ry: float, rz: float, stacks: int = 14, slices: int = 24) -> np.ndarray:
    tris: list[list[list[float]]] = []
    for i in range(stacks):
        p0 = -math.pi / 2 + math.pi * (i / stacks)
        p1 = -math.pi / 2 + math.pi * ((i + 1) / stacks)
        for j in range(slices):
            t0 = 2.0 * math.pi * (j / slices)
            t1 = 2.0 * math.pi * ((j + 1) / slices)

            def _pt(p: float, t: float) -> list[float]:
                return [
                    cx + rx * math.cos(p) * math.cos(t),
                    cy + ry * math.cos(p) * math.sin(t),
                    cz + rz * math.sin(p),
                ]

            a, b, c, d = _pt(p0, t0), _pt(p0, t1), _pt(p1, t1), _pt(p1, t0)
            tris.append([a, b, c])
            tris.append([a, c, d])
    return np.asarray(tris, dtype=np.float32)


def write_binary_stl(path: pathlib.Path, triangles: np.ndarray, header_text: str = "sousarm101_stir") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def write_glb_multi_part(
    path: pathlib.Path,
    parts: list[tuple[str, np.ndarray, tuple[float, float, float, float], float, float]],
    z_up_to_gltf_y_up: bool = True,
) -> None:
    """Write a minimal valid GLB 2.0 with separate PBR-colored primitives (zero deps).

    Each part is (name, triangles_z_up (N,3,3), baseColorRGBA, metallic, roughness).
    Converts MuJoCo Z-up (x,y,z) -> glTF Y-up (x,z,-y) when `z_up_to_gltf_y_up=True`
    (inverse of standard -90° X import used by Three.js/Cyberwave viewers).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    bin_chunks = bytearray()
    buffer_views: list[dict] = []
    accessors: list[dict] = []
    materials: list[dict] = []
    meshes: list[dict] = []
    nodes: list[dict] = []

    def _pad4(b: bytearray) -> None:
        while len(b) % 4 != 0:
            b.append(0)

    def _append_array(arr: np.ndarray, target: int, comp_type: int, acc_type: str, include_minmax: bool = False) -> int:
        _pad4(bin_chunks)
        offset = len(bin_chunks)
        raw = arr.tobytes()
        bin_chunks.extend(raw)
        bv_idx = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(raw), "target": target})
        acc = {
            "bufferView": bv_idx,
            "componentType": comp_type,
            "count": int(arr.shape[0]),
            "type": acc_type,
        }
        if include_minmax:
            acc["min"] = [float(x) for x in arr.min(axis=0)]
            acc["max"] = [float(x) for x in arr.max(axis=0)]
        acc_idx = len(accessors)
        accessors.append(acc)
        return acc_idx

    for idx, (name, tris_z, rgba, metallic, roughness) in enumerate(parts):
        t = np.asarray(tris_z, dtype=np.float32).copy()
        if z_up_to_gltf_y_up:
            # Rotate -90° around X: (x, y, z) -> (x, z, -y) (right-handed, preserves winding!)
            t_out = np.stack([t[:, :, 0], t[:, :, 2], -t[:, :, 1]], axis=-1)
        else:
            t_out = t
        v0, v1, v2 = t_out[:, 0], t_out[:, 1], t_out[:, 2]
        face_n = np.cross(v1 - v0, v2 - v0)
        lens = np.linalg.norm(face_n, axis=1, keepdims=True)
        face_n = np.divide(face_n, np.where(lens > 1e-12, lens, 1.0)).astype(np.float32)

        pos_flat = t_out.reshape(-1, 3).astype(np.float32)
        nrm_flat = np.repeat(face_n, 3, axis=0).astype(np.float32)

        pos_acc = _append_array(pos_flat, 34962, 5126, "VEC3", include_minmax=True)
        nrm_acc = _append_array(nrm_flat, 34962, 5126, "VEC3", include_minmax=False)

        materials.append({
            "name": f"{name}_mat",
            "pbrMetallicRoughness": {
                "baseColorFactor": [float(c) for c in rgba],
                "metallicFactor": float(metallic),
                "roughnessFactor": float(roughness),
            },
        })
        meshes.append({
            "name": name,
            "primitives": [{
                "attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc},
                "material": idx,
                "mode": 4,
            }],
        })
        nodes.append({"name": name, "mesh": idx})

    _pad4(bin_chunks)
    gltf = {
        "asset": {"version": "2.0", "generator": "sousarm101_procedural_glb"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_chunks)}],
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_chunks)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total_len))
        f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        f.write(struct.pack("<II", len(bin_chunks), 0x004E4942))
        f.write(bin_chunks)


def build_spoon_holder_tris() -> np.ndarray:
    """Hollow ceramic utensil crock: outer_r=0.032 m, inner_r=0.025 m, height=0.095 m, floor=0.008 m."""
    profile = [
        (0.0, 0.000),
        (0.028, 0.000),
        (0.032, 0.005),
        (0.032, 0.088),
        (0.034, 0.093),
        (0.030, 0.096),
        (0.025, 0.093),
        (0.025, 0.010),
        (0.022, 0.008),
        (0.0, 0.008),
    ]
    return revolve_profile(profile, segments=40)


def build_wooden_spoon_parts() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (bowl_tris, shaft_tris, collar_tris) for a 24 cm collared wooden spoon.

    Local frame: bottom tip at z=0.000, grip collar centered at z=0.170 m, tail tip at z=0.238 m.
    """
    bowl = ellipsoid_tris(0.0, 0.0, 0.028, 0.022, 0.007, 0.028, stacks=14, slices=24)
    shaft_profile = [
        (0.0, 0.044),
        (0.0055, 0.046),
        (0.0062, 0.145),
        (0.0070, 0.230),
        (0.0045, 0.238),
        (0.0, 0.238),
    ]
    shaft = revolve_profile(shaft_profile, segments=24)
    # Dark charcoal flat grip collar (easier for asymmetric SO-101 jaws to pinch without rolling!)
    # Y thickness 0.0155 m clears the tapered wooden shaft (r≈0.0064 m at z=0.170) to prevent z-fighting.
    collar = box_tris(0.0, 0.0, SPOON_COLLAR_Z_LOCAL, 0.019, 0.0155, 0.042)
    return bowl, shaft, collar


def build_spoon_holder_urdf() -> str:
    """Return Z-up URDF XML for the hollow ceramic spoon holder with 8-wall box collisions."""
    walls: list[str] = []
    r = 0.02850
    for i in range(8):
        theta = i * (math.pi / 4.0)
        x = r * math.cos(theta)
        y = r * math.sin(theta)
        walls.append(
            f'    <collision>\n'
            f'      <origin xyz="{x:.5f} {y:.5f} 0.05200" rpy="0 0 {theta:.5f}"/>\n'
            f'      <geometry><box size="0.00700 0.02432 0.08800"/></geometry>\n'
            f'    </collision>'
        )
    walls_xml = "\n".join(walls)
    return f"""<?xml version="1.0"?>
<robot name="sousarm_spoon_holder">
  <material name="mat_ceramic">
    <color rgba="0.86 0.80 0.72 1.0"/>
  </material>
  <link name="base_link">
    <inertial>
      <origin xyz="0 0 0.038" rpy="0 0 0"/>
      <mass value="0.356"/>
      <inertia ixx="0.00038" ixy="0" ixz="0" iyy="0.00038" iyz="0" izz="0.00024"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="../meshes/spoon_holder.stl"/></geometry>
      <material name="mat_ceramic"/>
    </visual>
    <collision>
      <origin xyz="0 0 0.00400" rpy="0 0 0"/>
      <geometry><cylinder radius="0.03000" length="0.00800"/></geometry>
    </collision>
{walls_xml}
  </link>
</robot>
"""


def build_wooden_spoon_urdf() -> str:
    """Return Z-up URDF XML for the collared wooden spoon with primitive grasp colliders."""
    return """<?xml version="1.0"?>
<robot name="sousarm_wooden_spoon">
  <material name="mat_wood_bowl">
    <color rgba="0.72 0.45 0.22 1.0"/>
  </material>
  <material name="mat_wood_shaft">
    <color rgba="0.74 0.47 0.23 1.0"/>
  </material>
  <material name="mat_collar">
    <color rgba="0.16 0.18 0.22 1.0"/>
  </material>
  <link name="base_link">
    <inertial>
      <origin xyz="0 0 0.115" rpy="0 0 0"/>
      <mass value="0.038"/>
      <inertia ixx="0.00018" ixy="0" ixz="0" iyy="0.00018" iyz="0" izz="0.00001"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="../meshes/spoon_bowl.stl"/></geometry>
      <material name="mat_wood_bowl"/>
    </visual>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="../meshes/spoon_shaft.stl"/></geometry>
      <material name="mat_wood_shaft"/>
    </visual>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="../meshes/spoon_collar.stl"/></geometry>
      <material name="mat_collar"/>
    </visual>
    <collision>
      <origin xyz="0 0 0.028" rpy="0 0 0"/>
      <geometry><box size="0.040 0.012 0.052"/></geometry>
    </collision>
    <collision>
      <origin xyz="0 0 0.140" rpy="0 0 0"/>
      <geometry><cylinder radius="0.0058" length="0.184"/></geometry>
    </collision>
    <collision>
      <origin xyz="0 0 0.170" rpy="0 0 0"/>
      <geometry><box size="0.018 0.011 0.056"/></geometry>
    </collision>
    <collision>
      <origin xyz="0 0 0.201" rpy="0 0 0"/>
      <geometry><box size="0.024 0.019 0.006"/></geometry>
    </collision>
    <collision>
      <origin xyz="0 0 0.139" rpy="0 0 0"/>
      <geometry><box size="0.024 0.019 0.006"/></geometry>
    </collision>
  </link>
</robot>
"""


def generate_local_files() -> dict[str, pathlib.Path]:
    holder_tris = build_spoon_holder_tris()
    bowl, shaft, collar = build_wooden_spoon_parts()
    spoon_all = np.concatenate([bowl, shaft, collar], axis=0)

    # Keep combined STLs at OUT_DIR root so local MuJoCo sousarm_stir_scene.xml & tests stay intact.
    holder_stl = OUT_DIR / "spoon_holder.stl"
    spoon_stl = OUT_DIR / "wooden_spoon.stl"
    write_binary_stl(holder_stl, holder_tris, "sousarm101_spoon_holder")
    write_binary_stl(spoon_stl, spoon_all, "sousarm101_wooden_spoon")

    # Separate part STLs for Z-up URDF + STL packages (matches hotplate_stove_v3 and so101).
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    m_holder = MESH_DIR / "spoon_holder.stl"
    m_bowl = MESH_DIR / "spoon_bowl.stl"
    m_shaft = MESH_DIR / "spoon_shaft.stl"
    m_collar = MESH_DIR / "spoon_collar.stl"
    write_binary_stl(m_holder, holder_tris, "sousarm101_spoon_holder")
    write_binary_stl(m_bowl, bowl, "sousarm101_spoon_bowl")
    write_binary_stl(m_shaft, shaft, "sousarm101_spoon_shaft")
    write_binary_stl(m_collar, collar, "sousarm101_spoon_collar")

    urdf_dir = OUT_DIR / "urdf"
    urdf_dir.mkdir(parents=True, exist_ok=True)
    holder_urdf = urdf_dir / "spoon_holder.urdf"
    spoon_urdf = urdf_dir / "wooden_spoon.urdf"
    holder_urdf.write_text(build_spoon_holder_urdf(), encoding="utf-8")
    spoon_urdf.write_text(build_wooden_spoon_urdf(), encoding="utf-8")

    holder_zip = OUT_DIR / "spoon_holder_urdf.zip"
    with zipfile.ZipFile(holder_zip, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.write(holder_urdf, "urdf/spoon_holder.urdf")
        z.write(m_holder, "meshes/spoon_holder.stl")

    spoon_zip = OUT_DIR / "wooden_spoon_urdf.zip"
    with zipfile.ZipFile(spoon_zip, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.write(spoon_urdf, "urdf/wooden_spoon.urdf")
        z.write(m_bowl, "meshes/spoon_bowl.stl")
        z.write(m_shaft, "meshes/spoon_shaft.stl")
        z.write(m_collar, "meshes/spoon_collar.stl")

    return {
        "holder_stl": holder_stl,
        "spoon_stl": spoon_stl,
        "holder_urdf": holder_urdf,
        "spoon_urdf": spoon_urdf,
        "holder_zip": holder_zip,
        "spoon_zip": spoon_zip,
    }


def upload_and_spawn(files: dict[str, pathlib.Path], env_id: str) -> dict:
    load_dotenv(".env")
    from cyberwave import Cyberwave
    from cyberwave.rest.models.asset_create_schema import AssetCreateSchema
    from cyberwave.rest.models.asset_update_schema import AssetUpdateSchema
    from cyberwave.rest.models.urdf_project_create_schema import URDFProjectCreateSchema

    cw = Cyberwave()
    manifest_path = OUT_DIR / "cyberwave_stir_twins.json"
    prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    existing_twins = cw.twins.list(environment_id=env_id)
    by_name = {getattr(t, "name", ""): t for t in existing_twins}

    def _ensure_urdf_asset(asset_name: str, desc: str, main_urdf_path: str, zip_path: pathlib.Path, fixed_base: bool):
        found = None
        for a in cw.assets.list():
            if getattr(a, "name", "") == asset_name:
                found = a
                break
        if found is None:
            found = cw.api.src_app_api_assets_create_asset(
                AssetCreateSchema(
                    name=asset_name,
                    description=desc,
                    visibility="private",
                    fixed_base=fixed_base,
                    supported_simulation_backends=["playground", "mujoco"],
                )
            )
            print(f"Created URDF asset {asset_name}: {found.uuid}")
        else:
            print(f"Reusing URDF asset {asset_name}: {found.uuid}")

        projs = cw.api.src_app_api_urdf_list_urdf_projects(asset_uuid=str(found.uuid))
        if projs:
            proj = projs[0]
            print(f"Reusing URDF project {proj.uuid} for {asset_name}")
        else:
            proj = cw.api.src_app_api_urdf_create_urdf_project(
                URDFProjectCreateSchema(asset_uuid=str(found.uuid), main_file_path=main_urdf_path)
            )
            print(f"Created URDF project {proj.uuid} for {asset_name}")

        cw.api.src_app_api_urdf_upload_zip_file(
            str(proj.uuid),
            file=(zip_path.name, zip_path.read_bytes()),
        )
        print(f"Uploaded URDF zip {zip_path.name} -> project {proj.uuid}")

        # Do NOT call rebuild_asset_universal_schema(sync=True) (returns 500 on fresh URDF uploads).
        # Poll until urdf_file is populated and confirm glb_file is None.
        asset_refreshed = cw.assets.get(str(found.uuid))
        for _ in range(15):
            if getattr(asset_refreshed, "urdf_file", None):
                break
            time.sleep(1.5)
            asset_refreshed = cw.assets.get(str(found.uuid))
        cw.api.src_app_api_assets_update_asset(
            str(found.uuid),
            AssetUpdateSchema(
                fixed_base=fixed_base,
                supported_simulation_backends=["playground", "mujoco"],
            ),
        )
        asset_refreshed = cw.assets.get(str(found.uuid))
        print(
            f"Asset ready {asset_name}: uuid={asset_refreshed.uuid} "
            f"urdf_file={bool(getattr(asset_refreshed, 'urdf_file', None))} "
            f"glb_file={getattr(asset_refreshed, 'glb_file', None)} "
            f"backends={getattr(asset_refreshed, 'supported_simulation_backends', None)}"
        )
        return asset_refreshed, proj

    holder_asset, holder_proj = _ensure_urdf_asset(
        "sousarm_spoon_holder_urdf",
        "Hollow ceramic utensil crock (Z-up URDF with 8-wall box collisions) for SousArm101.",
        "urdf/spoon_holder.urdf",
        files["holder_zip"],
        fixed_base=True,
    )
    spoon_asset, spoon_proj = _ensure_urdf_asset(
        "sousarm_wooden_spoon_urdf",
        "24 cm collared wooden stirring spoon (Z-up URDF, 38g, primitive grasp colliders) for SousArm101.",
        "urdf/wooden_spoon.urdf",
        files["spoon_zip"],
        fixed_base=False,
    )

    def _replace_with_urdf_twin(name: str, asset_uuid: str, xyz: tuple[float, float, float], fixed_base: bool):
        old_t = by_name.get(name)
        if old_t is not None and str(getattr(old_t, "asset_uuid", "")) == asset_uuid:
            t = cw.twins.update(
                str(old_t.uuid),
                position_x=xyz[0],
                position_y=xyz[1],
                position_z=xyz[2],
                rotation_w=1.0,
                rotation_x=0.0,
                rotation_y=0.0,
                rotation_z=0.0,
                fixed_base=fixed_base,
                supported_simulation_backends=["playground", "mujoco"],
            )
            print(f"Updated existing URDF twin {name}: {t.uuid}")
            return t

        tmp_name = f"{name}_urdf_tmp"
        t = cw.twins.create(
            asset_id=asset_uuid,
            environment_id=env_id,
            name=tmp_name,
            position_x=xyz[0],
            position_y=xyz[1],
            position_z=xyz[2],
            rotation_w=1.0,
            rotation_x=0.0,
            rotation_y=0.0,
            rotation_z=0.0,
            fixed_base=fixed_base,
        )
        t = cw.twins.update(
            str(t.uuid),
            supported_simulation_backends=["playground", "mujoco"],
            fixed_base=fixed_base,
        )
        if old_t is not None:
            cw.twins.delete(str(old_t.uuid))
            print(f"Deleted old twin {name}: {old_t.uuid}")
        t = cw.twins.update(str(t.uuid), name=name)
        print(f"Replaced twin {name}: {t.uuid} at {xyz} rot=(1,0,0,0) fixed_base={t.fixed_base} glb={t.glb_file}")
        return t

    ht = _replace_with_urdf_twin("spoon_holder", str(holder_asset.uuid), HOLDER_XYZ, fixed_base=True)
    st = _replace_with_urdf_twin("wooden_spoon", str(spoon_asset.uuid), SPOON_XYZ, fixed_base=False)
    out = {
        "environment_id": env_id,
        "hotplate_stove_asset_uuid": prev_manifest.get("hotplate_stove_asset_uuid", "4ae6375d-c363-4dc4-95e6-55e3bce58973"),
        "hotplate_stove_twin_uuid": prev_manifest.get("hotplate_stove_twin_uuid", "8007f249-195a-409d-96dc-a228f007ce7f"),
        "spoon_holder_asset_uuid": str(holder_asset.uuid),
        "spoon_holder_urdf_project_uuid": str(holder_proj.uuid),
        "spoon_holder_twin_uuid": str(ht.uuid),
        "spoon_holder_xyz": list(HOLDER_XYZ),
        "wooden_spoon_asset_uuid": str(spoon_asset.uuid),
        "wooden_spoon_urdf_project_uuid": str(spoon_proj.uuid),
        "wooden_spoon_twin_uuid": str(st.uuid),
        "wooden_spoon_xyz": list(SPOON_XYZ),
    }
    manifest_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="Only generate GLB/STL locally.")
    ap.add_argument("--env-id", default=os.getenv("CYBERWAVE_ENV_ID") or ENV_UUID_DEFAULT)
    args = ap.parse_args()

    files = generate_local_files()
    for k, p in files.items():
        print(f"Generated {k}: {p} ({p.stat().st_size / 1024:.1f} KB)")
    if args.dry_run:
        return
    res = upload_and_spawn(files, args.env_id)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
