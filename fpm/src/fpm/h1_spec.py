"""Common Unitree H1 policy order, physical assets and sole reference (metres, radians, SI)."""
import hashlib
import json
import os
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from xml.etree import ElementTree as ET

SIDES = ("left", "right")
LEG_NAMES = tuple(f"{s}_{j}_joint" for s in SIDES for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle"))
ARM_NAMES = tuple(f"{s}_{j}_joint" for s in SIDES for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow"))
JOINT_NAMES = LEG_NAMES + ("torso_joint",) + ARM_NAMES
FEET = tuple(f"{s}_ankle_link" for s in SIDES)
SOLE_OFFSET = (0.05, 0.0, -0.07)
SOLE_HALF = (0.150, 0.015)  # half-extents of the calibrated collision mesh, m
SOLE_X, SOLE_Y = (-0.144, 0.144, 5), (-0.012, 0.012, 3)
BOOTSTRAP = ((0.08947, 0.20286), (0.08947, -0.20286))
STANDING_HEIGHT = 0.98105
ASSET_VERSION = os.environ.get("TGI_H1_PROFILE", "h1_unitree_official_v1")
_PACKAGES = {
    "h1_unitree_official_v1": ("h1_unitree_official_v1", "h1_unitree_calibrated.xml", "h1_unitree_calibrated.usd", "scene_calibrated.xml"),
    "h1_data": ("h1_data/tgi", "robot.xml", "robot.usd", "scene.xml"),
}
if ASSET_VERSION not in _PACKAGES:
    raise ValueError(f"Unknown TGI_H1_PROFILE {ASSET_VERSION!r}. Choose from {tuple(_PACKAGES)}")
PACKAGE_DIR, MJCF_NAME, PHYSX_NAME, SCENE_NAME = _PACKAGES[ASSET_VERSION]

# PACE controller Kp, Kd; Unitree H1 URDF speed limits (rad/s).
DRIVE_BY_JOINT = {
    "hip_yaw": (200, 5, 23),
    "hip_roll": (200, 5, 23),
    "hip_pitch": (200, 5, 23),
    "knee": (300, 6, 14),
    "ankle": (40, 2, 9),
    "torso": (300, 6, 23),
    "shoulder_pitch": (100, 2, 9),
    "shoulder_roll": (100, 2, 9),
    "shoulder_yaw": (100, 2, 20),
    "elbow": (100, 2, 20),
}


def asset_dir():
    return Path(os.environ.get("TGI_H1_ASSET_DIR", Path(__file__).resolve().parents[3] / PACKAGE_DIR)).resolve()

def newton_usd():
    override = os.environ.get("TGI_H1_NEWTON_USD")
    if override:
        return Path(override).resolve()
    if ASSET_VERSION == "h1_data":
        return asset_dir() / "robot_newton.usdc"
    pkg = find_spec("tgi")
    root = Path(pkg.origin).parent if pkg is not None else Path(__file__).resolve().parents[3] / "tgi/src/tgi"
    return root / "assets/h1_calibrated_newton.usdc"

@lru_cache(maxsize=None)
def load_parameters():
    folder = asset_dir()
    xml = folder / MJCF_NAME
    tree = ET.parse(xml)
    names = tuple(j.attrib["name"] for j in tree.findall(".//worldbody//joint"))
    if len(names) != len(JOINT_NAMES) or set(names) != set(JOINT_NAMES):
        raise ValueError(f"Unexpected H1 MJCF joints in {xml}: {names}")
    home = list(map(float, tree.find("./keyframe/key[@name='home']").attrib["qpos"].split()))
    motors = tree.findall("./actuator/motor")
    limits = {a.attrib["joint"]: list(map(float, a.attrib["ctrlrange"].split())) for a in motors}
    passive = json.loads((folder / "joint_parameters.json").read_text())["parameters"]
    if len(home) != 7 + len(names) or len(motors) != len(names) or set(limits) != set(names) or set(passive) != set(names):
        raise ValueError("H1 home, passive parameters and motors must cover all 19 joints")
    if any(lo != -hi or hi <= 0 for lo, hi in limits.values()):
        raise ValueError("Expected symmetric positive H1 motor torque limits")
    drives = {name: DRIVE_BY_JOINT[name.removeprefix("left_").removeprefix("right_").removesuffix("_joint")]
              for name in JOINT_NAMES}
    return {
        "mass_kg": sum(float(i.attrib["mass"]) for i in tree.findall(".//worldbody//inertial")),
        "home_height": home[2],
        "default_q": dict(zip(names, home[7:])),
        "kp": {name: drive[0] for name, drive in drives.items()},
        "kd": {name: drive[1] for name, drive in drives.items()},
        "velocity_limit": {name: drive[2] for name, drive in drives.items()},
        "effort_limit": {name: limits[name][1] for name in JOINT_NAMES},
        "passive": passive,
    }

def mirror_layout():
    perm = [JOINT_NAMES.index(n.replace("left_", "right_") if n.startswith("left_") else n.replace("right_", "left_")) for n in JOINT_NAMES]
    signs = [-1.0 if "yaw" in n or "roll" in n or n == "torso_joint" else 1.0 for n in JOINT_NAMES]
    return perm, signs

def kinematics_model():
    import mujoco

    spec = mujoco.MjSpec.from_file(str(asset_dir() / MJCF_NAME))
    for side, ankle in zip(SIDES, FEET):
        spec.body(ankle).add_site(name=f"{side}_foot", pos=SOLE_OFFSET, size=[0.002, 0, 0])
    return spec.compile()

@lru_cache(maxsize=None)
def asset_hashes():
    folder = asset_dir()
    files = (MJCF_NAME, PHYSX_NAME, "joint_parameters.json")
    hashes = {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in files}
    if ASSET_VERSION == "h1_data":
        model = ET.parse(folder / MJCF_NAME)
        mesh_dir = folder / model.find("compiler").attrib["meshdir"]
        for mesh in model.findall("./asset/mesh"):
            name = mesh.attrib["file"]
            hashes[f"mesh/{name}"] = hashlib.sha256((mesh_dir / name).read_bytes()).hexdigest()
    return hashes


def checked_newton_usd():
    from pxr import Sdf

    path = newton_usd()
    layer = Sdf.Layer.FindOrOpen(str(path)) if path.is_file() else None
    expected = asset_hashes()
    if layer is None or dict(layer.customLayerData.get("tgi_h1_source", {})) != expected:
        raise ValueError(f"Missing or stale H1 Newton USD {path}. Run tgi/scripts/prepare_h1_newton_usd.py.")
    return path
