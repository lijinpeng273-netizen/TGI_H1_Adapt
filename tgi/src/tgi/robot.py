"""Robot-specific policy contract shared by training, export and simulation."""
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re

from fpm import h1_spec as h1
from .constants import BOOTSTRAP_FOOTHOLDS, G1_MJCF, ISAAC_JOINTS, UNITREE_G1, UNITREE_SCENE

@dataclass(frozen=True)
class RobotSpec:
    name: str
    joints: tuple
    feet: tuple
    footholds: tuple
    sole_x: tuple
    sole_y: tuple
    nominal_height: float
    mjcf: Path
    scene: Path
    waist: str

    @property
    def impact_n(self):
        if self.name == "h1":
            # Nominal single-support weight plus 30% dynamic allowance, rounded to 10 N.
            return 10.0 * round(1.30 * h1.load_parameters()["mass_kg"] * 9.81 / 10.0)
        return 450.0

    @property
    def sole_half(self):
        return h1.SOLE_HALF if self.name == "h1" else (0.093, 0.040)

    @property
    def n(self):
        return len(self.joints)

    @property
    def proprio(self):
        return 12 + 3 * self.n

    @property
    def system(self):
        return 12 + 2 * self.n

    def kinematics(self):
        import mujoco
        return h1.kinematics_model() if self.name == "h1" else mujoco.MjModel.from_xml_path(G1_MJCF)

    def control(self):
        if self.name == "h1":
            p = h1.load_parameters()
            data = {k: [p[k][j] for j in self.joints] for k in ("default_q", "kp", "kd", "effort_limit")}
            data.update(asset_version=h1.ASSET_VERSION, asset_sha256=h1.asset_hashes(), sole_offset=list(h1.SOLE_OFFSET))
        else:
            from .mdp.interface import DEFAULT_POSE
            g = json.loads((Path(__file__).parent / "deploy/g1_gains.json").read_text())
            if tuple(g["joint_names"]) != self.joints:
                raise ValueError("G1 gain order does not match the policy")
            data = {k: g[k] for k in ("kp", "kd", "effort_limit")}
            data["default_q"] = [next((v for pat,v in DEFAULT_POSE.items() if re.fullmatch(pat,j)), 0.) for j in self.joints]
        return dict(data, robot=self.name, joint_names=list(self.joints), action_scale=0.25, control_dt=0.02,
                    bootstrap_footholds=self.footholds, nominal_height=self.nominal_height)

@lru_cache(maxsize=None)
def get_robot(name):
    if name == "h1":
        assets = h1.asset_dir()
        return RobotSpec(name, h1.JOINT_NAMES, h1.FEET, h1.BOOTSTRAP, h1.SOLE_X, h1.SOLE_Y, h1.STANDING_HEIGHT,
                         assets / h1.MJCF_NAME, assets / h1.SCENE_NAME, "torso_joint")
    if name == "g1":
        return RobotSpec(name, tuple(ISAAC_JOINTS), ("left_ankle_roll_link", "right_ankle_roll_link"),
                         BOOTSTRAP_FOOTHOLDS, (-.1,.1,5), (-.04,.04,3), .75, Path(UNITREE_G1),
                         Path(UNITREE_SCENE), "waist_yaw_joint")
    raise ValueError(f"Unknown robot {name!r}")

def checkpoint_robot(ck):
    # Released G1 checkpoints predate robot metadata.
    meta = ck.get("control", {})
    name = ck.get("args", {}).get("robot", "g1")
    spec = get_robot(name)
    if meta.get("robot", name) != name or tuple(meta.get("joint_names", spec.joints)) != spec.joints:
        raise ValueError("Checkpoint robot or policy joint order is inconsistent")
    if name == "h1" and (not meta or meta.get("asset_sha256") != h1.asset_hashes()):
        raise ValueError("H1 checkpoint requires its original calibrated asset package")
    return spec
