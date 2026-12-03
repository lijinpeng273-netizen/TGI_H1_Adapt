"""Articulation configured from the calibrated H1 USD and external PD gains."""
import os

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sim import UsdFileCfg
from isaaclab.sim.schemas.schemas_cfg import UsdPhysicsDriveCfg

from fpm import h1_spec as h1

def h1_articulation(usd_path):
    p = h1.load_parameters()
    spawn = UsdFileCfg(usd_path=str(usd_path), activate_contact_sensors=True)
    if os.environ.get("FPM_PHYSICS", "physx") != "newton":
        # The calibrated USD has passive joints. PhysX needs angular drives at spawn
        # time before the implicit actuator can send position targets.
        spawn.joint_drive_props_create_if_missing = True
        spawn.joint_drive_props = {
            f"/Joints/{joint}": [UsdPhysicsDriveCfg(
                drive_type="force", stiffness=p["kp"][joint], damping=p["kd"][joint],
                max_force=p["effort_limit"][joint],
            )] for joint in h1.JOINT_NAMES
        }
    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        articulation_root_prim_path="/pelvis",
        spawn=spawn,
        init_state=ArticulationCfg.InitialStateCfg(pos=(0., 0., h1.STANDING_HEIGHT), joint_pos=p["default_q"],
                                                   joint_vel={".*": 0.}),
        soft_joint_pos_limit_factor=0.9,
        actuators={"body": ImplicitActuatorCfg(
            joint_names_expr=list(h1.JOINT_NAMES), stiffness=p["kp"], damping=p["kd"],
            effort_limit_sim=p["effort_limit"], velocity_limit_sim=p["velocity_limit"],
            friction={j: v["frictionloss"] for j, v in p["passive"].items()},
            viscous_friction={j: v["damping"] for j, v in p["passive"].items()},
            armature={j: v["armature"] for j, v in p["passive"].items()},
        )},
    )
