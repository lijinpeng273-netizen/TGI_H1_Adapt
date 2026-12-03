"""Bind H1 after each G1-derived task has applied its training/play/validation overrides."""
import os

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from fpm import h1_spec as h1
from fpm.assets.h1 import h1_articulation
from fpm.tasks.locomotion.mdp import observations as obs
from ..g1.env_cfg import (FpmEnvCfg, FpmEnvCfg_PLAY, FpmLocomotionValidationEnvCfg,
                          FpmFootPredValidationEnvCfg, FpmCorridorValidationEnvCfg)

def ordered(names):
    return SceneEntityCfg("robot", joint_names=list(names), preserve_order=True)

def feet(sensor="robot"):
    return SceneEntityCfg(sensor, body_names=list(h1.FEET), preserve_order=True)

class _BindH1:
    def __post_init__(self):
        super().__post_init__()
        usd = h1.checked_newton_usd() if os.getenv("FPM_PHYSICS") == "newton" else h1.asset_dir() / h1.PHYSX_NAME
        self.scene.robot = h1_articulation(usd)
        self.actions.joint_pos.joint_names = list(h1.JOINT_NAMES)
        self.actions.joint_pos.preserve_order = True
        for group in (self.observations.policy, self.observations.critic, self.observations.system_state):
            group.base_lin_vel.func = obs.pelvis_lin_vel
            group.base_ang_vel.func = obs.pelvis_ang_vel
            for term in (group.joint_pos, group.joint_vel):
                term.params["asset_cfg"] = ordered(h1.JOINT_NAMES)
        for group in (self.observations.policy, self.observations.critic):
            if group.foothold_scan is not None:
                params = group.foothold_scan.params
                params["bootstrap_footholds"] = h1.BOOTSTRAP
                params.setdefault("fpm_kwargs", {})["aligned_sole_labels"] = True
        self.observations.system_contact.feet_contact.params.update(sensor_cfg=feet("contact_forces"), use_history=False)
        pose = self.observations.system_pose
        pose.base_pose_w.func = obs.base_pose_wxyz
        pose.feet_pose_w.func = obs.sole_pose_w
        pose.feet_pos_b.func = obs.sole_pos_b
        for term in (pose.feet_pose_w, pose.feet_pos_b):
            term.params.update(asset_cfg=feet(), offset=h1.SOLE_OFFSET)
        rewards = self.rewards
        rewards.upright_posture.params.update(asset_cfg=feet(), target_height=h1.STANDING_HEIGHT,
                                               sole_offset=h1.SOLE_OFFSET)
        rewards.joint_deviation_waist.params["asset_cfg"] = ordered(["torso_joint"])
        rewards.joint_deviation_arms.params["asset_cfg"] = ordered(h1.ARM_NAMES)
        rewards.undesired_contacts.params["sensor_cfg"] = SceneEntityCfg(
            "contact_forces", body_names="(?!(left_ankle_link|right_ankle_link)$).*")
        if self.events.actuator_pd_gains is not None:
            self.events.actuator_pd_gains.params["asset_cfg"] = ordered(h1.LEG_NAMES)
        if self.events.joint_friction is not None:
            self.events.joint_friction.params.update(asset_cfg=ordered(h1.JOINT_NAMES),
                friction_distribution_params=(0.9, 1.1), operation="scale")
        if os.getenv("FPM_H1_FIXED") == "1":
            self.curriculum.gravity_offset_level = None
            for key in ("physics_material","add_base_mass","base_com","default_joint_pos_offset","actuator_pd_gains",
                        "joint_friction","gravity_assist","constant_disturbance","push_robot"):
                setattr(self.events, key, None)

@configclass
class H1EnvCfg(_BindH1, FpmEnvCfg):
    pass

@configclass
class H1PlayCfg(_BindH1, FpmEnvCfg_PLAY):
    pass

@configclass
class H1LocomotionCfg(_BindH1, FpmLocomotionValidationEnvCfg):
    pass

@configclass
class H1FootPredCfg(_BindH1, FpmFootPredValidationEnvCfg):
    pass

@configclass
class H1CorridorCfg(_BindH1, FpmCorridorValidationEnvCfg):
    pass
