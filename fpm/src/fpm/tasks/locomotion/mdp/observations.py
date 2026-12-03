# 构造 FPM 环境的落脚点观测。预测器决定左右脚各看哪里，策略接收每个落点的坐标及周围的局部地形高度。

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor, RayCaster

from fpm.foot_pred import FootPredictionSupervisor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv


# 缓存调度器、已加载的模型和各并行环境的观测漂移。
class _FootholdState:
    supervisor: FootPredictionSupervisor | None = None
    model: torch.jit.ScriptModule | None = None
    model_path: str | None = None
    model_mtime: float = 0.0
    xy_drift: torch.Tensor | None = None
    z_drift: torch.Tensor | None = None


_STATE = _FootholdState()


# 在给定范围内为每个元素独立采样均匀噪声。
def _sample_uniform(shape, value_range, device) -> torch.Tensor:
    return torch.rand(shape, device=device) * (value_range[1] - value_range[0]) + value_range[0]


# 模型路径或修改时间变化时，重新加载 TorchScript 权重供后续观测使用。
def _reload_model(env: ManagerBasedEnv, cache):
    path = cache.supervisor.model_path
    if not path or not os.path.exists(path):
        return
    mtime = os.path.getmtime(path)
    if cache.model is None or path != cache.model_path or mtime > cache.model_mtime:
        print(f"[FPM] loading {path}")
        cache.model = torch.jit.load(path, map_location=env.device).eval()
        cache.model_path = path
        cache.model_mtime = mtime


# 从缓存的系统状态预测两只脚的平面落点，预热时则使用预设的左右脚点。
def _predict_footholds(env: ManagerBasedEnv, use_model: bool, bootstrap_footholds, cache) -> torch.Tensor:
    if use_model:
        manager = getattr(env, "observation_manager", None)
        cached = getattr(manager, "_obs_buffer", None)
        if cache.supervisor.aligned_sole_labels and manager is not None:
            state = manager.compute_group("system_state")
        elif cached is not None and "system_state" in cached:
            state = cached["system_state"]
        else:
            state = torch.zeros(env.num_envs, 12 + 2 * env.scene["robot"].num_joints, device=env.device)
        with torch.inference_mode():
            return cache.model(state).view(env.num_envs, 2, 2)
    return torch.tensor(bootstrap_footholds, device=env.device).expand(env.num_envs, 2, 2)


# 将基座坐标系中的两个落点投到传感器网格，分别截取局部高度并与落点坐标拼接为策略观测。
def foothold_scan(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    scan_resolution: float = 0.05,
    scan_size: tuple[float, float] = (1.6, 1.0),
    patch_size: int = 7,
    xy_drift_range: tuple[float, float] = (0.0, 0.0),
    z_drift_range: tuple[float, float] = (0.0, 0.0),
    bootstrap_footholds: tuple = ((0.0, 0.1), (0.0, -0.1)),
    train_fpm: bool = True,
    force_model: bool = False,
    fpm_kwargs: dict | None = None,
    fixed_footholds: bool = False,
    checkpoint_fpm: str | None = None,
) -> torch.Tensor:
    global _STATE
    cache = getattr(env, "_fpm_foothold_state", None)
    if cache is None:
        cache = env._fpm_foothold_state = _FootholdState()
    _STATE = cache  # compatibility for the single-environment evaluation scripts
    if cache.supervisor is None:
        cache.supervisor = FootPredictionSupervisor(env, train=train_fpm, **(fpm_kwargs or {}))
    if checkpoint_fpm is not None and not train_fpm:
        cache.supervisor.model_path = checkpoint_fpm
    cache.supervisor.pre_step(env)
    if not fixed_footholds:
        _reload_model(env, cache)

    use_model = not fixed_footholds and cache.model is not None and (force_model or not cache.supervisor.use_bootstrap_footholds())
    preds_b = _predict_footholds(env, use_model, bootstrap_footholds, cache)

    num_envs, device = env.num_envs, env.device
    reset_ids = (env.episode_length_buf == 0).nonzero(as_tuple=False).squeeze(-1)
    if cache.xy_drift is None or cache.xy_drift.shape[0] != num_envs:
        cache.xy_drift = _sample_uniform((num_envs, 2), xy_drift_range, device)
    if len(reset_ids) > 0 and tuple(xy_drift_range) != (0.0, 0.0):
        cache.xy_drift[reset_ids] = _sample_uniform((len(reset_ids), 2), xy_drift_range, device)

    asset: Articulation = env.scene["robot"]
    sensor: RayCaster = env.scene[sensor_cfg.name]

    feet_b = torch.cat([preds_b, torch.zeros(num_envs, 2, 1, device=device)], dim=-1)
    root_quat = asset.data.root_quat_w.torch.unsqueeze(1).repeat(1, 2, 1)
    feet_w = asset.data.root_pos_w.torch.unsqueeze(1) + math_utils.quat_apply(root_quat, feet_b)
    sensor_quat = sensor.data.quat_w.torch.unsqueeze(1).repeat(1, 2, 1)
    feet_s = math_utils.quat_apply(math_utils.quat_inv(sensor_quat), feet_w - sensor.data.pos_w.torch.unsqueeze(1))
    feet_s[..., :2] += cache.xy_drift.unsqueeze(1)

    # 将射线命中点的世界高度换成相对传感器的高度读数。
    hit_z = torch.nan_to_num(sensor.data.ray_hits_w.torch[..., 2], nan=0.0, posinf=0.0, neginf=0.0)
    height_map = sensor.data.pos_w.torch[:, 2].unsqueeze(1) - hit_z - 0.5

    num_x = int(scan_size[0] / scan_resolution) + 1
    num_y = int(scan_size[1] / scan_resolution) + 1
    origin_x, origin_y = -scan_size[0] / 2.0, -scan_size[1] / 2.0
    half = patch_size // 2
    k_range = torch.arange(-half, half + (patch_size % 2), device=device)
    off_x, off_y = torch.meshgrid(k_range, k_range, indexing="ij")
    off_x, off_y = off_x.flatten(), off_y.flatten()

    outputs = []
    for i in range(2):
        anchor_x = torch.round((feet_s[:, i, 0] - origin_x) / scan_resolution).long()
        anchor_y = torch.round((feet_s[:, i, 1] - origin_y) / scan_resolution).long()
        sample_x = torch.clamp(anchor_x.unsqueeze(1) + off_x, 0, num_x - 1)
        sample_y = torch.clamp(anchor_y.unsqueeze(1) + off_y, 0, num_y - 1)
        heights = torch.gather(height_map, 1, sample_y * num_x + sample_x)
        outputs.append(torch.cat([preds_b[:, i, :], heights], dim=1))
    obs = torch.cat(outputs, dim=1)

    # 垂直漂移只加到高度读数上，并在回合重置时重新采样。
    z_on = tuple(z_drift_range) != (0.0, 0.0)
    if cache.z_drift is None or cache.z_drift.shape[0] != num_envs:
        cache.z_drift = (
            _sample_uniform((num_envs, 1), z_drift_range, device) if z_on else torch.zeros(num_envs, 1, device=device)
        )
    if len(reset_ids) > 0 and z_on:
        cache.z_drift[reset_ids] = _sample_uniform((len(reset_ids), 1), z_drift_range, device)
    if z_on:
        n = patch_size**2
        obs[:, 2 : 2 + n] += cache.z_drift
        obs[:, n + 4 : 2 * n + 4] += cache.z_drift
    return obs


# 返回当前缓存的预测器，供误差评估等调用者复用。
def current_foot_model() -> torch.jit.ScriptModule | None:
    return _STATE.model


# 返回当前加载的模型文件路径，供回放和导出脚本定位权重。
def current_foot_model_path() -> str | None:
    return _STATE.model_path


# 取近期各帧的最大接触力，与阈值比较得到每个指定刚体的接触标志。
def body_contact(env: ManagerBasedEnv, threshold: float, sensor_cfg: SceneEntityCfg,
                 use_history: bool = True) -> torch.Tensor:
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    if not use_history:
        forces = sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids]
        return (forces.norm(dim=-1) > threshold).float()
    forces = sensor.data.net_forces_w_history.torch[:, :, sensor_cfg.body_ids]
    return (torch.max(torch.norm(forces, dim=-1), dim=1)[0] > threshold).float()


# 拼接基座在世界坐标系中的位置和四元数。
def base_pose_w(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.cat([asset.data.root_pos_w.torch, asset.data.root_quat_w.torch], dim=-1)


# 按选定刚体顺序展平世界坐标系中的位置和四元数，供轨迹记录使用。
def body_pose_w(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    pose = torch.cat(
        [asset.data.body_pos_w.torch[:, asset_cfg.body_ids], asset.data.body_quat_w.torch[:, asset_cfg.body_ids]], dim=-1
    )
    return pose.view(pose.shape[0], -1)


# 把选定刚体相对基座的位移转入基座坐标系并展平。
def body_pos_b(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    rel = asset.data.body_pos_w.torch[:, asset_cfg.body_ids] - asset.data.root_pos_w.torch.unsqueeze(1)
    quat = asset.data.root_quat_w.torch.unsqueeze(1).expand(-1, rel.shape[1], -1)
    return math_utils.quat_apply_inverse(quat, rel).view(rel.shape[0], -1)


def pelvis_lin_vel(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    return env.scene[asset_cfg.name].data.root_link_lin_vel_b.torch


def pelvis_ang_vel(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    return env.scene[asset_cfg.name].data.root_link_ang_vel_b.torch


def base_pose_wxyz(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """The label generator consumes wxyz; Isaac Lab 3 exposes xyzw."""
    pose = base_pose_w(env, asset_cfg)
    return torch.cat((pose[..., :3], pose[..., 6:7], pose[..., 3:6]), dim=-1)


def sole_positions(env, asset_cfg, offset):
    asset = env.scene[asset_cfg.name]
    q = asset.data.body_quat_w.torch[:, asset_cfg.body_ids]
    ankle = asset.data.body_pos_w.torch[:, asset_cfg.body_ids]
    return ankle + math_utils.quat_apply(q, ankle.new_tensor(offset).expand_as(ankle)), q


def sole_pose_w(env, asset_cfg: SceneEntityCfg, offset) -> torch.Tensor:
    p, q = sole_positions(env, asset_cfg, offset)
    return torch.cat((p, q[..., 3:4], q[..., :3]), -1).flatten(1)


def sole_pos_b(env, asset_cfg: SceneEntityCfg, offset) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    p, _ = sole_positions(env, asset_cfg, offset)
    rel = p - asset.data.root_pos_w.torch.unsqueeze(1)
    q = asset.data.root_quat_w.torch.unsqueeze(1).expand(*rel.shape[:-1], 4)
    return math_utils.quat_apply_inverse(q, rel).flatten(1)
