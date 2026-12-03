# 在 TGI 中复现 FPM 环境的观测布局和关节顺序。
# H1 的 69 维本体感觉与 102 维落点地形组成 171 维策略输入。

"""Observation and action conventions of the fpm locomotion tasks, so exported policies play there.

* joint order: named H1 policy joints, or legacy G1 breadth-first (``ISAAC_JOINTS``); action: ``q_target = q0 + 0.25 a``;
* policy observation (H1 171, G1 201): base_lin_vel, 0.2 base_ang_vel, projected_gravity, command, joint_pos - q0,
  0.05 joint_vel, last_action, foothold_scan (2 x (2 + 7 x 7)); noise before scaling;
* FPM input ``system_state`` (H1 50, G1 70) -> next footholds (x, y) of both feet in the pelvis frame;
* foothold_scan: 7 x 7 nodes around each foothold on the torso's yaw-aligned 1.6 x 1.0 m grid (0.05 m),
  ``clip(torso_z - terrain_z - 0.5, -1, 1)``.
"""

from __future__ import annotations

import torch
from fpm.h1_spec import mirror_layout

from .rotations import yaw_mat

from ..constants import ISAAC_JOINTS, BOOTSTRAP_FOOTHOLDS

DEFAULT_POSE = {  # the base env's default joint positions (q0)
    ".*_hip_pitch_joint": -0.18,
    ".*_knee_joint": 0.40,
    ".*_ankle_pitch_joint": -0.22,
    ".*_elbow_joint": 0.6,
    "left_shoulder_roll_joint": 0.2,
    "left_shoulder_pitch_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    "right_shoulder_pitch_joint": 0.2,
}
ACTION_SCALE = 0.25
ACTION_CLIP = 10.0

PROPRIO_DIM = 3 + 3 + 3 + 3 + 29 + 29 + 29
SYSTEM_STATE_DIM = 70
PATCH_N = 7
SCAN_RES = 0.05
SCAN_SIZE = (1.6, 1.0)
SCAN_OFFSET = 0.5
FOOTHOLD_SCAN_DIM = 2 * (2 + PATCH_N**2)
# full height scan: the base env's height_scan grid (1.6 x 1.0 m at 0.05 m, y outer, x inner)
FULL_SCAN_NX, FULL_SCAN_NY = int(round(SCAN_SIZE[0] / SCAN_RES)) + 1, int(round(SCAN_SIZE[1] / SCAN_RES)) + 1
FULL_SCAN_DIM = FULL_SCAN_NX * FULL_SCAN_NY
POLICY_OBS_DIM = PROPRIO_DIM + FOOTHOLD_SCAN_DIM

# Isaac observation noise (uniform half-widths, applied before scaling) and scales
LIN_VEL_NOISE, ANG_VEL_NOISE, GRAV_NOISE, QPOS_NOISE, QVEL_NOISE, SCAN_NOISE = 0.15, 0.2, 0.05, 0.01, 1.5, 0.1
ANG_VEL_SCALE, QVEL_SCALE = 0.2, 0.05
XY_DRIFT, Z_DRIFT = 0.05, 0.05


class JointMap:
    """Permutations between MJCF joint order and the named policy interface."""

    # 按关节名称建立 MJCF 和 Isaac 之间的双向索引，并核对两边包含的关节。
    def __init__(self, mj_joints: list[str], device: str, policy_joints=ISAAC_JOINTS):
        assert len(set(mj_joints)) == len(mj_joints) and sorted(mj_joints) == sorted(policy_joints)
        self.m2i = torch.tensor([mj_joints.index(n) for n in policy_joints], device=device)  # x_isaac = x_mj[m2i]
        self.i2m = torch.tensor([policy_joints.index(n) for n in mj_joints], device=device)  # x_mj = x_isaac[i2m]

    # 将最后一维的关节数据从 MJCF 顺序重排为策略使用的 Isaac 顺序。
    def to_isaac(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., self.m2i]

    # 把策略输出等按 Isaac 排列的数据换回 MJCF 关节顺序。
    def to_mj(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., self.i2m]


# 生成与输入同形状、以零为中心的均匀噪声。
def _u(x: torch.Tensor, h: float) -> torch.Tensor:
    return (2 * torch.rand_like(x) - 1) * h


# 把线速度、角速度和重力方向表示在基座坐标系中。
def base_quantities(S):
    p, R, v, w, q, qd = S
    Rt = R.transpose(-1, -2)
    v_b = (Rt @ v.unsqueeze(-1)).squeeze(-1)
    w_b = (Rt @ w.unsqueeze(-1)).squeeze(-1)
    g_b = -R[..., 2, :]
    return v_b, w_b, g_b


# 按 FPM 策略约定拼接机身状态、指令、关节状态和上一动作，应用相应的缩放及可选噪声。
def policy_proprio(S, a_prev_isaac, cmd, q0_isaac, jmap: JointMap, bias_mj=None, noise: bool = True) -> torch.Tensor:
    """Proprioceptive prefix in policy order. ``bias_mj``: encoder bias (sim DR)."""
    q, qd = S[4], S[5]
    v_b, w_b, g_b = base_quantities(S)
    q_rel = jmap.to_isaac(q if bias_mj is None else q + bias_mj) - q0_isaac
    qd_i = jmap.to_isaac(qd)
    if noise:
        spike = (torch.rand_like(v_b[..., :1]) < 1e-4).float()
        v_b = v_b + _u(v_b, LIN_VEL_NOISE) + spike * _u(v_b, 5.0)
        w_b = w_b + _u(w_b, ANG_VEL_NOISE) + (torch.rand_like(w_b[..., :1]) < 1e-4).float() * _u(w_b, 10.0)
        g_b = g_b + _u(g_b, GRAV_NOISE)
        q_rel = q_rel + _u(q_rel, QPOS_NOISE)
        qd_i = qd_i + _u(qd_i, QVEL_NOISE)
    return torch.cat((v_b, ANG_VEL_SCALE * w_b, g_b, cmd, q_rel, QVEL_SCALE * qd_i,
                      a_prev_isaac.clamp(-ACTION_CLIP, ACTION_CLIP)), -1)  # fmt: skip


# 按预测器所需的顺序拼接 12 + 2J 维输入，包含速度指令和关节状态。
def system_state(S, cmd, q0_isaac, jmap: JointMap) -> torch.Tensor:
    """FPM input: base_lin_vel, base_ang_vel, projected_gravity, velocity_commands, joint_pos_rel, joint_vel."""
    v_b, w_b, g_b = base_quantities(S)
    return torch.cat((v_b, w_b, g_b, cmd, jmap.to_isaac(S[4]) - q0_isaac, jmap.to_isaac(S[5])), -1)


class FootholdScan:
    """The base env's ``foothold_scan`` term on top of a global heightmap (stand-in for the torso-mounted ray caster)."""

    # 设置躯干扫描网格尺寸，并预计算每个落脚点周围 7×7 个采样偏移。
    def __init__(self, hm, device: str):
        self.hm = hm
        self.nx = int(SCAN_SIZE[0] / SCAN_RES) + 1
        self.ny = int(SCAN_SIZE[1] / SCAN_RES) + 1
        k = torch.arange(-(PATCH_N // 2), PATCH_N // 2 + 1, device=device)
        ox, oy = torch.meshgrid(k, k, indexing="ij")
        self.off_x, self.off_y = ox.flatten(), oy.flatten()

    # 把预测落点投到躯干扫描网格，为每只脚查询邻域地面高度，将坐标和高度拼成 102 维观测。
    def __call__(self, p, R, torso_p, torso_R, footholds_root, xy_drift=None, z_drift=None, noise: bool = True,
                 return_points: bool = False):
        """footholds_root: (..., 2, 2) in the pelvis frame. Returns (..., 102)."""
        fb = torch.cat((footholds_root, torch.zeros_like(footholds_root[..., :1])), -1)
        feet_w = p.unsqueeze(-2) + (R.unsqueeze(-3) @ fb.unsqueeze(-1)).squeeze(-1)
        rel = feet_w - torso_p.unsqueeze(-2)
        feet_s = (torso_R.transpose(-1, -2).unsqueeze(-3) @ rel.unsqueeze(-1)).squeeze(-1)  # full sensor rotation
        if xy_drift is not None:
            feet_s = torch.cat((feet_s[..., :2] + xy_drift.unsqueeze(-2), feet_s[..., 2:]), -1)
        ax = torch.round((feet_s[..., 0] + SCAN_SIZE[0] / 2) / SCAN_RES).long()
        ay = torch.round((feet_s[..., 1] + SCAN_SIZE[1] / 2) / SCAN_RES).long()
        ix = (ax.unsqueeze(-1) + self.off_x).clamp(0, self.nx - 1)
        iy = (ay.unsqueeze(-1) + self.off_y).clamp(0, self.ny - 1)
        gx = ix.float() * SCAN_RES - SCAN_SIZE[0] / 2
        gy = iy.float() * SCAN_RES - SCAN_SIZE[1] / 2
        Y = yaw_mat(torso_R)[..., :2, :2].unsqueeze(-3).unsqueeze(-3)  # yaw-aligned grid
        pts = torso_p[..., None, None, :2] + (Y @ torch.stack((gx, gy), -1).unsqueeze(-1)).squeeze(-1)
        hz = self.hm.query_nearest(pts)
        h = torso_p[..., 2, None, None] - hz - SCAN_OFFSET
        if z_drift is not None:  # drift before noise and clipping, as in the base env
            h = h + z_drift[..., None, None]
        out = torch.cat((footholds_root, h), -1)  # (..., 2, 2 + 49)
        if noise:
            out = out + _u(out, SCAN_NOISE)
        out = out.clamp(-1.0, 1.0).flatten(-2)
        if return_points:
            return out, pts, hz
        return out


class FullHeightScan:
    """The whole torso-mounted, yaw-aligned height grid (the base env's ``height_scan`` term) instead of FPM-gated
    foothold patches: clip(torso_z - terrain_z - 0.5 + noise, -1, 1) on 33 x 21 nodes, y outer / x inner."""

    # 按 Isaac 的展平顺序预计算完整躯干扫描的 33×21 个节点。
    def __init__(self, hm, device: str):
        self.hm = hm
        x = torch.arange(FULL_SCAN_NX, device=device).float() * SCAN_RES - SCAN_SIZE[0] / 2
        y = torch.arange(FULL_SCAN_NY, device=device).float() * SCAN_RES - SCAN_SIZE[1] / 2
        gx, gy = torch.meshgrid(x, y, indexing="xy")  # (ny, nx): Isaac Lab's "xy" ordering
        self.grid = torch.stack((gx.flatten(), gy.flatten()), -1)

    # 按躯干航向放置整张网格，读取相对高度并按需施加漂移和噪声。
    def __call__(self, p, R, torso_p, torso_R, footholds_root=None, xy_drift=None, z_drift=None, noise: bool = True,
                 return_points: bool = False):
        g = self.grid
        if xy_drift is not None:  # sensor-frame shift, as the foothold scan's drift
            g = g + xy_drift.unsqueeze(-2)
        Y = yaw_mat(torso_R)[..., :2, :2].unsqueeze(-3)
        pts = torso_p[..., None, :2] + (Y @ g.unsqueeze(-1)).squeeze(-1)
        hz = self.hm.query_nearest(pts)
        h = torso_p[..., 2, None] - hz - SCAN_OFFSET
        if z_drift is not None:
            h = h + z_drift[..., None]
        if noise:
            h = h + _u(h, SCAN_NOISE)
        out = h.clamp(-1.0, 1.0)
        if return_points:
            return out, pts, hz
        return out


# 沿左右方向翻转完整高度网格，用于策略镜像一致性训练。
def mirror_full_scan(e: torch.Tensor) -> torch.Tensor:
    """Mirror the full height scan left/right: flip the grid along y."""
    return e.reshape(*e.shape[:-1], FULL_SCAN_NY, FULL_SCAN_NX).flip(-2).reshape(*e.shape[:-1], FULL_SCAN_DIM)


# Joint permutation and signs from the base env's fpm/mdp/symmetry.py (Isaac joint order).
_JOINT_PAIRS = [(0, 1, 1.0), (3, 4, -1.0), (6, 7, -1.0), (9, 10, 1.0), (11, 12, 1.0), (13, 14, 1.0), (15, 16, -1.0),
                (17, 18, -1.0), (19, 20, -1.0), (21, 22, 1.0), (23, 24, -1.0), (25, 26, 1.0), (27, 28, -1.0)]
_JOINT_SINGLES = [(2, -1.0), (5, -1.0), (8, 1.0)]
JOINT_PERM = list(range(29))
JOINT_SIGN = [1.0] * 29
for _a, _b, _s in _JOINT_PAIRS:
    JOINT_PERM[_a], JOINT_PERM[_b] = _b, _a
    JOINT_SIGN[_a] = JOINT_SIGN[_b] = _s
for _i, _s in _JOINT_SINGLES:
    JOINT_SIGN[_i] = _s


# 交换左右对应关节，并按旋转轴修正符号。
H1_PERM, H1_SIGN = mirror_layout()


def mirror_joints(x: torch.Tensor) -> torch.Tensor:
    perm, sign = (H1_PERM, H1_SIGN) if x.shape[-1] == len(H1_PERM) else (JOINT_PERM, JOINT_SIGN)
    return x[..., perm] * x.new_tensor(sign)


# 镜像机身向量和速度指令，再交换关节位置、速度和上一动作中的左右关节。
def mirror_proprio(o: torch.Tensor) -> torch.Tensor:
    """Mirror the proprioceptive policy observation (the base env's vector signs)."""
    s3 = lambda x, s: x * torch.tensor(s, device=x.device, dtype=x.dtype)  # noqa: E731
    q, dq, previous = o[..., 12:].chunk(3, dim=-1)
    return torch.cat((s3(o[..., 0:3], (1.0, -1.0, 1.0)), s3(o[..., 3:6], (-1.0, 1.0, -1.0)), s3(o[..., 6:9], (1.0, -1.0, 1.0)),
                      s3(o[..., 9:12], (1.0, -1.0, -1.0)), mirror_joints(q), mirror_joints(dq), mirror_joints(previous)), -1)  # fmt: skip


# 交换双脚的落点及高度窗口，反转落点横向坐标并左右翻转各自窗口。
def mirror_scan(e: torch.Tensor) -> torch.Tensor:
    """Mirror the foothold scan: swap feet, negate foothold y, flip each 7x7 patch along y (the base env's convention)."""
    k = PATCH_N
    stride = 2 + k * k
    feet = [e[..., :stride], e[..., stride:]]
    out = []
    for src in reversed(feet):
        patch = src[..., 2:].reshape(*src.shape[:-1], k, k).flip(-1).reshape(*src.shape[:-1], k * k)
        out.append(torch.cat((src[..., 0:1], -src[..., 1:2], patch), -1))
    return torch.cat(out, -1)
