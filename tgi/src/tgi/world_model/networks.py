# 定义 TGI 的三个网络。世界模型根据脚下地形预测运动和接触，策略根据观测给出动作，价值网络估计未来回报。

"""World model (dynamics + foot-contact head), policy, and critic."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..constants import NUM_J
from ..mdp.mdp import XI_N_DIM, invariant_features
from ..mdp.rotations import so3_exp, so3_log, yaw_mat


# 按给定隐藏层宽度、激活函数和归一化选项搭建全连接网络。
def mlp(inp: int, hidden: list[int], out: int, act=nn.ELU, layer_norm: bool = False) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    """Running mean/std normalizer; updated from data without gradients, frozen after ``max_count``."""

    # 为每一维特征保存均值、方差和累计样本数，并设置停止更新的样本数阈值。
    def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.max_count, self.eps = max_count, eps

    # 将新批次的统计量合并到历史均值和方差中，原地更新以兼容 CUDA 图。
    @torch.no_grad()
    def update(self, x: torch.Tensor):
        x = x.reshape(-1, x.shape[-1]).float()
        if self.count >= self.max_count:
            return
        n = x.shape[0]
        m, v = x.mean(0), x.var(0, unbiased=False)
        tot = self.count + n
        delta = m - self.mean
        # in place: buffers keep their addresses (CUDA-graph replays read them by address)
        self.var.copy_((self.var * self.count + v * n + delta**2 * self.count * n / tot) / tot)
        self.mean += delta * n / tot
        self.count.copy_(tot)

    # 用累计的均值和带数值保护的标准差对特征做标准化。
    def forward(self, x):
        return (x - self.mean) / torch.sqrt(self.var + self.eps**2)

    # 返回实际用于缩放的标准差，供恢复预测量的原始尺度。
    def std(self):
        return torch.sqrt(self.var + self.eps**2)


DYN_OUT = 3 + 3 + 3 + 3 + NUM_J + NUM_J
NUM_FEET = 2
AMP_DTYPE: torch.dtype | None = None


# 按训练配置选择浮点精度运行网络，混合精度路径将输出转回单精度。
def run_mlp(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if AMP_DTYPE is None:
        return net(x)
    with torch.autocast("cuda", dtype=AMP_DTYPE):
        return net(x).float()


class WorldModel(nn.Module):
    """Deterministic s_{t+1} = f(s_t, a_t, xi) on frame-local increments, plus foot-contact logits c_{t+1}."""

    # 建立同时输出状态增量和双脚接触分数的网络，为输入和动力学增量分别维护归一化统计。
    def __init__(self, terrain_dim: int, hidden=(1024, 1024, 1024), n_joints: int = NUM_J,
                 output_dim: int | None = None):
        super().__init__()
        self.n = n_joints
        self.dyn_dim = 12 + 2 * self.n
        self.in_dim = self.dyn_dim + terrain_dim + 2 * self.n + XI_N_DIM
        self.net = mlp(self.in_dim, list(hidden), output_dim or (self.dyn_dim + NUM_FEET), act=nn.SiLU, layer_norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.in_norm = RunningNorm(self.in_dim)
        self.out_norm = RunningNorm(self.dyn_dim, eps=1e-4)

    # 拼接与位置、航向无关的状态特征、地形、当前和上一关节目标，以及随机化的动力学参数。
    def inputs(self, S, tf, a, a_prev, xi_n):
        """tf: terrain features; a_prev: previous action (matters under actuation delay)."""
        return torch.cat((invariant_features(S), tf, a, a_prev, xi_n), -1)

    # 将相邻仿真状态的差异转成局部坐标下的运动增量，用于估计训练目标的尺度。
    @staticmethod
    def targets(S, S1):
        p, R, v, w, q, qd = S
        p1, R1, v1, w1, q1, qd1 = S1
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            ((H.transpose(-1, -2) @ (p1 - p).unsqueeze(-1)).squeeze(-1), so3_log(Rt @ R1),
             (Rt @ (v1 - v).unsqueeze(-1)).squeeze(-1), (Rt @ (w1 - w).unsqueeze(-1)).squeeze(-1), q1 - q, qd1 - qd), -1)  # fmt: skip

    # 预测并反归一化增量，将其作用于当前状态，返回下一状态和两只脚的接触分数。
    def step(self, S, tf, a, a_prev, xi_n):
        """Returns (S1, contact_logits of S1)."""
        y = run_mlp(self.net, self.in_norm(self.inputs(S, tf, a, a_prev, xi_n)))
        return self.next_state(S, y[..., :self.dyn_dim]), y[..., self.dyn_dim:]

    def next_state(self, S, normalized_delta):
        p, R, v, w, q, qd = S
        d = normalized_delta * self.out_norm.std() + self.out_norm.mean
        H = yaw_mat(R)
        dp, dth, dv, dw, dq, dqd = d.split((3, 3, 3, 3, self.n, self.n), -1)
        p1 = p + (H @ dp.unsqueeze(-1)).squeeze(-1)
        R1 = R @ so3_exp(dth)
        v1 = v + (R @ dv.unsqueeze(-1)).squeeze(-1)
        w1 = w + (R @ dw.unsqueeze(-1)).squeeze(-1)
        return p1, R1, v1, w1, q + dq, qd + dqd

    # 在参考状态的局部坐标下逐项比较预测与实测运动，用相对旋转计算姿态误差。
    @staticmethod
    def state_error(S_hat, S):
        p, R, v, w, q, qd = S
        ph, Rh, vh, wh, qh, qdh = S_hat
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            ((H.transpose(-1, -2) @ (ph - p).unsqueeze(-1)).squeeze(-1), so3_log(Rt @ Rh),
             (Rt @ (vh - v).unsqueeze(-1)).squeeze(-1), (Rt @ (wh - w).unsqueeze(-1)).squeeze(-1), qh - q, qdh - qd), -1)  # fmt: skip


class ImpulseWorldModel(WorldModel):
    """Contact-impulse world model, biped feet. The next state is the free motion plus the effect of
    the soles' contact wrenches through the exact contact Jacobian,

        s_{t+1} = s_t + f(x) + B(x) J(s_t)^T W,   W_b = (F_b, M_b) for each sole b,

    where f (free motion), B (effective inverse inertia x dt, in the normalized increment space) and each sole's load
    probability p, normal force magnitude m, friction direction and centre of pressure are learned. Exact: the gap phi_b
    between the sole and the nearest support under the rotated sole gates p, the normal sets the force
    direction, the tangential force stays inside the friction cone (|f_t| <= mu p m), the moment keeps the centre of
    pressure inside the sole (|M_x| <= w F_n, |M_y| <= l F_n, |M_z| <= mu_z F_n), and J^T W is computed from the
    kinematics. Labels: the simulator's net contact force per foot (forces only; the moments are learned through the
    dynamics)."""

    GATE_EPS, GATE_TAU = 0.04, 0.01
    F0, MU, MU_Z = 100.0, 1.0, 0.02  # force unit (N), friction-cone coefficient, torsional friction arm (m)
    Q_SCALE = (350.0, 100.0, 50.0)  # generalized force units: base force (N), base moment (N m), joint torque (N m)

    def __init__(self, terrain_dim, hidden, joint_mask, sole_half):
        feet, joints = joint_mask.shape
        if feet != NUM_FEET:
            raise ValueError("The contact model requires left and right sole chains")
        dyn_dim = 12 + 2 * joints
        self.nq = 6 + joints
        self.per_foot = 7  # load, magnitude, two friction coordinates, three moments
        super().__init__(terrain_dim, hidden, joints, dyn_dim + feet * self.per_foot + dyn_dim * self.nq)
        self.register_buffer("jmask", joint_mask.float())
        self.register_buffer("m_arm", torch.tensor((sole_half[1], sole_half[0], self.MU_Z)))

    def load_legacy(self, state):
        """Keep free dynamics and load logits. New force and coupling rows retain their initialization."""
        prefix = f"net.{len(self.net) - 1}."
        merged = dict(state, jmask=self.jmask, m_arm=self.m_arm)
        for key in ("weight", "bias"):
            name = prefix + key
            old = state[name]
            new = self.state_dict()[name].clone()
            if old.shape != (self.dyn_dim + NUM_FEET, *new.shape[1:]):
                raise ValueError(f"Unexpected legacy world-model shape for {name}: {old.shape}")
            new[:self.dyn_dim] = old[:self.dyn_dim]
            for foot in range(NUM_FEET):
                new[self.dyn_dim + foot * self.per_foot] = old[self.dyn_dim + foot]
            merged[name] = new
        self.load_state_dict(merged)

    def step(self, S, tf, a, a_prev, xi_n, geo):
        """Returns (S1, foot logits, contact forces F (..., 2, 3) world)."""
        p, R = S[:2]
        y = run_mlp(self.net, self.in_norm(self.inputs(S, tf, a, a_prev, xi_n)))
        y_free = y[..., :self.dyn_dim]
        yc = y[..., self.dyn_dim : self.dyn_dim + self.per_foot * NUM_FEET].unflatten(-1, (NUM_FEET, self.per_foot))
        Bm = y[..., self.dyn_dim + self.per_foot * NUM_FEET :].unflatten(-1, (self.dyn_dim, self.nq))
        H = yaw_mat(R)
        phi, n, x = geo["phi"], geo["n"], geo["x"]
        gate = torch.sigmoid((self.GATE_EPS - phi) / self.GATE_TAU)
        p_load = gate * torch.sigmoid(yc[..., 0])
        lam = p_load * nn.functional.softplus(yc[..., 1]) * self.F0
        t3 = (H.unsqueeze(-3) @ nn.functional.pad(yc[..., 2:4], (0, 1)).unsqueeze(-1)).squeeze(-1)
        t_perp = t3 - (t3 * n).sum(-1, keepdim=True) * n
        t_norm = torch.sqrt((t_perp**2).sum(-1, keepdim=True) + 1e-8)
        F = lam.unsqueeze(-1) * (n + self.MU * torch.tanh(t_norm) * t_perp / t_norm)
        M_loc = lam.unsqueeze(-1) * self.m_arm * torch.tanh(yc[..., 4:7])  # centre of pressure inside the sole
        M = (geo["foot_R"] @ M_loc.unsqueeze(-1)).squeeze(-1)
        # generalized contact wrench J^T W: base force and moment (base frame), joint torques
        f_w = F.sum(-2)
        m_w = (torch.cross(x - p.unsqueeze(-2), F, dim=-1) + M).sum(-2)
        lever = x.unsqueeze(-2) - geo["org"].unsqueeze(-3)  # (..., nb, nj, 3)
        mom = torch.cross(lever, F.unsqueeze(-2).expand_as(lever), dim=-1) + M.unsqueeze(-2)
        tau = ((geo["ax"].unsqueeze(-3) * mom).sum(-1) * self.jmask).sum(-2)
        Rt = R.transpose(-1, -2)
        fs, ms, ts = self.Q_SCALE
        Q = torch.cat(((Rt @ f_w.unsqueeze(-1)).squeeze(-1) / fs, (Rt @ m_w.unsqueeze(-1)).squeeze(-1) / ms, tau / ts), -1)
        y_dyn = y_free + (Bm @ Q.unsqueeze(-1)).squeeze(-1)
        pf = p_load.clamp(1e-5, 1 - 1e-5)
        return self.next_state(S, y_dyn), torch.logit(pf), F


class Policy(nn.Module):
    """Deployable MLP over a short observation history (newest last), with built-in normalization."""

    # 为本体感觉和地形观测分别配置归一化，并建立输出关节动作的网络。
    def __init__(self, obs_dim: int, hist: int = 5, hidden=(512, 256, 128), extra_dim: int = 0, n_joints: int = NUM_J):
        super().__init__()
        self.hist, self.obs_dim, self.extra_dim = hist, obs_dim, extra_dim
        self.net = mlp(obs_dim * hist + extra_dim, list(hidden), n_joints)
        with torch.no_grad():
            self.net[-1].weight.mul_(0.01)
            self.net[-1].bias.zero_()
        self.obs_norm = RunningNorm(obs_dim)
        self.extra_norm = RunningNorm(max(extra_dim, 1))

    # 归一化并展平观测历史，拼接可选的地形观测，输出各关节的动作。
    def forward(self, obs_hist: torch.Tensor, extra: torch.Tensor | None = None) -> torch.Tensor:
        x = self.obs_norm(obs_hist).flatten(-2)
        if self.extra_dim:
            x = torch.cat((x, self.extra_norm(extra)), -1)
        return run_mlp(self.net, x)


class Critic(nn.Module):
    # 建立带输入归一化的标量价值网络，用于估计想象轨迹的后续回报。
    def __init__(self, in_dim: int, hidden=(512, 256)):
        super().__init__()
        self.net = mlp(in_dim, list(hidden), 1)
        self.norm = RunningNorm(in_dim)

    # 根据包含地形和接触信息的输入，为每个状态输出一个价值估计。
    def forward(self, x):
        return run_mlp(self.net, self.norm(x)).squeeze(-1)
