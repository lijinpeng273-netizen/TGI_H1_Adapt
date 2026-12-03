# 把本体感觉、落脚点预测和地形扫描接成仿真控制循环，并按检查点保存的配置恢复相同的策略输入。

"""Closed-loop policy execution in the simulator and checkpoint loading."""

from __future__ import annotations

import torch

from .robot import get_robot, checkpoint_robot
from .foot_pred import FootholdPredictor
from .world_model import Policy
from .mdp import MDP, HumanoidKinematics, RewardCfg, TerrainFeatures
from .mdp.interface import (BOOTSTRAP_FOOTHOLDS, FOOTHOLD_SCAN_DIM, FULL_SCAN_DIM, XY_DRIFT, Z_DRIFT,
                             FootholdScan, FullHeightScan)  # fmt: skip

# policy perception: "foothold" (FPM foothold patches) or "full" (whole height scan)
SCAN = {"mode": "foothold"}


# 指定后续策略使用预测落点周围的窗口，还是完整的躯干高度网格。
def set_scan_mode(mode: str):
    assert mode in ("foothold", "full"), mode
    SCAN["mode"] = mode


# 返回当前地形感知模式对应的观测长度。
def scan_dim() -> int:
    return FULL_SCAN_DIM if SCAN["mode"] == "full" else FOOTHOLD_SCAN_DIM


# 从仿真网格生成高度图及支撑分数，连接所选机器人的运动学、动作约定和所选扫描方式。
def build_mdp(sim, device: str, reward_cfg: RewardCfg | None = None, field_window: float = 0.5,
              field_hole: float = 0.25, hm_res: float = 0.04, hm_exact: bool = False) -> MDP:
    """Terrain mesh -> heightmap (+ support field), MJCF kinematics, MJCF-ordered limits."""
    hm = sim.heightmap(device, res=hm_res)
    hm.exact_support = hm_exact
    hm.lava = sim.lava_mask(hm)
    hm.build_edge_field()
    hm.build_support_field(window=field_window, hole_depth=field_hole)
    lo, hi = sim.soft_limits
    spec = sim.spec
    terrain = TerrainFeatures(hm, device, spec.sole_x, spec.sole_y, spec.nominal_height)
    kin = HumanoidKinematics(sim.kin_model, sim.joint_names, device, body_names=("torso_link", *spec.feet))
    mdp = MDP(kin, terrain, sim.default_q, sim.joint_names, lo, hi, sim.action_scale, reward_cfg or RewardCfg(impact_n=spec.impact_n), spec.joints)
    mdp.scan = FullHeightScan(hm, device) if SCAN["mode"] == "full" else FootholdScan(hm, device)
    return mdp


# 为每个环境复制机身下方的两个固定脚点，供预测器启用前使用。
def bootstrap_footholds(n: int, device: str, points=BOOTSTRAP_FOOTHOLDS) -> torch.Tensor:
    return torch.tensor(points, device=device).expand(n, 2, 2)


# 把骨盆和躯干位姿、脚点及漂移传给选定的扫描器，生成策略的地形观测。
def perceive(mdp: MDP, S, K, fh, xy_drift=None, z_drift=None, noise: bool = True, return_points: bool = False):
    return mdp.scan(S[0], S[1], K["torso_p"], K["torso_R"], fh, xy_drift, z_drift, noise, return_points)


# 构建单帧本体感觉加当前扫描模式的策略网络。
def make_policy(device: str, robot="g1") -> Policy:
    spec = get_robot(robot)
    return Policy(spec.proprio, hist=1, extra_dim=scan_dim(), n_joints=spec.n).to(device)


class SimRunner:
    # 绑定仿真器与策略，准备每个环境的落点和感知漂移缓存。
    def __init__(self, pi: Policy, fpm: FootholdPredictor | None, mdp: MDP, sim, noise: bool = True):
        self.pi, self.fpm, self.mdp, self.sim, self.noise = pi, fpm, mdp, sim, noise
        dev = sim.device
        self.use_fpm_model = fpm is not None
        self.xy_drift = torch.zeros(sim.N, 2, device=dev)
        self.z_drift = torch.zeros(sim.N, device=dev)
        self.footholds = bootstrap_footholds(sim.N, dev, sim.spec.footholds).clone()
        self.vis = None

    # 启用观测噪声时，为指定环境重新采样水平和垂直漂移。
    def _resample_drift(self, ids):
        if not self.noise:
            return
        self.xy_drift[ids] = (2 * torch.rand(len(ids), 2, device=self.sim.device) - 1) * XY_DRIFT
        self.z_drift[ids] = (2 * torch.rand(len(ids), device=self.sim.device) - 1) * Z_DRIFT

    # 从仿真状态和速度指令计算本体感觉、落点与地形观测，并保存可视化所需的采样点。
    @torch.no_grad()
    def observe(self):
        sim, mdp = self.sim, self.mdp
        S = sim.state()
        cmd = sim.command()
        if self.noise:  # new episodes redraw their perception drift (masked: no host sync)
            m = sim.ep_len == 0
            self.xy_drift = torch.where(m.unsqueeze(-1), (2 * torch.rand_like(self.xy_drift) - 1) * XY_DRIFT, self.xy_drift)
            self.z_drift = torch.where(m, (2 * torch.rand_like(self.z_drift) - 1) * Z_DRIFT, self.z_drift)
        o = mdp.proprio(S, sim.a_prev, cmd, sim.xi(), noise=self.noise)
        if self.fpm is not None and self.use_fpm_model:
            fh = self.fpm(mdp.system_state(S, cmd))
        else:
            fh = bootstrap_footholds(sim.N, sim.device, sim.spec.footholds)
        self.footholds = fh
        _, _, rot, pos = mdp.kin.forward(*S)
        K = {"torso_R": rot[..., 0, :, :], "torso_p": pos[..., 0, :]}
        extra, pts, hz = perceive(mdp, S, K, fh, self.xy_drift, self.z_drift, self.noise, return_points=True)
        self.vis = {"pts": pts, "hz": hz}
        return o, extra

    # 将最新观测送入策略，把关节动作重排成仿真器使用的顺序。
    @torch.no_grad()
    def act(self):
        """Returns actions in the simulator's (MJCF) joint order."""
        o, e = self.observe()
        return self.mdp.jmap.to_mj(self.pi(o.unsqueeze(1), e))


class Bundle:
    """Policy and FPM of a training checkpoint (``ckpt_<it>.pt``)."""

    # 读取训练时的扫描方式，重建并加载策略以及检查点中可用的落点预测器。
    def __init__(self, ck: dict, device: str):
        self.ck, self.args = ck, ck["args"]
        set_scan_mode(self.args.get("scan", "foothold"))
        self.spec = checkpoint_robot(ck)
        self.pi = make_policy(device, self.spec.name)
        self.pi.load_state_dict(ck["pi"])
        self.pi.eval()
        self.fpm = None
        if ck.get("fpm") is not None:
            self.fpm = FootholdPredictor(self.spec.system).to(device)
            self.fpm.load_state_dict(ck["fpm"])
            self.fpm.eval()
        self.device = device

    # 按训练时的地形参数为指定仿真器构建执行器，恢复保存时的落点预测启用状态。
    def make_runner(self, sim, noise: bool = True):
        if sim.spec.name != self.spec.name:
            raise ValueError(f"{self.spec.name} policy cannot run a {sim.spec.name} simulation")
        a = self.args
        mdp = build_mdp(sim, self.device, field_window=a.get("field_window", 0.5), field_hole=a.get("field_hole", 0.25),
                        hm_res=a.get("hm_res", 0.04), hm_exact=bool(a.get("hm_exact", 0)))
        r = SimRunner(self.pi, self.fpm, mdp, sim, noise)
        r.use_fpm_model = self.fpm is not None and self.ck.get("fpm_active", True)
        return r


# 从磁盘读取检查点，在指定设备上恢复可用于推理的模型组合。
def load_policy_bundle(path: str, device: str) -> Bundle:
    return Bundle(torch.load(path, map_location=device, weights_only=False), device)
