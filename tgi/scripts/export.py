# 将 TGI 检查点转换为 FPM 环境可回放的策略和 ONNX 文件，含落点模型时还导出该模型及控制器所需的关节配置。

"""Export a training checkpoint in the fpm formats.

Writes ``model_<it>.pt`` (rsl-rl 3.3.0 ActorCritic, observation normalization baked into the actor),
``foot_model_<it>.pt`` (TorchScript FPM) and ``exported/`` (policy and FPM as ONNX, ``deploy.json``) for sim2sim.

    python scripts/export.py --ckpt logs/<run>/ckpt_100000.pt
"""

from __future__ import annotations

import argparse
import json
import os

import torch
import torch.nn as nn

from tgi.mdp.interface import FOOTHOLD_SCAN_DIM, FULL_SCAN_DIM
from tgi.policy_io import load_policy_bundle


# 将输入的均值和标准差折叠进策略第一层的权重和偏置，使导出的网络直接接收原始观测。
def baked_actor(pi) -> nn.Sequential:
    """Fold the policy's running normalizers into the first linear layer -> plain MLP on raw observations."""
    mean = torch.cat((pi.obs_norm.mean, pi.extra_norm.mean))
    std = torch.cat((pi.obs_norm.std(), pi.extra_norm.std()))
    layers = [m for m in pi.net]
    first = layers[0]
    lin = nn.Linear(first.in_features, first.out_features)
    with torch.no_grad():
        lin.weight.copy_(first.weight / std)
        lin.bias.copy_(first.bias - (first.weight / std) @ mean)
    return nn.Sequential(lin, *layers[1:]).float().eval()


class _ActorCritic(nn.Module):
    """Parameter layout of rsl-rl-lib 3.3.0's ``ActorCritic`` (scalar std), without importing rsl-rl."""

    # 把已训练的策略装入 rsl-rl 兼容结构，并为格式所需的价值网络和动作标准差创建参数。
    def __init__(self, actor: nn.Sequential, std: float, critic_dim: int):
        super().__init__()
        self.std = nn.Parameter(std * torch.ones(actor[-1].out_features))
        self.actor = actor
        dims, layers = [critic_dim, 512, 256, 128], []
        for d0, d1 in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(d0, d1), nn.ELU()]
        self.critic = nn.Sequential(*layers, nn.Linear(128, 1))


# 按 rsl-rl 检查点布局打包策略、配套网络和优化器字段，并记录来源迭代。
def rsl_rl_checkpoint(actor: nn.Sequential, iteration: int, critic_dim: int, std: float = 0.3) -> dict:
    ac = _ActorCritic(actor, std, critic_dim)
    opt = torch.optim.Adam(ac.parameters(), lr=1e-3)
    return {"model_state_dict": ac.state_dict(), "optimizer_state_dict": opt.state_dict(), "iter": iteration,
            "infos": {"source": "Terrain Grounded Imagination (world-model training)"}}


# 载入检查点并核对归一化折叠前后的输出，再根据是否含落点模型写出策略、预测器和部署配置。
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    b = load_policy_bundle(a.ckpt, "cpu")
    it = int(b.ck["iteration"])
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.ckpt)), f"export_{it:06d}")
    os.makedirs(os.path.join(out, "exported"), exist_ok=True)

    actor = baked_actor(b.pi)
    # the baked actor must match the trained policy
    spec = b.spec
    scan = b.args.get("scan", "foothold")
    predicted = scan == "foothold" and b.fpm is not None and b.ck.get("fpm_active", True)
    mode = "full" if scan == "full" else ("predicted" if predicted else "fixed")
    o, e = torch.randn(64, spec.proprio), torch.randn(64, b.pi.extra_dim) * 0.3
    with torch.no_grad():
        err = (actor(torch.cat((o, e), -1)) - b.pi(o.unsqueeze(1), e)).abs().max().item()
    if err >= 1e-3:
        raise ValueError(f"Exported normalization mismatch: {err}")
    critic_dim = spec.proprio + FULL_SCAN_DIM + (0 if mode == "full" else FOOTHOLD_SCAN_DIM)
    torch.save(rsl_rl_checkpoint(actor, it, critic_dim), os.path.join(out, f"model_{it}.pt"))
    ex = os.path.join(out, "exported")
    obs_dim = spec.proprio + b.pi.extra_dim
    torch.onnx.export(actor, (torch.zeros(1, obs_dim),), os.path.join(ex, "policy.onnx"),
                      input_names=["obs"], output_names=["actions"], dynamo=False)
    if predicted:
        foot = b.fpm.exportable().eval()
        path = os.path.join(out, f"foot_model_{it}.pt")
        torch.jit.save(torch.jit.script(foot), path)
        state = torch.randn(8, spec.system)
        torch.testing.assert_close(torch.jit.load(path)(state), b.fpm(state).flatten(-2), rtol=1e-4, atol=1e-5)
        torch.onnx.export(foot, (torch.zeros(1, 1, spec.system),), os.path.join(ex, "foot_model.onnx"),
                          input_names=["obs"], output_names=["pred"],
                          dynamic_axes={"obs": {0: "batch_size"}, "pred": {0: "batch_size"}}, dynamo=False)
    cfg = dict(b.ck["control"] if "control" in b.ck else spec.control())
    cfg.update(interface=f"base_{spec.name}_env", scan=scan, perception=mode, policy_obs_dim=obs_dim,
               proprio_dim=spec.proprio, system_state_dim=spec.system, iteration=it,
               term_angle=b.args.get("term_angle", 0.7), term_height=0.3,
               policy_obs="v_b, 0.2*w_b, gravity_b, command, q-q0, 0.05*dq, last_action, terrain",
               terrain_layout="33x21 y-major" if scan == "full" else "L,R: xy then 7x7 heights (x-major)",
               source_ckpt=os.path.abspath(a.ckpt), train_hours=b.ck.get("wall_time", 0.) / 3600)
    with open(os.path.join(ex, "deploy.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"exported to {out} (baked-actor max err {err:.2e})")


if __name__ == "__main__":
    main()
