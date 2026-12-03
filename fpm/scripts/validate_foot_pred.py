# 用验证轨迹中实际发生的足部接触检查落脚点预测，按地形和脚处于腾空或支撑阶段分别报告水平位置误差。

"""Foothold prediction error per prediction step on the training and unseen terrains."""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="FPM-H1-Validate-FootPred-v0")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--num_steps", type=int, default=1100)
parser.add_argument("--save_results", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import os

import torch
from common import make_env_and_policy, terrain_column

from common import hydra_task_config

from fpm.foot_pred import compute_strictly_future_contact_positions
from fpm.foot_pred.labels import future_sole_targets
from fpm.tasks.locomotion.mdp import current_foot_model
from fpm.terrains import LOCOMOTION_TERRAIN_CATEGORY, LOCOMOTION_TERRAIN_NAMES


# 记录预测、接触和位姿，按时间对齐未来落脚标签，并计算每只脚的平面距离误差。
@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    env, policy, run_dir = make_env_and_policy(args_cli.task, env_cfg, agent_cfg, args_cli.checkpoint, args_cli.device)
    u = env.unwrapped
    foot_model = current_foot_model()
    if foot_model is None:
        raise FileNotFoundError(f"No foot_model_*.pt in {run_dir}")

    preds, contacts, poses, resets, terrains = [], [], [], [], []
    obs = env.get_observations()
    for step in range(args_cli.num_steps):
        with torch.inference_mode():
            obs, _, dones, _ = env.step(policy(obs))
            buffer = u.observation_manager._obs_buffer
            preds.append(foot_model(buffer["system_state"]).view(u.num_envs, 2, 2).cpu())
        contacts.append(buffer["system_contact"].cpu())
        poses.append(buffer["system_pose"].cpu())
        resets.append(dones.float().cpu())
        terrains.append(terrain_column(env).cpu())
        if (step + 1) % 100 == 0:
            print(f"[INFO] step {step + 1}/{args_cli.num_steps}")

    pred = torch.stack(preds, dim=1)[:, :-1]
    contact = torch.stack(contacts, dim=1)
    pose = torch.stack(poses, dim=1)
    reset = torch.stack(resets, dim=1).reshape(u.num_envs, -1).bool()
    terrain = torch.stack(terrains, dim=1)[:, :-1]
    if args_cli.task.startswith("FPM-H1-"):
        # Frames are captured after step() has reset the just-finished environments.
        target, valid = future_sole_targets(contact, pose, reset[:, 1:])
        phase_contact = contact[:, :-1]
    else:
        phase_contact = contact[:, 1:]
        xyz = compute_strictly_future_contact_positions(phase_contact, pose[:, 1:, :7], pose[:, 1:, 7:21], reset[:, :-1])
        target = xyz.reshape(*pred.shape[:-1], 3)[..., :2]
        valid = (~reset[:, :-1]).unsqueeze(-1).expand_as(phase_contact)
    per_foot = torch.linalg.vector_norm(pred - target, dim=-1)
    err = torch.cat(per_foot.unbind(dim=-1))
    stance = torch.cat(phase_contact.unbind(dim=-1)) > 0.5
    valid = torch.cat(valid.unbind(dim=-1))
    terrain = torch.cat([terrain, terrain])

    groups = {
        "in-distribution": [t for t, nm in LOCOMOTION_TERRAIN_NAMES.items() if LOCOMOTION_TERRAIN_CATEGORY[nm] != "ood"],
        "unseen": [t for t, nm in LOCOMOTION_TERRAIN_NAMES.items() if LOCOMOTION_TERRAIN_CATEGORY[nm] == "ood"],
        "all": list(LOCOMOTION_TERRAIN_NAMES),
    }
    phases = {"step 1 (air)": ~stance, "step 2 (stance)": stance, "both": torch.ones_like(stance)}

    # 对掩码选中的误差取均值并换算成厘米，空组返回 NaN。
    def mean_cm(mask):
        return 100.0 * err[mask].mean().item() if mask.any() else float("nan")

    print(f"\n{'terrain':<24}" + "".join(f"{p:>18}" for p in phases) + "   foothold error, cm")
    for t, name in LOCOMOTION_TERRAIN_NAMES.items():
        print(f"{name:<24}" + "".join(f"{mean_cm(valid & m & (terrain == t)):>18.2f}" for m in phases.values()))
    print("-" * 78)
    results = {}
    for label, ids in groups.items():
        in_group = torch.isin(terrain, torch.tensor(ids))
        results[label] = {p: mean_cm(valid & m & in_group) for p, m in phases.items()}
        print(f"{'[' + label + ']':<24}" + "".join(f"{v:>18.2f}" for v in results[label].values()))

    if args_cli.save_results:
        path = os.path.join(run_dir, "foot_pred_validation.pt")
        torch.save({"results_cm": results, "err": err, "stance": stance, "valid": valid, "terrain": terrain}, path)
        print(f"[INFO] saved {path}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
