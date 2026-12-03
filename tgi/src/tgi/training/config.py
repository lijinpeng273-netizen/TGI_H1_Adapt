# 集中定义 TGI 的训练参数和默认值，包括地形课程、世界模型的预测窗口、策略的想象步数及落脚点感知方式。

"""Command-line options of ``scripts/train.py``. The defaults are the full recipe.

This module does not import torch or Isaac Lab, so the options are parsed before the simulator starts.
"""

from __future__ import annotations

import argparse
import math
import os
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # the tgi project


# 按训练环节注册命令行参数。wm_window 控制动力学拟合长度，horizon 控制策略计算回报时向前想象的长度。
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Terrain Grounded Imagination: train a humanoid locomotion policy through a world model.")

    g = p.add_argument_group("run")
    g.add_argument("--log_dir", type=str, default=None, help="output directory (default: logs/<date_time>)")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--iterations", type=int, default=100_000)
    g.add_argument("--resume", type=str, default=None, help="checkpoint (last.pt) to continue from")
    g.add_argument("--resume_wm_only", type=int, default=0,
                   help="after --resume, train only the world model and FPM for this many iterations "
                        "(for example after changing the terrain features)")
    g.add_argument("--max_hours", type=float, default=1e9, help="stop and save after this long (this job's time only)")
    g.add_argument("--ckpt_every", type=int, default=1000)
    g.add_argument("--log_every", type=int, default=50)
    g.add_argument("--supervise_every", type=int, default=0,
                   help="H1: synchronously evaluate and record tuning at this interval; 0 = off")
    g.add_argument("--eval_every", type=int, default=20_000,
                   help="full background check (all courses + base env validation, CPU, about 40 min); 0 = off")
    g.add_argument("--quick_every", type=int, default=2000,
                   help="quick background course check (about 30 s, CPU), a multiple of --ckpt_every; 0 = off")

    g = p.add_argument_group("simulator and curriculum")
    g.add_argument("--robot", choices=("h1", "g1"), default="h1")
    g.add_argument("--fixed_dynamics", action="store_true", help="H1: keep calibrated dynamics, zero encoder bias, lag and pushes")
    g.add_argument("--num_envs", type=int, default=8192, help="8192 need about 20 GB; 4096 fit in 10.5 GB")
    g.add_argument("--utd", type=float, default=0.4, help="updates per vectorized simulator step")
    g.add_argument("--buffer_steps", type=int, default=200, help="replay capacity: buffer_steps x num_envs transitions")
    g.add_argument("--warmup_steps", type=int, default=64, help="simulator steps collected before the first update")
    g.add_argument("--action_noise", type=float, default=0.1, help="exploration noise of the simulator actions")
    g.add_argument("--stepping_stones", type=float, default=0.6, help="share of stepping-stone terrain")
    g.add_argument("--pit_step", type=float, default=0.05,
                   help="weight of the step-out-of-a-pit terrain (2 x 2 m, 5 to 40 cm deep) among the terrains; 0 = off")
    g.add_argument("--straight_frac", type=float, default=0.0,
                   help="share of episodes without a yaw command (no heading control, ang_vel_z = 0), as in the evaluations")
    g.add_argument("--sgs_spawns", type=int, default=4, help="curriculum: spawn patches per terrain cell (squared)")
    g.add_argument("--sgs_dirs", type=int, default=4, help="curriculum: travel-direction bins per terrain cell")
    g.add_argument("--sgs_neighbor", type=float, default=0.25,
                   help="curriculum: a configuration's success counts as at least this times that of the same "
                        "configuration one level easier")
    g.add_argument("--sgs_target", type=float, default=0.8, help="curriculum: success rate the terrain sampler aims for")
    g.add_argument("--sgs_window", type=int, default=16,
                   help="curriculum: outcomes kept per configuration (a configuration is visited about once per 1k iterations)")

    g = p.add_argument_group("world model")
    g.add_argument("--wm_hidden", type=int, nargs="+", default=[1024, 1024, 1024])
    g.add_argument("--wm_window", type=int, default=8, help="autoregressive training window (steps)")
    g.add_argument("--wm_batches", type=int, default=8, help="world-model updates per iteration")
    g.add_argument("--wm_batch", type=int, default=2048)
    g.add_argument("--force_w", type=float, default=0.5, help="Huber loss weight for per-foot XYZ forces (100 N units)")
    g.add_argument("--contact_w", type=float, default=0.5, help="weight of the contact loss")
    g.add_argument("--lr", type=float, default=2e-4, help="learning rate of the world model and the critic")
    g.add_argument("--wm_opt", type=str, default="muon", choices=["adam", "muon"],
                   help="muon: Muon on the hidden weight matrices, Adam on the rest")

    g = p.add_argument_group("policy learning in imagination")
    g.add_argument("--horizon", type=int, default=32, help="imagined steps (20 ms each)")
    g.add_argument("--pi_batch", type=int, default=2048, help="imagined rollouts per policy update")
    g.add_argument("--pi_lr", type=float, default=2e-4)
    g.add_argument("--pi_opt", type=str, default="adam", choices=["adam", "muon"])
    g.add_argument("--muon_lr_mult", type=float, default=1.0, help="Muon learning rate = mult x Adam's (RMS-matched)")
    g.add_argument("--lr_decay_iters", type=int, default=100_000, help="cosine decay to 0.1 x the learning rates")
    g.add_argument("--gamma", type=float, default=0.99)
    g.add_argument("--lam", type=float, default=0.95, help="lambda of the critic targets")
    g.add_argument("--pg_event", type=float, default=0.3,
                   help="cut the gradient through the model at imagined touchdowns whose unsupported sole share exceeds "
                        "this (bootstrap from the critic there); 0 = plain H-step return + critic bootstrap")
    g.add_argument("--pg_lambda", type=float, default=0.0,
                   help="lambda of the policy objective at cut touchdowns; with --pg_event 0 and pg_lambda > 0 the "
                        "objective is the lambda-return everywhere")
    g.add_argument("--lr_coef", type=float, default=0.1, help="weight of the likelihood-ratio (advantage) term")
    g.add_argument("--imag_noise", type=float, default=0.2, help="action noise in imagination when --lr_coef > 0")
    g.add_argument("--imag_stand", type=float, default=0.1, help="share of imagined rollouts with a zero command")
    g.add_argument("--sym_coef", type=float, default=2.0, help="weight of the left/right mirror-consistency loss")
    g.add_argument("--critic_epochs", type=int, default=5)
    g.add_argument("--critic_minibatches", type=int, default=4)
    g.add_argument("--wm_only_iters", type=int, default=300, help="iterations that train only the world model")

    g = p.add_argument_group("perception")
    g.add_argument("--scan", type=str, default="foothold", choices=["foothold", "full"],
                   help="foothold: height patches around the FPM's footholds; full: the whole 1.6 x 1.0 m height scan "
                        "(implies --fpm 0)")
    g.add_argument("--fpm", type=int, default=1, help="0: fixed footholds under the base for the whole run")
    g.add_argument("--fpm_bootstrap", type=int, default=1500, help="iterations with fixed footholds before the FPM takes over")
    g.add_argument("--fpm_label_every", type=int, default=25, help="iterations between foothold-label refreshes")
    g.add_argument("--fpm_steps", type=int, default=8, help="FPM updates per iteration")
    g.add_argument("--fpm_batch", type=int, default=4096)

    g = p.add_argument_group("rewards and terminations")
    g.add_argument("--impact_n", type=float, help="single-foot mean force threshold in N (H1 ~660, G1 450)")
    g.add_argument("--w_impact", type=float, default=-1.0, help="penalty per 100 N over the per-foot threshold")
    g.add_argument("--w_edge", type=float, default=-0.5, help="penalty on loaded sole share at terrain edges")
    g.add_argument("--w_flat", type=float, default=-300.0, help="penalty on loaded sole gap variance (m^2)")
    g.add_argument("--lava_clear", type=float, default=0.05, help="end a step into a stepping-stone pit at this clearance (m); 0 disables")
    g.add_argument("--w_gait", type=float, default=0.25)
    g.add_argument("--w_foothold", type=float, default=-3.0, help="contact x (unsupported sole share + 1 - support field)")
    g.add_argument("--w_upright", type=float, default=0.25)
    g.add_argument("--w_pose", type=float, default=2.5, help="standing commands only")
    g.add_argument("--w_still", type=float, default=-1.0, help="standing commands: per foot out of contact")
    g.add_argument("--w_dev_waist", type=float, default=-1.0)
    g.add_argument("--w_dev_hip", type=float, default=-1.0)
    g.add_argument("--w_dev_arms", type=float, default=-0.1)
    g.add_argument("--w_reach", type=float, default=0.0,
                   help="per m of predicted foothold beyond reach_x / reach_y (root frame), gradient through the frozen FPM")
    g.add_argument("--reach_x", type=float, default=0.6)
    g.add_argument("--reach_y", type=float, default=0.3)
    g.add_argument("--term_hole", type=float, default=0.3,
                   help="terminate when the pelvis is less than this above the highest nearby terrain (m)")
    g.add_argument("--term_angle", type=float, default=0.7, help="imagined tilt termination (rad), the base env's limit")

    g = p.add_argument_group("heightmap")
    g.add_argument("--hm_res", type=float, default=0.04, help="heightmap resolution (m)")
    g.add_argument("--hm_exact", type=int, default=1,
                   help="1: the sole-support term uses nearest-node heights (bilinear values smear stone edges over a "
                        "cell, so a centred foot on a 20 cm stone would read as unsupported)")
    g.add_argument("--grad_blur", type=float, default=0.0,
                   help="std (m) of a Gaussian-blurred heightmap the lookup gradients come from; 0 = off")
    g.add_argument("--field_window", type=float, default=0.5, help="support field: neighbourhood for the local top (m)")
    g.add_argument("--field_hole", type=float, default=0.25, help="support field: deeper than this below the local top is a gap (m)")

    g = p.add_argument_group("speed")
    g.add_argument("--amp", type=str, default="bf16", choices=["none", "bf16"],
                   help="mixed precision; GPUs without native bf16 fall back to fp32")
    g.add_argument("--compile", type=int, default=1, help="torch.compile the update functions")
    g.add_argument("--cudagraphs", type=int, default=1, help="replay the world-model update as CUDA graphs")
    g.add_argument("--cg_imag", type=int, default=1, help="replay the imagination step as CUDA graphs")
    g.add_argument("--async_collect", type=int, default=1,
                   help="run the simulator in a thread, overlapping the updates (it acts with networks one iteration old)")
    g.add_argument("--async_after", type=int, default=1600, help="iteration from which the simulator overlaps the updates")
    g.add_argument("--vram_gb", type=float, default=22.0, help="GPU memory budget of the whole run (simulator + torch)")
    return p


# 解析参数并确定日志目录，选择完整高度扫描时自动关闭落脚点预测器。
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    cfg = parser.parse_args(argv)
    if cfg.impact_n is not None and (not math.isfinite(cfg.impact_n) or cfg.impact_n <= 0):
        parser.error("--impact_n must be finite and positive")
    if not math.isfinite(cfg.force_w) or cfg.force_w < 0:
        parser.error("--force_w must be finite and nonnegative")
    if cfg.log_dir is None:
        cfg.log_dir = os.path.join(REPO, "logs", time.strftime("%Y-%m-%d_%H-%M-%S"))
    cfg.log_dir = os.path.abspath(cfg.log_dir)
    if cfg.supervise_every:
        if (cfg.robot != "h1" or cfg.supervise_every < 1 or cfg.ckpt_every < 1 or cfg.log_every < 1
                or cfg.supervise_every % cfg.ckpt_every or cfg.supervise_every % cfg.log_every):
            raise ValueError("H1 supervision requires a positive multiple of checkpoint and logging intervals")
        cfg.quick_every = cfg.eval_every = 0
    if cfg.scan == "full":
        cfg.fpm = 0  # the policy sees the whole height grid: no foothold prediction
    return cfg
