# 在独立的 MuJoCo 场景中检验导出的机器人控制器。脚本构造不同地形，模拟执行延迟与关节控制，按地形报告存活率和通过率。

"""Sim-to-sim courses for an exported controller in plain MuJoCo with the model named in its deployment manifest.

Own 500 Hz PD loop, actuation latency, ONNX inference and ray-cast perception. Courses (``--terrains``): flat,
``stairs:rise``, ``blocks:max_height``, ``stones:gap[:size]``, ``fpmstones:difficulty``, ``drop:h``, ``pit:h``,
``noise:h[:cell]``, ``slope``. A course is crossed if the robot is upright and past it.

    python scripts/sim2sim.py --export_dir logs/<run>/export_100000 --terrains stairs:0.20 fpmstones:0.6 --repeats 2
"""

from __future__ import annotations

import argparse
import json
import math
import os
from contextlib import ExitStack
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

from tgi.robot import get_robot
from tgi.deploy.controller import Controller, UnknownTerrainError
from tgi.env.terrains import stone_rects

TERRAIN_GROUP = 5  # H1 visual meshes use group 2 and collision meshes use group 3.


# 在所选机器人场景中按参数添加楼梯、踏脚石、坑等地形，编译成以 2 毫秒为物理步长的模型。
def build_model(terrain: str, seed: int = 0, robot: str = "g1") -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(get_robot(robot).scene))
    for g in spec.worldbody.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            g.group = TERRAIN_GROUP
    rng = np.random.default_rng(seed)

    # 按中心和半尺寸加入长方体，并将其标为地形以供射线查询。
    def box(x, y, z, sx, sy, sz, shade=0.0):
        g = spec.worldbody.add_geom()
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos = [x, y, z]
        g.size = [sx, sy, sz]
        g.group = TERRAIN_GROUP
        g.rgba = [0.55 - shade, 0.48 - shade, 0.42 - shade, 1]

    if terrain.startswith("stairs"):  # 'stairs[:rise]': 8 steps up (35 cm run) onto a long plateau
        h = float(terrain.split(":")[1]) if ":" in terrain else 0.10
        w, x0, x_far = 0.35, 1.5, 40.0
        for k in range(8):
            xk = x0 + k * w
            box((xk + x_far) / 2, 0, (k + 1) * h / 2, (x_far - xk) / 2, 5.0, (k + 1) * h / 2, 0.15 * (k % 2))
    elif terrain.startswith("blocks"):  # 'blocks[:max_height]': random stepping blocks, heights U[0.2, 1] * max
        hmax = float(terrain.split(":")[1]) if ":" in terrain else 0.10
        for _ in range(120):
            x, y = rng.uniform(0.6, 8.0), rng.uniform(-2.0, 2.0)
            hz = rng.uniform(0.2 * hmax, hmax)
            box(x, y, hz / 2, rng.uniform(0.15, 0.4), rng.uniform(0.15, 0.4), hz / 2, 0.25 * hz / hmax)
    elif terrain.startswith("stones"):  # 'stones:gap': platform, 0.35 m stones over a 0.5 m deep pit, platform
        parts = terrain.split(":")  # 'stones:gap[:size]'
        gap = float(parts[1]) if len(parts) > 1 else 0.15
        top, size = 0.5, float(parts[2]) if len(parts) > 2 else 0.35
        box(-8.5, 0, top / 2, 10.0, 5.0, top / 2)  # start platform x < 1.5
        x = 1.5 + gap + size / 2
        while x < 6.0:
            for y in np.arange(-1.5, 1.51, size + gap):
                dz = rng.uniform(-0.03, 0.03)
                box(x + rng.uniform(-0.03, 0.03), y, (top + dz) / 2, size / 2, size / 2, (top + dz) / 2, 0.1)
            x += size + gap
        box(x - size / 2 + gap + 10.0, 0, top / 2, 10.0, 5.0, top / 2)  # landing platform
    elif terrain.startswith("fpmstones"):  # 'fpmstones:difficulty': the base env's training stones (0.1 m pixels) over a 0.5 m pit
        d = float(terrain.split(":")[1]) if ":" in terrain else 0.5
        top = 0.5
        box(-8.5, 0, top / 2, 10.0, 5.0, top / 2)  # start platform x < 1.5
        for x0, x1, y0, y1, dz in stone_rects(d, (4.5, 4.0), rng, res=0.1):
            box(1.5 + (x0 + x1) / 2, -2.0 + (y0 + y1) / 2, (top + dz) / 2, (x1 - x0) / 2, (y1 - y0) / 2, (top + dz) / 2, 0.1)
        box(6.0 + 10.0, 0, top / 2, 10.0, 5.0, top / 2)  # landing platform
    elif terrain.startswith("noise"):  # 'noise:h[:cell]': uniform height noise U[0, h] in 2 cm steps on cell x cell
        parts = terrain.split(":")  # tiles for x in [1, 8]
        h, cell = float(parts[1]), float(parts[2]) if len(parts) > 2 else 0.1
        for x in np.arange(1.0, 8.0, cell):
            for y in np.arange(-1.0, 1.0, cell):
                hz = max(round(rng.uniform(0, h) / 0.02) * 0.02, 0.005)
                box(x + cell / 2, y + cell / 2, hz / 2, cell / 2, cell / 2, hz / 2, 0.2 * hz / max(h, 1e-6))
    elif terrain.startswith("drop"):  # 'drop:h': start on a raised platform (x < 1.5), step down to the ground
        h = float(terrain.split(":")[1]) if ":" in terrain else 0.15
        box(-8.5, 0, h / 2, 10.0, 5.0, h / 2)
    elif terrain.startswith("pit"):  # 'pit:h': start in a 2 x 2 m pit h deep, step up out of it and walk on
        h = float(terrain.split(":")[1]) if ":" in terrain else 0.20
        box(11.0, 0, h / 2, 10.0, 11.0, h / 2)  # x > 1
        box(-11.0, 0, h / 2, 10.0, 11.0, h / 2)  # x < -1
        box(0, 6.0, h / 2, 1.0, 5.0, h / 2)  # |x| < 1, y > 1
        box(0, -6.0, h / 2, 1.0, 5.0, h / 2)
    elif terrain == "slope":  # 10 deg ramp from x=1 to x=5, then a plateau
        ang, L = math.radians(10), 4.0
        top = L * math.tan(ang)
        g = spec.worldbody.add_geom()
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        half = L / (2 * math.cos(ang))
        g.size = [half, 5.0, 0.05]
        g.pos = [1.0 + L / 2 + 0.05 * math.sin(ang), 0, top / 2 - 0.05 * math.cos(ang)]
        g.quat = [math.cos(-ang / 2), 0, math.sin(-ang / 2), 0]
        g.group = TERRAIN_GROUP
        box(5.0 + 20.0, 0, top / 2, 20.0, 5.0, top / 2)
    m = spec.compile()
    if np.any((m.geom_bodyid != 0) & (m.geom_group == TERRAIN_GROUP)):
        raise ValueError("A robot geom occupies the reserved terrain ray group")
    m.opt.timestep = 0.002
    return m


# 从旋转矩阵中提取绕世界竖直轴的航向角。
def yaw_of(R):
    return math.atan2(R[1, 0], R[0, 0])


class SimController:
    """Wraps the deployable Controller: reads the MuJoCo state like the robot's estimator would."""

    # 把 MuJoCo 地形射线查询接到导出的控制器，并建立关节状态和执行器下标映射。
    def __init__(self, run_dir: str, m: mujoco.MjModel, d: mujoco.MjData, rng, noise: bool):
        gg = np.zeros(6, np.uint8)
        gg[TERRAIN_GROUP] = 1
        gid = np.zeros(1, np.int32)

        # 在给定平面坐标向下发射射线，返回命中的地形高度。
        def height_at(x, y):
            dist = mujoco.mj_ray(m, d, np.array([x, y, 10.0]), np.array([0, 0, -1.0]), gg, 1, -1, gid)
            return 10.0 - dist if dist >= 0 else -1.0

        self.height_at = height_at
        self.c = Controller(run_dir, height_at, rng if noise else None)
        self.cfg = self.c.cfg
        names = self.c.names
        self.qadr = [m.jnt_qposadr[m.joint(j).id] for j in names]
        self.vadr = [m.jnt_dofadr[m.joint(j).id] for j in names]
        motors = [np.flatnonzero((m.actuator_trnid[:, 0] == m.joint(n).id) &
                                 (m.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)) for n in names]
        if any(len(ids) != 1 for ids in motors):
            raise ValueError("Each commanded hinge must have exactly one joint actuator")
        self.act = [int(ids[0]) for ids in motors]
        self.kp, self.kd, self.eff, self.q0 = self.c.kp, self.c.kd, self.c.eff, self.c.q0

    # 提供最近一个控制周期的落点采样位置和地面高度，供渲染使用。
    @property
    def vis(self):
        return self.c.vis

    # 从 MuJoCo 读取机身速度、姿态和关节状态，调用控制器计算本周期的关节目标。
    def act_(self, m, d, cmd, rng, noise):
        R = d.xmat[1].reshape(3, 3)
        return self.c.step(d.qpos[0:3].copy(), d.qpos[3:7].copy(), R.T @ d.qvel[0:3], d.qvel[3:6].copy(),
                           d.qpos[self.qadr].copy(), d.qvel[self.vadr].copy(), np.asarray(cmd, dtype=np.float64))


# 将归一化的高度值映射成绘制地形采样点所用的颜色。
def _cmap(t):
    """t in [0, 1] -> rgb in [0, 1] (viridis)."""
    import matplotlib

    return np.array(matplotlib.colormaps["viridis"](float(np.clip(t, 0, 1)))[:3])


# 用颜色表示采样高度，并标出左右脚各自 7×7 扫描窗口的中心。
def draw_perception(scn, vis, rng_h: float = 0.25):
    """3D overlay: FPM footholds (large spheres) and the 7x7 height samples the policy reads."""
    if vis is None:
        return
    for f in range(2):
        pts, hz = vis["pts"][f], vis["hz"][f]
        hc = hz[len(hz) // 2]
        for (x, y), h in zip(pts, hz):
            if scn.ngeom >= scn.maxgeom:
                return
            c = _cmap((h - hc + rng_h) / (2 * rng_h))  # 3D markers: height relative to the foothold
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.011, 0, 0]),
                                np.array([x, y, h + 0.008]), np.eye(3).flatten(), np.append(c, 0.95).astype(np.float32))
            scn.ngeom += 1
        x, y = pts[len(pts) // 2]
        col = np.array([0.1, 0.9, 0.2, 0.9] if f == 0 else [0.95, 0.2, 0.9, 0.9], np.float32)
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([0.04, 0.004, 0]),
                            np.array([x, y, hc + 0.012]), np.eye(3).flatten(), col)
        scn.ngeom += 1


# 运行一个回合，在每个物理子步按延迟后的目标计算 PD 力矩，记录存活、位移和指令跟踪误差。
def robot_for_export(export_dir):
    with open(os.path.join(export_dir, "exported", "deploy.json")) as f:
        return get_robot(json.load(f).get("robot", "g1"))


def reset_on_terrain(m, d, ctl):
    spec = ctl.c.spec
    if spec.name == "h1":
        mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    d.qpos[3:7] = [1., 0., 0., 0.]
    d.qpos[ctl.qadr] = ctl.q0
    mujoco.mj_forward(m, d)
    ground = ctl.height_at(*d.qpos[:2])
    d.qpos[2] = ground + (spec.nominal_height if spec.name == "h1" else 0.80)
    mujoco.mj_forward(m, d)
    return ground


def run_episode(job, *, replay=None):
    export_dir, terrain, cmd, seconds, latency, push, seed, noise = job[:8]
    video = job[8] if len(job) > 8 else None
    frames, renderer, cam = [], None, None
    if video:
        renderer = None  # created after the model below
    rng = np.random.default_rng(seed)
    spec = robot_for_export(export_dir)
    m = build_model(terrain, seed, spec.name)
    d = mujoco.MjData(m)
    ctl = SimController(export_dir, m, d, rng, noise)
    spawn_surface = reset_on_terrain(m, d, ctl)
    n_sub = int(round(ctl.cfg["control_dt"] / m.opt.timestep))
    lat_sub = int(round(latency / m.opt.timestep))
    target = ctl.q0.copy()
    pending = []  # (apply_at_substep, target)
    errs, wz_errs, alive, k = [], [], True, 0
    waist_yaw, torso_rel_yaw = [], []
    wy_adr = m.jnt_qposadr[m.joint(spec.waist).id]
    torso_id = m.body("torso_link").id
    steps = int(seconds / ctl.cfg["control_dt"])
    x0 = d.qpos[0]
    if video:
        renderer = mujoco.Renderer(m, 480, 640)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = 1
        cam.distance, cam.elevation, cam.azimuth = 3.2, -22.0, 125.0
    heading_hold = terrain != "flat"  # terrain courses: operator keeps the heading (mjlab heading command, k=0.5)
    with ExitStack() as stack:
        if replay:
            replay.attach(m, d, ctl, terrain, spawn_surface, stack)
        for t in range(steps):
            c = np.array(cmd, dtype=np.float64)
            if heading_hold:
                yaw = yaw_of(d.xmat[1].reshape(3, 3))
                c[2] = float(np.clip(0.5 * math.remainder(0.0 - yaw, 2 * math.pi), -1.0, 1.0))
            if replay:
                if replay.display and replay.display.window and not replay.display.window.is_running():
                    replay.stop_reason = "window_closed"
                    break
                replay.sense(d)
            try:
                action = ctl.act_(m, d, c, rng, noise)
            except UnknownTerrainError:
                if replay is None:
                    raise
                replay.stop_reason = "unknown_height"
                replay.observe(d, t, stopped=True)
                break
            if replay:
                replay.observe(d, t)
            pending.append((k + lat_sub, action))
            if push and t > 0 and t % 150 == 0:
                d.qvel[0:2] += rng.uniform(-0.5, 0.5, 2)
            for _ in range(n_sub):
                while pending and pending[0][0] <= k:
                    target = pending.pop(0)[1]
                q, qd = d.qpos[ctl.qadr], d.qvel[ctl.vadr]
                tau = np.clip(ctl.kp * (target - q) - ctl.kd * qd, -ctl.eff, ctl.eff)
                d.ctrl[ctl.act] = tau
                mujoco.mj_step(m, d)
                k += 1
            if video and t % 2 == 0:
                renderer.update_scene(d, cam)
                vis = getattr(ctl, "vis", None)
                draw_perception(renderer.scene, vis)
                frames.append(renderer.render())
            R = d.xmat[1].reshape(3, 3)
            if spec.name == "h1":
                ground = ctl.height_at(*d.qpos[:2])
                low = d.qpos[2] - ground < ctl.cfg.get("term_height", 0.3)
                in_pit = "stones" in terrain and d.qpos[2] < spawn_surface + 0.55 * spec.nominal_height
                fallen = R[2, 2] < math.cos(ctl.cfg.get("term_angle", 0.7)) or low or in_pit
            else:
                fallen = (R[2, 2] < math.cos(math.radians(70)) or (terrain == "flat" and d.qpos[2] < 0.35)
                          or ("stones" in terrain and d.qpos[2] < 0.75))
            if fallen:
                if replay:
                    replay.stop_reason = "fall"
                alive = False
                break
            if t > 50:
                vb = R.T @ d.qvel[0:3]
                errs.append(np.linalg.norm(vb[:2] - cmd[:2]))
                waist_yaw.append(d.qpos[wy_adr])
                torso_rel_yaw.append(math.remainder(yaw_of(d.xmat[torso_id].reshape(3, 3)) - yaw_of(R), 2 * math.pi))
                wz_errs.append(abs(d.qvel[5] - c[2]))
    if video:
        import mediapy

        mediapy.write_video(video, frames, fps=int(round(1 / (2 * ctl.cfg["control_dt"]))))
    result = {"terrain": terrain, "seed": seed, "robot": spec.name, "ground_z": ctl.height_at(*d.qpos[:2]), "cmd": list(cmd), "alive": alive, "t": t * ctl.cfg["control_dt"],
            "lin_err": float(np.mean(errs)) if errs else float("nan"), "yaw_err": float(np.mean(wz_errs)) if wz_errs else float("nan"),
            "dist_x": float(d.qpos[0] - x0), "y": float(d.qpos[1]), "z": float(d.qpos[2]),
            "waist_yaw_mean": float(np.mean(waist_yaw)) if waist_yaw else float("nan"),
            "torso_rel_yaw_mean": float(np.mean(torso_rel_yaw)) if torso_rel_yaw else float("nan")}  # fmt: skip


    if replay:
        result.update(replay.summary(), elapsed_s=float(d.time))
        result = {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in result.items()}
    return result


# 按地形、指令和种子组织并行评测，汇总各地形表现，也可单独录制一个回合。
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export_dir", required=True, help="scripts/export.py output dir (contains exported/)")
    ap.add_argument("--terrains", nargs="+", default=["flat"])
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--latency", type=float, default=0.02)
    ap.add_argument("--push", type=int, default=0)
    ap.add_argument("--noise", type=int, default=1)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=1, help="repeat each course with new seeds")
    ap.add_argument("--out", default=None)
    ap.add_argument("--video", default=None, help="render one episode (first terrain, cmd --video_cmd) to this mp4")
    ap.add_argument("--video_cmd", type=float, nargs=3, default=[0.6, 0.0, 0.0])
    ap.add_argument("--video_seed", type=int, default=0)
    ap.add_argument("--height-source", choices=("oracle", "head-frame", "head-map"),
                    help="single H1 replay with terrain reference, latest head depth, or rolling elevation map")
    ap.add_argument("--known-start-pad", action="store_true", help="seed only the surveyed flat launch rectangle")
    ap.add_argument("--viewer", action="store_true", help="open the interactive H1 perception overlay")
    ap.add_argument("--camera-urdf", help="H1 URDF with the D435 left imager mounting joint")
    a = ap.parse_args()
    if a.height_source or a.viewer or a.known_start_pad or a.camera_urdf:
        from h1_depth_replay import HeadMapReplay
        if a.seconds < 0.02 or not math.isfinite(a.seconds) or len(a.terrains) != 1:
            ap.error("H1 perception replay needs one terrain and at least one control tick")
        source = a.height_source or "head-map"
        if a.known_start_pad and source == "head-frame":
            ap.error("head-frame uses only the latest exposure; omit --known-start-pad")
        for output in (a.video, a.out):
            if output:
                Path(output).parent.mkdir(parents=True, exist_ok=True)
        replay = HeadMapReplay(source, a.known_start_pad, a.viewer, a.video, a.camera_urdf)
        result = run_episode((a.export_dir, a.terrains[0], tuple(a.video_cmd), a.seconds,
                              a.latency, a.push, a.video_seed, bool(a.noise)), replay=replay)
        if a.out:
            Path(a.out).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    if a.video:
        print(run_episode((a.export_dir, a.terrains[0], tuple(a.video_cmd), a.seconds, a.latency, a.push, a.video_seed, bool(a.noise), a.video)))
        return
    fwd = [(vx, 0.0, 0.0) for vx in (0.4, 0.6, 0.8, 1.0)] * 2
    cmds = {
        "flat": [(vx, vy, wz) for vx in (-0.5, 0.0, 0.5, 1.0) for vy in (0.0, 0.4) for wz in (0.0, 0.5)],
        "stairs": [(vx, 0.0, 0.0) for vx in (0.4, 0.6, 0.8, 1.0)] * 2,
        "stairs:0.05": [(vx, 0.0, 0.0) for vx in (0.4, 0.6, 0.8, 1.0)] * 2,
        "stairs:0.075": [(vx, 0.0, 0.0) for vx in (0.4, 0.6, 0.8, 1.0)] * 2,
        "blocks": [(vx, 0.0, 0.0) for vx in (0.4, 0.6, 0.8, 1.0)] * 2,
        "slope": [(vx, 0.0, 0.0) for vx in (0.4, 0.6, 0.8, 1.0)] * 2,
    }
    jobs = []
    for terr in a.terrains:
        for r in range(a.repeats):
            for i, c in enumerate(cmds.get(terr, fwd)):
                jobs.append((a.export_dir, terr, c, a.seconds, a.latency, a.push, 1000 * r + i, bool(a.noise)))
    with Pool(a.workers) as pool:
        res = pool.map(run_episode, jobs)
    # 结合存活状态与该地形的终点判据，判断本回合是否通过障碍。
    def crossed(x):
        t = x["terrain"]
        h = float(t.split(":")[1]) if ":" in t else 0.10
        if t.startswith("stairs") and x["robot"] == "h1":
            return x["alive"] and x["dist_x"] >= 1.5 + 7*0.35 and x["ground_z"] >= 8*h - 1e-4
        if "stones" in t and x["robot"] == "h1":
            return x["alive"] and x["dist_x"] > 6.5 and x["ground_z"] >= 0.5 - 1e-4
        if t.startswith("stairs"):
            return x["alive"] and x["z"] > 8 * h + 0.5  # on the plateau
        if t.startswith("blocks"):
            return x["alive"] and x["dist_x"] > 8.5  # past the block field
        if t == "slope":
            return x["alive"] and x["dist_x"] > 5.5
        if "stones" in t:
            return x["alive"] and x["dist_x"] > 6.5 and x["z"] > 1.0  # reached the landing platform
        if t.startswith("drop"):
            return x["alive"] and x["dist_x"] > 3.0  # stepped down and walked on
        if t.startswith("pit"):
            return x["alive"] and x["dist_x"] > 3.0  # stepped out (rim at x = 1) and walked on
        if t.startswith("noise"):
            return x["alive"] and x["dist_x"] > 7.5  # past the noise field
        return x["alive"]

    summary = {}
    for terr in a.terrains:
        r = [x for x in res if x["terrain"] == terr]
        summary[terr] = {"episodes": len(r), "survival": float(np.mean([x["alive"] for x in r])),
                         "crossed": float(np.mean([crossed(x) for x in r])),
                         "waist_yaw_mean": float(np.nanmean([x["waist_yaw_mean"] for x in r])),
                         "abs_waist_yaw_mean": float(np.nanmean([abs(x["waist_yaw_mean"]) for x in r])),
                         "lin_err": float(np.nanmean([x["lin_err"] for x in r])),
                         "yaw_err": float(np.nanmean([x["yaw_err"] for x in r])),
                         "mean_dist_x": float(np.mean([x["dist_x"] for x in r]))}  # fmt: skip
    for x in res:
        if not x["alive"]:
            print("FAIL", x)
    print(json.dumps(summary, indent=1))
    if a.out:
        json.dump({"summary": summary, "episodes": res, "args": vars(a)}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
