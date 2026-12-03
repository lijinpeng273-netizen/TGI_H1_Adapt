"""Run the exported H1 controller with a head-mounted depth camera in Isaac Lab / PhysX."""
import argparse
import json
import math
import os
from contextlib import ExitStack
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--export-dir", required=True, type=Path, help="Directory containing exported/deploy.json")
parser.add_argument("--height-source", choices=("head-map", "head-frame", "oracle"), default="head-map")
parser.add_argument("--known-start-pad", action="store_true", help="Seed the measured, flat spawn patch")
parser.add_argument("--terrain", choices=("flat", "stairs"), default="stairs")
parser.add_argument("--step-height", type=float, default=0.15)
parser.add_argument("--speed", type=float, default=0.6)
parser.add_argument("--seconds", type=float, default=12.0)
parser.add_argument("--camera-urdf", type=Path, default=Path(__file__).resolve().parents[2] / "h1_data/h1.urdf")
parser.add_argument("--out", type=Path, help="JSON episode report")
parser.add_argument("--panel-video", type=Path, help="MP4 of Isaac head depth, map and query points")
parser.add_argument("--show-points", action="store_true", help="Draw the two 7 by 7 query windows in the viewport")
parser.add_argument("--scene-video-dir", type=Path, help="Record the Kit viewport, depth and map together when using --visualizer kit")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.seconds <= 0 or args.step_height <= 0:
    parser.error("seconds and step-height must be positive")
os.environ["FPM_PHYSICS"] = "physx"
os.environ["FPM_H1_FIXED"] = os.environ["FPM_PHYSX_SMALL"] = "1"
app = AppLauncher(args).app

import gymnasium as gym
import numpy as np
import torch
import trimesh
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from isaaclab.sensors import MultiMeshRayCasterCameraCfg, patterns
from isaaclab.terrains import SubTerrainBaseCfg, TerrainGeneratorCfg
from isaaclab.utils import configclass
from isaaclab_tasks.utils.hydra import resolve_task_config

import fpm.tasks  # register the H1 task
from tgi.deploy.controller import Controller, UnknownTerrainError
from tgi.deploy.elevation_map import CURRENT, HISTORY, UNKNOWN, RollingElevationMap
from tgi.deploy.head_perception import HeadPinhole, optical_mount
from tgi.deploy.map_display import COLORS, map_panel


@configclass
class CourseCfg(SubTerrainBaseCfg):
    rise: float = 0.15


def make_course(difficulty, cfg):
    length, width = cfg.size
    spawn = np.array([2.0, width / 2, 0.0])
    edges = [0.0] + ([spawn[0] + 1.5 + 0.35*k for k in range(8)] if cfg.rise else []) + [length]
    parts = []
    for level, (x0, x1) in enumerate(zip(edges, edges[1:])):
        top = level * cfg.rise
        mesh = trimesh.creation.box((x1-x0, width, top + 0.1))
        mesh.apply_translation(((x0+x1)/2, width/2, (top-0.1)/2))
        parts.append(mesh)
    return parts, spawn


def camera_cfg(cfg, intr):
    offset, rotation = optical_mount(args.camera_urdf)
    ground = cfg.scene.terrain.prim_path
    targets = [ground]
    usd = Usd.Stage.Open(str(cfg.scene.robot.spawn.usd_path))
    for link in usd.GetDefaultPrim().GetChildren():
        if link.GetName() == "torso_link" or not link.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        # Track rigid link frames so that the occluding geometry moves with PhysX.
        if any(child.IsA(UsdGeom.Mesh) for child in link.GetChildren()):
            path = f"{{ENV_REGEX_NS}}/Robot/{link.GetName()}"
            targets.append(MultiMeshRayCasterCameraCfg.RaycastTargetCfg(prim_expr=path))
    if len(targets) == 1:
        raise ValueError("No H1 visual meshes were found for camera self-occlusion")
    return MultiMeshRayCasterCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link", mesh_prim_paths=targets, update_mesh_ids=True,
        offset=MultiMeshRayCasterCameraCfg.OffsetCfg(pos=tuple(offset.tolist()),
            rot=tuple(Rotation.from_matrix(rotation).as_quat().tolist()), convention="ros"),
        pattern_cfg=patterns.PinholeCameraPatternCfg(width=intr.width, height=intr.height, focal_length=1.,
            horizontal_aperture=2*math.tan(math.radians(intr.fov_x/2)),
            vertical_aperture=2*math.tan(math.radians(intr.fov_y/2))),
        max_distance=intr.far, update_period=intr.period, data_types=["distance_to_image_plane"])


def configure(cfg, intr, ctl):
    cfg.scene.num_envs = 1
    cfg.seed = 0
    cfg.sim.device = args.device or "cuda:0"
    cfg.episode_length_s = max(args.seconds + 1., 4.)
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(size=(14., 8.), num_rows=1, num_cols=1,
        border_width=0., curriculum=False, sub_terrains={"course": CourseCfg(
            function=make_course, rise=args.step_height if args.terrain == "stairs" else 0.)})
    cfg.scene.terrain.max_init_terrain_level = 0
    cfg.curriculum.terrain_levels = None
    cfg.events.reset_base.params["pose_range"] = {}
    cfg.events.reset_base.params["velocity_range"] = {}
    cfg.events.reset_robot_joints.params.update(position_range=(1., 1.), velocity_range=(0., 0.))
    for group in (cfg.observations.policy, cfg.observations.critic):
        group.foothold_scan = None
    cfg.observations.critic.height_scan = None
    cfg.scene.head_camera = camera_cfg(cfg, intr)
    command = cfg.commands.base_velocity
    command.ranges.lin_vel_x = (args.speed, args.speed)
    command.ranges.lin_vel_y = command.ranges.ang_vel_z = (0., 0.)
    command.rel_standing_envs = command.rel_turning_envs = 0.
    command.debug_vis = False
    if tuple(cfg.actions.joint_pos.joint_names) != tuple(ctl.names) or not cfg.actions.joint_pos.preserve_order:
        raise ValueError("Action order is incompatible with the export")
    if not cfg.actions.joint_pos.use_default_offset or not np.isclose(cfg.actions.joint_pos.scale, ctl.scale):
        raise ValueError("Action offset or scale is incompatible with the export")
    cfg.viewer.origin_type = "asset_root"
    cfg.viewer.asset_name = "robot"
    cfg.viewer.eye = (-1.1, -3.5, 1.1)
    cfg.viewer.lookat = (0.25, 0., -0.15)
    cfg.viewer.resolution = (848, 480)


def cpu(proxy):
    return proxy.torch[0].detach().cpu().numpy().copy()


def episode(env, ctl, intr, stack):
    u = env.unwrapped
    env.reset(seed=0)
    robot, sensor = u.scene["robot"], u.scene["head_camera"]
    joints, names = robot.find_joints(ctl.names, preserve_order=True)
    if list(names) != list(ctl.names) or not np.allclose(cpu(robot.data.default_joint_pos)[joints], ctl.q0):
        raise ValueError("Simulated rest angles or joint order differs from deploy.json")
    dt = u.step_dt
    if not np.isclose(dt, ctl.cfg["control_dt"]):
        raise ValueError(f"Expected control period {ctl.cfg['control_dt']}, got {dt}")
    markers = None
    if args.show_points or args.scene_video_dir:
        import isaaclab.sim as sim_utils
        from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
        shapes = {name: sim_utils.SphereCfg(radius=.015, visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=tuple((color / 255).tolist()))) for name, color in
            zip(("unknown", "start", "history", "current"), COLORS)}
        markers = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/H1MapQueries", markers=shapes))
    grid = RollingElevationMap()
    origin = cpu(robot.data.root_pos_w)
    ground_z = float(u.scene.env_origins[0, 2].item())
    grid.recenter(origin[:2])
    if args.known_start_pad:
        grid.seed_pad(origin[:2], ground_z)

    def course_height(x, y):
        level = np.clip(1 + np.floor((np.asarray(x) - origin[0] - 1.5) / .35), 0, 8)
        return ground_z + (level * args.step_height if args.terrain == "stairs" else np.zeros_like(level))

    ctl.height_fn = course_height if args.height_source == "oracle" else (
        lambda x, y: grid.height_at(x, y, current_only=args.height_source == "head-frame"))
    cmd = np.array((args.speed, 0., 0.))
    totals = np.zeros(4, dtype=np.int64)
    errors = []
    frames = steps = 0
    reason = "time_limit"
    base = origin.copy()
    max_x = 0.
    viewport = scene_writer = None
    if args.scene_video_dir:
        import omni.kit.app
        extensions = omni.kit.app.get_app().get_extension_manager()
        extensions.set_extension_enabled_immediate("omni.replicator.core", True)
        viewport = next((v for v in u.sim.visualizers if v.cfg.visualizer_type == "kit"), None)
        if viewport is None:
            raise ValueError("Recording the native viewport requires --visualizer kit")
        args.scene_video_dir.mkdir(parents=True, exist_ok=True)
    if args.panel_video or viewport:
        import mediapy
    if args.panel_video:
        args.panel_video.parent.mkdir(parents=True, exist_ok=True)
        writer = stack.enter_context(mediapy.VideoWriter(str(args.panel_video), shape=(480, 336), fps=round(1/intr.period)))
    for tick in range(round(args.seconds / dt)):
        stamp = tick * dt
        data = robot.data
        base = cpu(data.root_pos_w)
        grid.recenter(base[:2])
        exposure = stamp + 1e-8 >= frames * intr.period
        if exposure:
            view = sensor.data
            depth = cpu(view.output["distance_to_image_plane"])[..., 0]
            ids = cpu(view.image_mesh_ids)[..., 0]
            points = intr.support_points(depth, ids == 0, cpu(view.pos_w), Rotation.from_quat(cpu(view.quat_w_ros)).as_matrix())
            grid.integrate(points, stamp)
            frames += 1
        try:
            ctl.step(base, np.roll(cpu(data.root_quat_w), 1), cpu(data.root_link_lin_vel_b),
                     cpu(data.root_link_ang_vel_b), cpu(data.joint_pos)[joints], cpu(data.joint_vel)[joints], cmd)
        except UnknownTerrainError:
            reason = "unknown_height"
        pts = ctl.vis["pts"]
        heights, kind = grid.query(pts)
        if args.height_source == "head-frame":
            kind = np.where(kind == CURRENT, kind, UNKNOWN).astype(np.uint8)
        counts = np.bincount(kind.ravel(), minlength=4)
        totals += counts
        seen = kind >= HISTORY
        if np.any(seen):
            errors.extend(abs(heights[seen] - course_height(*pts[seen].T)))
        if markers is not None:
            z = np.where(np.isfinite(heights) & (kind != UNKNOWN), heights, base[2] - ctl.spec.nominal_height)
            markers.visualize(translations=np.column_stack((pts.reshape(-1, 2), z.ravel()+.016)).astype(np.float32),
                              marker_indices=kind.ravel().astype(np.int32))
        if (args.panel_video or viewport) and (exposure or reason == "unknown_height"):
            label = "STOP: unknown terrain" if reason == "unknown_height" else f"Isaac Lab / PhysX   {args.height_source}"
            panel = map_panel(intr, grid, base[:2], stamp, pts, kind, counts, label)
            if args.panel_video:
                writer.add_image(np.asarray(panel))
            if viewport:
                from PIL import Image
                if not u.sim.is_rendering:
                    u.sim.forward()
                    if viewport.supports_markers():
                        u.sim.vis_marker_registry.dispatch_callbacks()
                rgb = viewport.render_rgb_array()
                if rgb is None:
                    raise RuntimeError("Kit viewport returned no RGB frame")
                scene = Image.fromarray(np.asarray(rgb, dtype=np.uint8)[..., :3])
                width = 2 * round(240 * scene.width / scene.height)
                scene = scene.resize((width, 480), Image.Resampling.BILINEAR)
                frame = np.concatenate((np.asarray(scene), np.asarray(panel)), axis=1)
                if scene_writer is None:
                    scene_writer = stack.enter_context(mediapy.VideoWriter(str(args.scene_video_dir / "isaac_h1.mp4"),
                        shape=frame.shape[:2], fps=round(1 / intr.period)))
                scene_writer.add_image(frame)
        if reason == "unknown_height":
            break
        action = torch.as_tensor(ctl.a_prev, device=u.device, dtype=torch.float32).unsqueeze(0)
        _, _, terminated, truncated, _ = env.step(action)
        steps += 1
        if bool(terminated[0]) or bool(truncated[0]):
            reason = "terminated" if bool(terminated[0]) else "timeout"
            break  # gym has auto-reset; keep the last observed pose of this episode
        base = cpu(data.root_pos_w)
        max_x = max(max_x, float(base[0] - origin[0]))
    course_z = float(course_height(*base[:2]))
    return dict(backend="Isaac Lab / PhysX", height_source=args.height_source, known_start_pad=args.known_start_pad,
        terrain=args.terrain, command_mps=args.speed, stop_reason=reason, control_steps=steps, seconds=steps*dt,
        camera_frames=frames, dist_x_m=float(base[0]-origin[0]), max_dist_x_m=max_x, root_z_m=float(base[2]),
        course_height_m=course_z-ground_z, crossed=bool(args.terrain == "stairs" and reason == "time_limit" and
            base[0]-origin[0] >= 1.5+7*.35 and np.isclose(course_z-ground_z, 8*args.step_height)),
        source_counts=dict(zip(("unknown", "prior", "history", "current"),totals.tolist())),
        measured_height_error_p95_m=float(np.percentile(errors,95)) if errors else None,
        measured_height_error_max_m=float(max(errors)) if errors else None)


ctl = Controller(str(args.export_dir))
if ctl.cfg.get("robot") != "h1" or ctl.cfg.get("scan") != "foothold":
    raise ValueError("Select an exported H1 foothold policy")
intr = HeadPinhole()
cfg, _ = resolve_task_config("FPM-H1-Play-v0", "rsl_rl_cfg_entry_point", overrides=[])
configure(cfg, intr, ctl)
with ExitStack() as stack:
    env = gym.make("FPM-H1-Play-v0", cfg=cfg)
    stack.callback(env.close)
    with torch.inference_mode():
        report = episode(env, ctl, intr, stack)
print(json.dumps(report, indent=2), flush=True)
if args.out:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2)+"\n")
app.close()
