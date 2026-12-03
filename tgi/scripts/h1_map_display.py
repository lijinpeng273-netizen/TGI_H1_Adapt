"""MuJoCo viewer overlay and video of the depth frame and local elevation map."""
import shutil
import threading
import time

import mujoco
import numpy as np

from tgi.deploy.elevation_map import CURRENT, HISTORY, PRIOR, UNKNOWN


from tgi.deploy.map_display import COLORS, map_panel


def markers(scene, xy, z, source, radius):
    for (x, y), height, kind in zip(xy, z, source):
        if scene.ngeom >= scene.maxgeom:
            break
        color = np.r_[COLORS[kind] / 255., 0.92].astype(np.float32)
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([radius, 0., 0.]), np.array([x, y, height + radius]),
                            np.eye(3).ravel(), color)
        scene.ngeom += 1


class MapDisplay:
    def __init__(self, model, data, replay, stack):
        self.replay = replay
        self.window = self.renderer = None
        self.start = time.monotonic()
        self.cam = mujoco.MjvCamera()
        self.option = mujoco.MjvOption()
        self.configure(self.cam, self.option, model, data)
        if replay.viewer:
            from mujoco.viewer import launch_passive
            threads = set(threading.enumerate())
            self.window = launch_passive(model, data, show_left_ui=False, show_right_ui=False)
            for thread in threading.enumerate():
                if thread not in threads and thread.name.endswith(" (_launch_internal)"):
                    stack.callback(thread.join)
            stack.enter_context(self.window)
            with self.window.lock():
                self.configure(self.window.cam, self.window.opt, model, data)
        if replay.video:
            self.renderer = stack.enter_context(mujoco.Renderer(model, 480, 640))
            fps = round(1 / (2 * replay.ctl.cfg["control_dt"]))
            if shutil.which("ffmpeg"):
                import mediapy
                writer = stack.enter_context(mediapy.VideoWriter(replay.video, shape=(480, 976), fps=fps))
                self.write_frame = writer.add_image
            else:
                import cv2
                writer = cv2.VideoWriter(str(replay.video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (976, 480))
                if not writer.isOpened():
                    raise RuntimeError("Could not open the MP4 encoder. Put ffmpeg on PATH.")
                stack.callback(writer.release)
                self.write_frame = lambda rgb: writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    @staticmethod
    def configure(cam, option, model, data):
        option.geomgroup[5] = 1
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = model.body("pelvis").id
        cam.lookat[:] = data.xpos[cam.trackbodyid]
        cam.distance, cam.elevation, cam.azimuth = 3.25, -19., 110.

    def draw(self, data, pts, z, source, counts):
        grid = self.replay.grid
        ix, iy = np.mgrid[0:grid.shape[0]:5, 0:grid.shape[1]:5]
        xy = (np.stack((ix, iy), -1) + grid.origin + 0.5) * grid.res
        mz, kinds = grid.query(xy)
        seen = kinds != UNKNOWN
        # Red markers have no elevation estimate; draw them at the nominal foot level.
        qz = np.where(np.isfinite(z), z + .012, data.qpos[2] - self.replay.ctl.c.spec.nominal_height + .04)

        def overlay(scene):
            markers(scene, xy[seen], mz[seen], kinds[seen], .008)
            markers(scene, pts.reshape(-1, 2), qz.ravel(), source.ravel(), .016)

        label = "STOP: unknown terrain" if self.replay.stop_reason == "unknown_height" else self.replay.source
        panel = map_panel(self.replay.camera, grid, data.qpos[:2], data.time, pts, source, counts, label)
        if self.window:
            with self.window.lock():
                self.window.user_scn.ngeom = 0
                overlay(self.window.user_scn)
            if hasattr(self.window, "set_texts"):
                self.window.set_texts((None, None, f"{self.replay.source}   t={data.time:.2f} s",
                    f"Current {counts[CURRENT]}   Memory {counts[HISTORY]}   Start {counts[PRIOR]}   Unknown {counts[UNKNOWN]}"))
            viewport = self.window.viewport
            scale = min(1., max(0., viewport.width / 1050), max(0., viewport.height / 500))
            if scale > 0.2 and hasattr(self.window, "set_images"):
                w, h = round(panel.width * scale), round(panel.height * scale)
                rect = mujoco.MjrRect(max(0, viewport.width - w), max(0, viewport.height - h), w, h)
                self.window.set_images((rect, np.asarray(panel.resize((w, h)))))
            self.window.sync()
            delay = self.start + data.time - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        if self.renderer:
            self.renderer.update_scene(data, self.cam, scene_option=self.option)
            overlay(self.renderer.scene)
            frame = np.concatenate((self.renderer.render(), np.asarray(panel)), axis=1)
            self.write_frame(frame)
            if self.replay.stop_reason == "unknown_height":
                for _ in range(24):
                    self.write_frame(frame)
