"""H1 pinhole depth and closed-loop replay using the exported foothold policy."""
from contextlib import ExitStack
from pathlib import Path

import mujoco
import numpy as np

from tgi.deploy.head_perception import HeadPinhole, optical_mount
from tgi.deploy.elevation_map import CURRENT, HISTORY, UNKNOWN, RollingElevationMap


class HeadDepthCamera(HeadPinhole):
    def __init__(self, model, urdf):
        super().__init__()
        self.offset, self.rotation = optical_mount(urdf)
        self.body = model.body("torso_link").id
        self.model = model
        rays = self.optical_rays.reshape(-1, 3)
        self.ray_length = np.linalg.norm(rays, axis=1)
        self.directions = rays / self.ray_length[:, None]
        self.ids = np.empty(len(rays), dtype=np.int32)
        self.dist = np.empty(len(rays))
        self.groups = np.array([1, 1, 1, 0, 1, 1], dtype=np.uint8)

    def capture(self, data):
        body_rot = data.xmat[self.body].reshape(3, 3)
        origin = data.xpos[self.body] + body_rot @ self.offset
        rays = np.ascontiguousarray(self.directions @ (body_rot @ self.rotation).T)
        # The torso visual mesh encloses the imager and has no lens opening.
        # Exclude its mounting body, while limbs and the terrain still occlude.
        mujoco.mj_multiRay(self.model, data, origin, rays.ravel(), self.groups, True, self.body,
                           self.ids, self.dist, None, len(rays), 5.0)
        shape = (self.height, self.width)
        z = np.where(self.ids >= 0, self.dist / self.ray_length, np.nan).reshape(shape)
        terrain = self.model.geom_bodyid[np.maximum(self.ids, 0)].reshape(shape) == 0
        return self.support_points(z, terrain, origin, body_rot @ self.rotation)


class HeadMapReplay:
    def __init__(self, source, seed_pad, viewer, video, camera_urdf):
        self.source, self.seed_pad = source, seed_pad
        self.viewer, self.video = viewer, video
        self.urdf = camera_urdf or Path(__file__).resolve().parents[2] / "h1_data/h1.urdf"
        self.grid = RollingElevationMap()
        self.totals = np.zeros(4, dtype=np.int64)
        self.errors = []
        self.frames = 0
        self.next_capture = 0.
        self.stop_reason = "time_limit"
        self.display = None

    def attach(self, model, data, ctl, terrain, pad_z, stack: ExitStack):
        if ctl.cfg.get("robot") != "h1" or ctl.cfg.get("scan") != "foothold":
            raise ValueError("Head-camera replay requires an H1 foothold-scan export")
        self.ctl = ctl
        self.camera = HeadDepthCamera(model, self.urdf)
        self.grid.recenter(data.qpos[:2])
        if self.seed_pad:
            # These course builders define a level spawn patch covering this rectangle.
            if terrain.split(":")[0] not in ("stairs", "flat", "pit", "slope", "noise", "stones", "fpmstones", "drop"):
                raise ValueError("A known flat start pad is not defined for this terrain")
            self.grid.seed_pad(data.qpos[:2], pad_z)
        if self.source != "oracle":
            ctl.c.height_fn = self.height_at
        if self.video or self.viewer:
            from h1_map_display import MapDisplay
            self.display = MapDisplay(model, data, self, stack)

    def height_at(self, x, y):
        return self.grid.height_at(x, y, current_only=self.source == "head-frame")

    def sense(self, data):
        self.grid.recenter(data.qpos[:2])
        if data.time + 1e-8 >= self.next_capture:
            self.grid.integrate(self.camera.capture(data), data.time)
            self.frames += 1
            self.next_capture = self.frames * self.camera.period

    def observe(self, data, tick, stopped=False):
        pts = self.ctl.c.vis["pts"]
        z, source = self.grid.query(pts)
        if self.source == "head-frame":
            source = np.where(source == CURRENT, source, UNKNOWN).astype(np.uint8)
            z = np.where(source == CURRENT, z, np.nan)
        counts = np.bincount(source.ravel(), minlength=4)
        self.totals += counts
        # Downward rays are a metric only. The policy callback above reads the grid.
        sampled = source >= HISTORY
        if sampled.any():
            truth = np.array([self.ctl.height_at(x, y) for x, y in pts[sampled]])
            self.errors.extend(abs(z[sampled] - truth))
        if self.display and (tick % 2 == 0 or stopped):
            self.display.draw(data, pts, z, source, counts)

    def summary(self):
        return {"height_source": self.source, "known_start_pad": self.seed_pad,
                "stop_reason": self.stop_reason, "camera_frames": self.frames,
                "source_counts": dict(zip(("unknown", "prior", "history", "current"), self.totals.tolist())),
                "measured_height_error_max_m": float(max(self.errors)) if self.errors else None,
                "measured_height_error_over_25mm": int(np.count_nonzero(np.asarray(self.errors) > .025)),
                "measured_height_error_p95_m": float(np.percentile(self.errors, 95)) if self.errors else None}
