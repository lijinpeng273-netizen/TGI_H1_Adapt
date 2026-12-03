"""Depth-image geometry shared by H1 replay adapters. The optical axes are right, down, forward."""
import math
from xml.etree import ElementTree as ET

import numpy as np


def optical_mount(urdf):
    joint = ET.parse(urdf).find("joint[@name='d435_left_imager_joint']")
    if joint is None or joint.find("parent").get("link") != "torso_link":
        raise ValueError(f"Expected a torso-mounted d435_left_imager_joint in {urdf}")
    origin = joint.find("origin")
    xyz = np.fromstring(origin.get("xyz"), sep=" ")
    roll, pitch, yaw = np.fromstring(origin.get("rpy"), sep=" ")
    cr, cp, cy = np.cos((roll, pitch, yaw))
    sr, sp, sy = np.sin((roll, pitch, yaw))
    rot = np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                    [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr], [-sp, cp*sr, cp*cr]])
    return xyz, rot


def pixel_tangent(points, axis):
    # Pick the nearer one-sided neighbour at discontinuities.
    after = np.roll(points, -1, axis) - points
    before = points - np.roll(points, 1, axis)
    after.swapaxes(0, axis)[-1] = np.nan
    before.swapaxes(0, axis)[0] = np.nan
    da = np.nansum(after**2, axis=-1)
    db = np.nansum(before**2, axis=-1)
    take_after = np.isfinite(after[..., 0]) & (~np.isfinite(before[..., 0]) | (da < db))
    return np.where(take_after[..., None], after, before)


class HeadPinhole:
    width, height = 192, 112
    fov_x, fov_y = 87., 58.
    near, far = 0.3, 3.0
    period = 1 / 25

    def __init__(self):
        u, v = np.meshgrid(np.arange(self.width) + 0.5, np.arange(self.height) + 0.5)
        x = (2*u/self.width - 1) * math.tan(math.radians(self.fov_x/2))
        y = (2*v/self.height - 1) * math.tan(math.radians(self.fov_y/2))
        self.optical_rays = np.stack((x, y, np.ones_like(x)), axis=-1)
        self.depth = np.full((self.height, self.width), np.nan)

    def support_points(self, depth, terrain_mask, origin, rotation):
        """Convert optical Z measurements and exposure-time pose to observed horizontal surfaces."""
        valid = np.isfinite(depth) & (depth >= self.near) & (depth <= self.far)
        self.depth = np.where(valid, depth, np.nan)
        z = np.where(valid & terrain_mask, depth, np.nan)
        points = origin + (self.optical_rays * z[..., None]) @ rotation.T
        normal = np.cross(pixel_tangent(points, 1), pixel_tangent(points, 0))
        length = np.linalg.norm(normal, axis=-1)
        # Vertical stair risers are visible occluders, not horizontal footholds.
        support = (length > 1e-10) & (abs(normal[..., 2]) > 0.58 * length)
        return points[support]
