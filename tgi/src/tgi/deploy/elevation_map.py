"""Local XY grid of observed surface heights, in metres in a fixed odometry frame."""
import math

import numpy as np


UNKNOWN, PRIOR, HISTORY, CURRENT = range(4)


class RollingElevationMap:
    def __init__(self, size=(4.0, 3.0), resolution=0.025):
        self.res = resolution
        self.shape = np.rint(np.asarray(size) / resolution).astype(int)
        self.origin = -(self.shape // 2)
        self.z = np.full(self.shape, np.nan)
        self.variance = np.full(self.shape, np.nan)
        self.last_seen = np.full(self.shape, -np.inf)
        self.center_error = np.full(self.shape, np.inf)
        self.stamp = 0.0

    def recenter(self, xy):
        origin = np.floor(np.asarray(xy) / self.res).astype(int) - self.shape // 2
        shift = origin - self.origin
        if not shift.any():
            return
        for name, empty in (("z", np.nan), ("variance", np.nan), ("last_seen", -np.inf), ("center_error", np.inf)):
            grid = np.roll(getattr(self, name), -shift, axis=(0, 1))
            for axis, delta in enumerate(shift):
                if delta:
                    clear = [slice(None), slice(None)]
                    clear[axis] = slice(-delta, None) if delta > 0 else slice(None, -delta)
                    grid[tuple(clear)] = empty
            setattr(self, name, grid)
        self.origin = origin

    def seed_pad(self, xy, z):
        """Explicit measured launch pad, 1.3 m by 1.1 m. No interpolation beyond it."""
        x, y = ((np.arange(n) + offset + 0.5) * self.res
                for n, offset in zip(self.shape, self.origin))
        area = np.ix_(abs(x - xy[0]) <= 0.65, abs(y - xy[1]) <= 0.55)
        self.z[area] = z
        self.variance[area] = 0.0

    def integrate(self, points, time):
        self.stamp = time
        loc = points[:, :2] / self.res
        cell = np.floor(loc).astype(int) - self.origin
        inside = ((cell >= 0) & (cell < self.shape)).all(axis=1)
        cell, loc, z = cell[inside], loc[inside], points[inside, 2]
        if not len(cell):
            return
        # At a stair edge a cell can see two different treads. Prefer the hit
        # nearest its centre; averaging upper and lower levels would invent a ramp.
        error = np.square(loc - (cell + self.origin + 0.5)).sum(axis=1)
        key = cell[:, 0] * self.shape[1] + cell[:, 1]
        order = np.lexsort((error, key))
        starts = np.flatnonzero(np.r_[True, np.diff(key[order]) != 0])
        pick = order[starts]
        count = np.diff(np.r_[starts, len(order)])
        x, y = cell[pick].T
        # A riser on the perimeter and the tread under the cell centre can
        # both be visible. Estimate scatter on the centre support when sampled.
        radius2 = 0.45**2  # squared distance in units of cells
        central = error[order] <= radius2
        has_centre = np.logical_or.reduceat(central, starts)
        use = central | ~np.repeat(has_centre, count)
        n = np.add.reduceat(use.astype(int), starts)
        samples = np.where(use, z[order], 0.)
        mean = np.add.reduceat(samples, starts) / n
        variance = np.maximum(0., np.add.reduceat(samples**2, starts) / n - mean**2)
        assess = has_centre | (self.center_error[x, y] > radius2)
        self.variance[x[assess], y[assess]] = variance[assess]
        z, error = z[pick], error[pick]
        same_surface = abs(self.z[x, y] - z) < 0.025
        replace = (error <= self.center_error[x, y]) | ~np.isfinite(self.last_seen[x, y])
        self.z[x[replace], y[replace]] = z[replace]
        self.center_error[x[replace], y[replace]] = error[replace]
        seen = same_surface | replace
        self.last_seen[x[seen], y[seen]] = time
        # Measured vertical scatter above 4 cm makes a cell ambiguous. Require
        # a consistent later view before using it as a support height again.
        ambiguous = assess & (variance > 0.04**2)
        self.z[x[ambiguous], y[ambiguous]] = np.nan
        self.last_seen[x[ambiguous], y[ambiguous]] = -np.inf
        self.center_error[x[ambiguous], y[ambiguous]] = np.inf

    def height_at(self, x, y, current_only=False):
        i = math.floor(x / self.res) - self.origin[0]
        j = math.floor(y / self.res) - self.origin[1]
        if not (0 <= i < self.shape[0] and 0 <= j < self.shape[1]):
            return np.nan
        if current_only and self.last_seen[i, j] != self.stamp:
            return np.nan
        return self.z[i, j]

    def query(self, xy):
        shape = np.shape(xy)[:-1]
        cells = np.floor(np.asarray(xy).reshape(-1, 2) / self.res).astype(int) - self.origin
        inside = ((cells >= 0) & (cells < self.shape)).all(axis=1)
        x, y = cells[inside].T
        z = np.full(len(cells), np.nan)
        z[inside] = self.z[x, y]
        source = np.full(len(cells), UNKNOWN, dtype=np.uint8)
        seen = self.last_seen[x, y]
        source[inside] = np.where(~np.isfinite(z[inside]), UNKNOWN,
                                  np.where(seen == self.stamp, CURRENT,
                                           np.where(np.isfinite(seen), HISTORY, PRIOR)))
        return z.reshape(shape), source.reshape(shape)
