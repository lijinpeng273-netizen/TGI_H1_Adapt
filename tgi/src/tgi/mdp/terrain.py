# 从同一张高度图读取骨盆周围及两只脚底的地形。世界模型用这些高度预测运动，奖励和触地事件用它们估计脚底是否踩稳。

"""Terrain features from the heightmap for the world model and the critic (pelvis height, base and sole scans)."""

from __future__ import annotations

import torch

from .heightmap import HeightMap
from .rotations import yaw_mat

NOMINAL_HEIGHT = 0.75


class TerrainFeatures:
    FOOT_X = (-0.1, 0.1, 5)  # sole spans -0.094..0.092 m around the foot site
    FOOT_Y = (-0.04, 0.04, 3)
    BASE_X = (-0.3, 0.9, 7)
    BASE_Y = (-0.4, 0.4, 5)
    CRITIC_X = (-0.5, 0.9, 8)
    CRITIC_Y = (-0.4, 0.4, 5)

    # 预先建立足底、骨盆、价值网络和跌入沟槽检测所用的采样网格。
    def __init__(self, hm: HeightMap, device: str, foot_x=FOOT_X, foot_y=FOOT_Y, nominal_height=NOMINAL_HEIGHT):
        self.hm = hm
        self.foot_grid = self._rect(foot_x, foot_y, device)
        self.nominal_height = nominal_height
        self.base_grid = self._rect(self.BASE_X, self.BASE_Y, device)
        self.foot_center = (foot_x[2] // 2) * foot_y[2] + foot_y[2] // 2
        self.critic_grid = self._rect(self.CRITIC_X, self.CRITIC_Y, device)
        self.hole_grid = self._rect((-0.3, 0.3, 5), (-0.3, 0.3, 5), device)
        nf, nb = self.foot_grid.shape[0], self.base_grid.shape[0]
        self.wm_dim = 1 + nb + 2 * (1 + nf)
        self.critic_dim = self.critic_grid.shape[0]

    # 按两个轴的范围和点数生成矩形采样网格，并展平为平面偏移。
    @staticmethod
    def _rect(xr, yr, device) -> torch.Tensor:
        xs = torch.linspace(*xr, device=device)
        ys = torch.linspace(*yr, device=device)
        gx, gy = torch.meshgrid(xs, ys, indexing="ij")
        return torch.stack((gx.flatten(), gy.flatten()), -1)

    # 提取朝向在水平面上的二维旋转，用于放置采样网格。
    @staticmethod
    def _yaw2(R: torch.Tensor) -> torch.Tensor:
        return yaw_mat(R)[..., :2, :2]

    # 把局部采样偏移旋转并平移到查询中心，得到世界坐标中的查询点。
    def _points(self, center_xy, R2, grid):
        # center (..., 2), R2 (..., 2, 2), grid (G, 2) -> (..., G, 2) world xy
        return center_xy.unsqueeze(-2) + (R2.unsqueeze(-3) @ grid.unsqueeze(-1)).squeeze(-1)

    # 计算骨盆相对周围最高地面的高度，让掉进沟槽也能触发终止。
    def hole_margin(self, p, R) -> torch.Tensor:
        """Pelvis height above the highest terrain within +-0.3 m: small/negative = fallen into a gap."""
        pts = self._points(p[..., :2], self._yaw2(R), self.hole_grid)
        h = self.hm.query(pts)
        # argmax + gather instead of amax (compiled amax gave NaN gradients)
        return p[..., 2] - h.gather(-1, h.detach().argmax(-1, keepdim=True)).squeeze(-1)

    def sole_samples(self, fp, foot_R):
        # Full rotation puts the long H1 toe at its actual world xy and height.
        xyz = fp.unsqueeze(-2) + (foot_R[..., :, :2].unsqueeze(-3) @ self.foot_grid.unsqueeze(-1)).squeeze(-1)
        xy = xyz[..., :2]
        height = self.hm.query(xy)
        return xy, height, xyz[..., 2] - height

    # 拼出骨盆离地高度、周边地形及足底扫描，同时计算净空、粗糙度和两种支撑不足指标。
    def wm_features(self, p, R, fp, foot_R, sole_samples=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """fp: foot sites (..., 2, 3); foot_R: foot rotations (..., 2, 3, 3).

        Returns (features, foot clearance (..., 2), terrain roughness under each sole (..., 2), unsupported sole share
        and 1 - support field under each sole (..., 2, 2)).
        """
        R2 = self._yaw2(R)
        h0 = self.hm.query(p[..., :2])
        hb = (p[..., 2] - h0).unsqueeze(-1)
        # relative heights clamped to +-1 m
        base = (self.hm.query(self._points(p[..., :2], R2, self.base_grid)) - h0.unsqueeze(-1)).clamp(-1.0, 1.0)
        pts, h, _ = self.sole_samples(fp, foot_R) if sole_samples is None else sole_samples
        h_c = h[..., self.foot_center]
        clear = fp[..., 2] - h_c
        rel = (h - h_c.unsqueeze(-1)).clamp(-1.0, 1.0)
        rough = rel.std(-1)
        # unsupported fraction of the sole: grid points more than ~3 cm off the foot's support height
        rel_s = rel
        if getattr(self.hm, "exact_support", False):
            # exact heights forward, bilinear gradient (bilinear values smear stone edges over a cell)
            h_n = self.hm.query_nearest(pts)
            rel_s = rel + ((h_n - h_n[..., self.foot_center].unsqueeze(-1)).clamp(-1.0, 1.0) - rel).detach()
        # 比较脚底各点与脚底中心的地面高度，估算有多少足底面积跨在边缘或高差上。
        unsupported = torch.sigmoid((rel_s.abs() - 0.03) / 0.01).mean(-1)
        # smooth support field: its gradient pulls the soles toward stone centres
        unsupported_field = 1.0 - self.hm.query_support(pts).mean(-1)
        unsupported = torch.stack((unsupported, unsupported_field), -1)
        feats = torch.cat((hb, base, clear, rel.flatten(-2)), -1)
        return feats, clear, rough, unsupported

    # 以骨盆为中心查询朝向对齐的较大范围高度，为价值估计提供地形信息。
    def critic_scan(self, p, R) -> torch.Tensor:
        R2 = self._yaw2(R)
        pts = self._points(p[..., :2], R2, self.critic_grid)
        # bilinear, so the value gradient reaches the base position
        return (p[..., 2, None] - self.hm.query(pts) - self.nominal_height).clamp(-1.0, 1.0)
