"""Display the measured depth and the heights used by the policy."""
import numpy as np

from .elevation_map import CURRENT, HISTORY, PRIOR, UNKNOWN


COLORS = np.array([(242, 83, 88), (92, 138, 244), (244, 178, 66), (48, 210, 175)], dtype=np.uint8)


def map_panel(camera, grid, base_xy, stamp, pts, source, counts, label):
    from PIL import Image, ImageDraw, ImageFont
    image = Image.new("RGB", (336, 480), (20, 28, 37))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=15)
    small = ImageFont.load_default(size=13)
    draw.text((14, 8), f"Head depth   |   {stamp:05.2f} s", font=font)
    depth = camera.depth
    value = np.where(np.isfinite(depth), np.clip((3 - depth) / 2.7, 0, 1), 0.)
    depth_image = Image.fromarray(np.uint8(value * 255)).resize((224, 130))
    image.paste(depth_image, (56, 30))
    draw.text((14, 166), "Rolling map     +X right, +Y up", font=font)
    g = grid
    last, heights = g.last_seen.T[::-1], g.z.T[::-1]
    pixels = np.empty((*last.shape, 3), dtype=np.uint8)
    pixels[:] = (36, 44, 55)
    pixels[np.isfinite(heights)] = COLORS[PRIOR] * .60
    pixels[np.isfinite(last)] = COLORS[HISTORY] * .64
    pixels[last == g.stamp] = COLORS[CURRENT] * .65
    x0, y0, w, h = 23, 189, 288, 216
    image.paste(Image.fromarray(pixels).resize((w, h), Image.Resampling.NEAREST), (x0, y0))

    def project(xy):
        frac = (np.asarray(xy) / g.res - g.origin) / g.shape
        return np.rint([x0 + w * frac[0], y0 + h * (1 - frac[1])]).astype(int)

    for p, kind in zip(pts.reshape(-1, 2), source.ravel()):
        x, y = project(p)
        draw.ellipse((x-2, y-2, x+2, y+2), fill=tuple(COLORS[kind]), outline="white")
    x, y = project(base_xy)
    draw.ellipse((x-3, y-3, x+3, y+3), fill="white")
    for i, (legend, kind) in enumerate((("Current", CURRENT), ("Memory", HISTORY), ("Start", PRIOR), ("Unknown", UNKNOWN))):
        x = 12 + 158 * (i % 2)
        y = 411 + 19 * (i // 2)
        draw.rectangle((x, y+3, x+8, y+11), fill=tuple(COLORS[kind]))
        draw.text((x+14, y), f"{legend}   {counts[kind]:2d} / 98", font=small)
    draw.text((14, 455), label, font=font)
    return image
