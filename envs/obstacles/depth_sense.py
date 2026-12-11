"""Turn a depth image into an obstacle bearing/range scan.

Used by L6 of the verification ladder to ask whether the camera actually
delivers what a planner needs — as opposed to whether the field can be flown
at all, which L5 already answered with oracle geometry.

Three properties of this particular camera forced the design, all measured
rather than assumed:

* **The drone sees its own airframe.** The camera sits at the body origin and
  `primitive_drone` spans ~45 cm, so its arms render at the 0.10 m near plane:
  1.5% of pixels, in two fixed blobs sitting right across the horizon band
  where obstacles appear. (With the 9 cm `cf2x` of the earlier vision work the
  body falls inside the near plane and is invisible, which is why this never
  showed up before.) Returns closer than `min_range` are dropped.
* **The horizon moves.** The airframe pitches to accelerate, so the ground's
  position in the image shifts by tens of rows. A fixed band of rows is not a
  usable proxy for "ahead"; every pixel is reconstructed into world space
  instead and filtered by its actual altitude.
* **The target drone is also in frame.** It is a legitimate obstacle-shaped
  blob that must NOT be steered away from. Its bearing is known from the state
  vector, so a narrow angular window around it is masked out.

Nothing here is used by training — it exists to measure the observation.
"""

from __future__ import annotations

import numpy as np


def pixel_rays(width: int, height: int, fov_deg: float = 90.0) -> np.ndarray:
    """Unit-z camera-frame ray directions for every pixel.

    PyBullet's linearised depth is the distance along the optical axis, not the
    radial distance, so a ray is expressed with ``z = 1`` and scaled directly by
    the depth value.

    Args:
        width: image width in pixels.
        height: image height in pixels.
        fov_deg: vertical field of view in degrees.

    Returns:
        (H, W, 3) array of (x, y, 1) camera-frame directions, x right, y up.
    """
    half = np.tan(np.radians(fov_deg) / 2.0)
    xs = (2.0 * (np.arange(width) + 0.5) / width - 1.0) * half
    ys = (1.0 - 2.0 * (np.arange(height) + 0.5) / height) * half
    gx, gy = np.meshgrid(xs, ys)
    return np.stack([gx, gy, np.ones_like(gx)], axis=-1)


def reconstruct(
    depth: np.ndarray,
    position: np.ndarray,
    forward: np.ndarray,
    up: np.ndarray,
    fov_deg: float = 90.0,
) -> np.ndarray:
    """Reconstruct world-space points from a depth image.

    Args:
        depth: (H, W, 1) or (H, W) depth in metres along the optical axis.
        position: (3,) camera position in world space.
        forward: (3,) camera forward axis in world space.
        up: (3,) camera up axis in world space.
        fov_deg: vertical field of view in degrees.

    Returns:
        (H, W, 3) world-space points.
    """
    d = np.asarray(depth, dtype=float)
    if d.ndim == 3:
        d = d[:, :, 0]
    h, w = d.shape
    rays = pixel_rays(w, h, fov_deg)
    right = np.cross(forward, up)
    basis = np.stack([right, up, forward], axis=0)   # rows: camera x, y, z
    cam_pts = rays * d[:, :, None]
    return position[None, None, :] + cam_pts @ basis


def obstacle_scan(
    depth: np.ndarray,
    position: np.ndarray,
    forward: np.ndarray,
    up: np.ndarray,
    target_rel: np.ndarray | None = None,
    fov_deg: float = 90.0,
    min_range: float = 0.6,
    max_range: float = 45.0,
    z_min: float = 2.0,
    z_max: float = 30.0,
    bins: int = 48,
    target_mask_deg: float = 12.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Collapse a depth image into a per-bearing nearest-obstacle range.

    Args:
        depth: (H, W, 1) depth image in metres.
        position: (3,) camera position.
        forward: (3,) camera forward axis.
        up: (3,) camera up axis.
        target_rel: (3,) target position relative to the drone; its bearing is
            masked out so the chased drone is not treated as an obstacle.
        fov_deg: vertical field of view.
        min_range: returns nearer than this are the drone's own airframe.
        max_range: ignore anything further.
        z_min: reject returns below this altitude — the ground plane.
        z_max: reject returns above this altitude — nothing relevant is up there.
        bins: angular resolution of the output scan.
        target_mask_deg: half-width of the angular window masked around the target.

    Returns:
        ``(bearings, ranges)``: bearings in radians in the WORLD frame, and the
        nearest obstacle range per bin (``inf`` where nothing was seen).
    """
    pts = reconstruct(depth, position, forward, up, fov_deg)
    d = np.asarray(depth, dtype=float)
    if d.ndim == 3:
        d = d[:, :, 0]

    rel = pts - position[None, None, :]
    horiz = np.linalg.norm(rel[:, :, :2], axis=-1)
    valid = (
        (d > min_range)
        & (horiz < max_range)
        & (pts[:, :, 2] > z_min)
        & (pts[:, :, 2] < z_max)
    )

    bearings_all = np.arctan2(rel[:, :, 1], rel[:, :, 0])
    edges = np.linspace(-np.pi, np.pi, bins + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    ranges = np.full(bins, np.inf)

    if valid.any():
        b = bearings_all[valid]
        r = horiz[valid]
        idx = np.clip(np.digitize(b, edges) - 1, 0, bins - 1)
        for k in range(bins):
            sel = idx == k
            if sel.any():
                ranges[k] = float(r[sel].min())

    if target_rel is not None:
        tb = float(np.arctan2(target_rel[1], target_rel[0]))
        delta = np.abs((centres - tb + np.pi) % (2 * np.pi) - np.pi)
        ranges[delta < np.radians(target_mask_deg)] = np.inf

    return centres, ranges
