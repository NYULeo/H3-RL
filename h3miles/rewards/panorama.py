"""Perspective views out of an equirectangular panorama, so scene appearance can be compared per camera."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def perspective_from_equirect(
    panorama: torch.Tensor, rotation_c2w: np.ndarray, fov_degrees: float, out_hw: tuple[int, int]
) -> torch.Tensor:
    """Render a pinhole view ``(3, h, w)`` from a ``(3, H, W)`` equirectangular image.

    Camera convention OpenCV (x right, y down, z forward); panorama longitude 0 at its center along world +z,
    latitude +90 at the top (world -y).
    """
    h, w = out_hw
    f = 0.5 * w / math.tan(math.radians(fov_degrees) / 2)
    ys, xs = torch.meshgrid(torch.arange(h, dtype=torch.float64), torch.arange(w, dtype=torch.float64), indexing="ij")
    dirs = torch.stack([(xs - w / 2 + 0.5) / f, (ys - h / 2 + 0.5) / f, torch.ones_like(xs)], dim=-1)
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)
    world = dirs @ torch.from_numpy(np.asarray(rotation_c2w, dtype=np.float64)).T
    lon = torch.atan2(world[..., 0], world[..., 2])  # [-pi, pi]
    lat = torch.asin((-world[..., 1]).clamp(-1, 1))  # [-pi/2, pi/2]
    grid = torch.stack([lon / math.pi, -lat / (math.pi / 2)], dim=-1).float()[None]
    view = F.grid_sample(panorama[None].float(), grid, mode="bilinear", padding_mode="border", align_corners=False)
    return view[0]
