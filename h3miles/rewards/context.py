"""What a reward sees about one rollout: the generated frames plus the sample's auxiliaries.

The auxiliaries come from the ``metadata["h3miles"]`` block the converter writes into every dataset row: the
normalized white-model render, render-pipeline masks and depth, camera / object poses and the reference images.
Everything is brought to the generated clip's frame count and to ``resize_short_side`` before scoring.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class Reference:
    image: torch.Tensor  # (3, H, W) float in [0, 1]
    c2w: np.ndarray | None = None  # (4, 4)
    mask: torch.Tensor | None = None  # (H, W) bool


@dataclass
class SampleAux:
    sample_id: str
    caption: str
    white_frames: torch.Tensor  # (T, 3, H, W) in [0, 1]
    object_mask: torch.Tensor | None = None  # (T, H, W) bool
    hand_mask: torch.Tensor | None = None
    white_depth: torch.Tensor | None = None  # (T, H, W)
    camera_c2w: np.ndarray | None = None  # (T, 4, 4)
    object_pose: np.ndarray | None = None  # (T, 4, 4) world-from-object
    scene_refs: list[Reference] = field(default_factory=list)
    object_refs: list[Reference] = field(default_factory=list)
    panorama: torch.Tensor | None = None  # (3, H, W) equirectangular
    target_frames: torch.Tensor | None = None  # the real clip, (T, 3, H, W) in [0, 1]


@dataclass
class RewardContext:
    aux: SampleAux
    frames: torch.Tensor  # generated (T, 3, H, W) in [0, 1]
    frame_indices: list[int]
    cache: dict = field(default_factory=dict)  # what one component computed and another can reuse ("gen_flow")

    @property
    def next_indices(self) -> list[int]:
        return [min(i + 1, self.frames.shape[0] - 1) for i in self.frame_indices]


def frame_indices(num_frames: int, stride: int, max_frames: int) -> list[int]:
    idx = list(range(0, max(1, num_frames - 1), max(1, stride)))  # leave room for a t+1 flow partner
    if len(idx) > max_frames:
        keep = np.linspace(0, len(idx) - 1, max_frames).round().astype(int)
        idx = [idx[i] for i in keep]
    return idx


def generated_frames(visual) -> torch.Tensor:
    """miles' ``GeneratedMedia.visual`` (``[C, F, H, W]``, uint8 or float in [0, 1]) -> ``(F, 3, H, W)`` in [0, 1]."""
    x = torch.as_tensor(visual)
    if x.ndim == 3:  # an image: [C, H, W]
        x = x[:, None]
    x = x.float()
    if float(x.max()) > 1.0 + 1e-3:  # the [0, 1] vs [0, 255] rule of miles.utils.processing_utils
        x = x / 255.0
    return x.clamp(0, 1).permute(1, 0, 2, 3).contiguous()


# ----------------------------------------------------------------------------------------------------------------


def _video_frames(path: str) -> torch.Tensor:
    import av

    with av.open(path) as container:
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    return torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float() / 255.0


def _image(path: str) -> torch.Tensor:
    from PIL import Image

    return torch.from_numpy(np.array(Image.open(path).convert("RGB"))).permute(2, 0, 1).float() / 255.0


def _mask_image(path: str) -> torch.Tensor:
    from PIL import Image

    return torch.from_numpy(np.array(Image.open(path).convert("L")) > 127)


def _poses(value) -> np.ndarray | None:
    if value is None:
        return None
    arr = np.load(value) if isinstance(value, str) else np.asarray(value, dtype=np.float64)
    return np.asarray(arr, dtype=np.float64).reshape(-1, 4, 4)


def load_aux(meta: dict, use_target: bool = True) -> SampleAux:
    """Build :class:`SampleAux` from a row's ``metadata["h3miles"]`` block (paths are absolute)."""
    aux = SampleAux(
        sample_id=meta["sample_id"],
        caption=meta.get("caption", ""),
        white_frames=_video_frames(meta["white_model_video"]),
    )
    if meta.get("object_mask"):
        aux.object_mask = torch.from_numpy(np.load(meta["object_mask"])["masks"].astype(bool))
    if meta.get("hand_mask"):
        aux.hand_mask = torch.from_numpy(np.load(meta["hand_mask"])["masks"].astype(bool))
    if meta.get("white_model_depth"):
        aux.white_depth = torch.from_numpy(np.load(meta["white_model_depth"])["depth"].astype(np.float32))
    aux.camera_c2w = _poses(meta.get("camera_c2w"))
    aux.object_pose = _poses(meta.get("object_pose"))
    scene_poses, object_poses = _poses(meta.get("scene_ref_c2w")), _poses(meta.get("object_ref_c2w"))
    for i, path in enumerate(meta.get("scene_refs", [])):
        aux.scene_refs.append(Reference(_image(path), None if scene_poses is None else scene_poses[i]))
    masks = meta.get("object_ref_masks") or []
    for i, path in enumerate(meta.get("object_refs", [])):
        aux.object_refs.append(
            Reference(
                _image(path),
                None if object_poses is None else object_poses[i],
                _mask_image(masks[i]) if masks else None,
            )
        )
    if meta.get("panorama"):
        aux.panorama = _image(meta["panorama"])
    if use_target and meta.get("target_video"):
        aux.target_frames = _video_frames(meta["target_video"])
    return aux


def _resize_video(x: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    if tuple(x.shape[-2:]) == hw:
        return x
    return F.interpolate(x, size=hw, mode="bilinear", align_corners=False, antialias=True)


def _resize_masks(m: torch.Tensor | None, hw: tuple[int, int]) -> torch.Tensor | None:
    if m is None or tuple(m.shape[-2:]) == hw:
        return m
    return F.interpolate(m[:, None].float(), size=hw, mode="nearest")[:, 0] > 0.5


def _resize_image(x: torch.Tensor, short_side: int) -> torch.Tensor:
    if short_side <= 0:
        return x
    h, w = x.shape[-2:]
    scale = short_side / min(h, w)
    if scale >= 1:
        return x
    return F.interpolate(
        x[None], size=(round(h * scale), round(w * scale)), mode="bilinear", align_corners=False, antialias=True
    )[0]


def _fit_time(x, n: int):
    """Truncate or repeat-pad the leading (time) axis to ``n``."""
    if x is None:
        return None
    if x.shape[0] >= n:
        return x[:n]
    pad = [x[-1:]] * (n - x.shape[0])
    if isinstance(x, np.ndarray):
        return np.concatenate([x, *pad])
    return torch.cat([x, *pad])


def fit_aux(aux: SampleAux, num_frames: int, hw: tuple[int, int]) -> SampleAux:
    """``aux`` on the generated clip's grid: same frame count, spatial size ``hw``."""
    fitted = replace(
        aux,
        white_frames=_resize_video(_fit_time(aux.white_frames, num_frames), hw),
        object_mask=_resize_masks(_fit_time(aux.object_mask, num_frames), hw),
        hand_mask=_resize_masks(_fit_time(aux.hand_mask, num_frames), hw),
        white_depth=None
        if aux.white_depth is None
        else F.interpolate(_fit_time(aux.white_depth, num_frames)[:, None], size=hw, mode="nearest")[:, 0],
        camera_c2w=_fit_time(aux.camera_c2w, num_frames),
        object_pose=_fit_time(aux.object_pose, num_frames),
        target_frames=None
        if aux.target_frames is None
        else _resize_video(_fit_time(aux.target_frames, num_frames), hw),
    )
    short = min(hw)

    def fit_ref(r: Reference) -> Reference:
        image = _resize_image(r.image, short)
        mask = None if r.mask is None else _resize_masks(r.mask[None], image.shape[-2:])[0]
        return replace(r, image=image, mask=mask)

    fitted.scene_refs = [fit_ref(r) for r in aux.scene_refs]
    fitted.object_refs = [fit_ref(r) for r in aux.object_refs]
    return fitted


def downscale_frames(frames: torch.Tensor, short_side: int) -> torch.Tensor:
    if short_side <= 0 or min(frames.shape[-2:]) <= short_side:
        return frames
    h, w = frames.shape[-2:]
    scale = short_side / min(h, w)
    return _resize_video(frames, (round(h * scale), round(w * scale)))
