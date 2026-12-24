"""Per-region appearance consistency: punishes wrong references and texture crosstalk.

The object region (render-pipeline masks) is compared with the object references and the rest of the frame with the
scene references (plus, when the camera is known, the matching crop of the panorama), in DINOv2 feature space.
When reference poses are known, each reference is weighted by how close its viewpoint is to the frame's
(``softmax(cos(view_dir) / temperature)``), so a frame is judged against the views it should resemble.

Where the row has the real clip, the similarity is taken to its frame at the same time instead, patch by patch, so the
right look in the wrong place or at the wrong time does not count. Against the references alone, a video that just
shows a reference scores best.

Crosstalk is scored directly: the object region looking *more* like the scene references than like the object
references (and vice versa) is penalized, and so is the gripper/hand region looking like the object.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .backends import FeatureFn
from .config import AppearanceRewardConfig
from .context import Reference, RewardContext
from .panorama import perspective_from_equirect


def _masked_mean(patches: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor | None:
    """``patches (h, w, C)``, ``mask (H, W)`` at any resolution -> normalized mean feature, or None if empty."""
    if mask is None:
        feat = patches.flatten(0, 1).mean(0)
    else:
        grid = F.interpolate(mask[None, None].float(), size=patches.shape[:2], mode="area")[0, 0] > 0.5
        if grid.sum() < 1:
            return None
        feat = patches[grid].mean(0)
    return F.normalize(feat, dim=-1)


def _aligned(patches: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None) -> float:
    """Mean cosine similarity of the patches at the same place, ``(h, w, C)`` each; object and rest count equally."""
    cos = F.cosine_similarity(patches, target, dim=-1).clamp_min(0)
    if mask is not None:
        grid = F.interpolate(mask[None, None].float(), size=cos.shape, mode="area")[0, 0] > 0.5
        if grid.any() and not grid.all():
            return float((cos[grid].mean() + cos[~grid].mean()) / 2)
    return float(cos.mean())


def _view_dir(c2w: np.ndarray) -> np.ndarray:
    return np.asarray(c2w)[:3, 2] / (np.linalg.norm(np.asarray(c2w)[:3, 2]) + 1e-8)


def view_weights(frame_dir: np.ndarray | None, refs: list[Reference], temperature: float) -> torch.Tensor:
    """Softmax over cosine similarity of viewing directions; uniform when poses are missing."""
    n = len(refs)
    if frame_dir is None or any(r.c2w is None for r in refs):
        return torch.full((n,), 1.0 / n)
    dirs = [_view_dir(r.c2w) for r in refs]
    cos = torch.tensor([float(np.dot(frame_dir, d)) for d in dirs])
    return torch.softmax(cos / temperature, dim=0)


class AppearanceReward:
    def __init__(self, cfg: AppearanceRewardConfig, features: FeatureFn):
        self.cfg, self.features = cfg, features
        self._ref_cache: dict[str, torch.Tensor] = {}
        self._target: tuple[str, torch.Tensor] | None = None  # the versions of a clip are often scored in a row

    def _reference_features(self, key: str, refs: list[Reference]) -> torch.Tensor:
        """``(N, C)`` normalized features of references (masked when masks exist); cached per sample."""
        if key in self._ref_cache:
            return self._ref_cache[key]
        feats = []
        for ref in refs:
            _, patches = self.features(ref.image[None])
            feat = _masked_mean(patches[0], ref.mask)
            feats.append(feat if feat is not None else _masked_mean(patches[0], None))
        out = torch.stack(feats)
        self._ref_cache[key] = out
        return out

    def __call__(self, ctx: RewardContext) -> dict[str, float]:
        cfg, aux, idx = self.cfg, ctx.aux, ctx.frame_indices
        scene_refs = self._reference_features(f"{aux.sample_id}/scene", aux.scene_refs) if aux.scene_refs else None
        object_refs = self._reference_features(f"{aux.sample_id}/object", aux.object_refs) if aux.object_refs else None
        _, patches = self.features(ctx.frames[idx])
        frame_scores = []
        if aux.target_frames is not None:
            if self._target is None or self._target[0] != aux.sample_id or len(self._target[1]) != len(idx):
                self._target = (aux.sample_id, self.features(aux.target_frames[idx])[1])
            for n, t in enumerate(idx):
                mask = None if aux.object_mask is None else aux.object_mask[t]
                frame_scores.append(_aligned(patches[n], self._target[1][n], mask))

        obj_scores, scene_scores, crosstalk, hand_pen = [], [], [], []
        for n, t in enumerate(idx):
            grid = patches[n]
            obj_mask = None if aux.object_mask is None else aux.object_mask[t]
            hand_mask = None if aux.hand_mask is None else aux.hand_mask[t]
            camera = None if aux.camera_c2w is None else aux.camera_c2w[t]

            if obj_mask is None:
                # No masks: only a global comparison against every reference is possible.
                feat = _masked_mean(grid, None)
                refs = torch.cat([r for r in (scene_refs, object_refs) if r is not None])
                scene_scores.append(float((refs @ feat).mean()))
                continue

            background = ~obj_mask if hand_mask is None else ~(obj_mask | hand_mask)
            obj_feat = _masked_mean(grid, obj_mask)
            scene_feat = _masked_mean(grid, background)
            hand_feat = _masked_mean(grid, hand_mask) if hand_mask is not None else None

            if obj_feat is not None and object_refs is not None:
                # Object references are posed in the object's frame, so the frame's viewing direction is
                # expressed there too (needs the per-frame object pose).
                frame_dir = None
                if camera is not None and aux.object_pose is not None:
                    frame_dir = aux.object_pose[t][:3, :3].T @ _view_dir(camera)
                w = view_weights(frame_dir, aux.object_refs, cfg.view_temperature)
                obj_scores.append(float((w * (object_refs @ obj_feat)).sum()))
            if scene_feat is not None and scene_refs is not None:
                refs, ref_list = scene_refs, list(aux.scene_refs)
                if aux.panorama is not None and camera is not None:
                    crop = perspective_from_equirect(
                        aux.panorama, camera[:3, :3], cfg.panorama_fov_degrees, tuple(ctx.frames.shape[-2:])
                    )
                    _, pano_patches = self.features(crop[None])
                    refs = torch.cat([refs, _masked_mean(pano_patches[0], None)[None]])
                    ref_list = ref_list + [Reference(crop, camera)]
                frame_dir = None if camera is None else _view_dir(camera)
                w = view_weights(frame_dir, ref_list, cfg.view_temperature)
                scene_scores.append(float((w * (refs @ scene_feat)).sum()))
            if obj_feat is not None and scene_feat is not None and object_refs is not None and scene_refs is not None:
                obj_mean = F.normalize(object_refs.mean(0), dim=-1)
                scene_mean = F.normalize(scene_refs.mean(0), dim=-1)
                cx_obj = torch.relu(obj_feat @ scene_mean - obj_feat @ obj_mean)
                cx_scene = torch.relu(scene_feat @ obj_mean - scene_feat @ scene_mean)
                crosstalk.append(float((cx_obj + cx_scene) / 2))
                if hand_feat is not None:
                    hand_pen.append(float(torch.relu(hand_feat @ obj_mean - hand_feat @ scene_mean)))

        mean = lambda xs: float(np.mean(xs)) if xs else 0.0  # noqa: E731
        sims = [
            s
            for s in (mean(obj_scores) if obj_scores else None, mean(scene_scores) if scene_scores else None)
            if s is not None
        ]
        similarity = mean(frame_scores) if frame_scores else float(np.mean(sims)) if sims else 0.0
        total = similarity - cfg.crosstalk_weight * mean(crosstalk) - cfg.hand_weight * mean(hand_pen)
        return {
            "appearance": total,
            "appearance/frame": mean(frame_scores),
            "appearance/object": mean(obj_scores),
            "appearance/scene": mean(scene_scores),
            "appearance/crosstalk": mean(crosstalk),
            "appearance/hand_contamination": mean(hand_pen),
        }
