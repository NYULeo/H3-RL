"""The dataset manifest: one JSON object per line, one training clip each.

Required fields
    id                 unique sample id (used for cache paths)
    caption            text description of the clip
    white_model_video  frame-aligned untextured render of the target (geometry, pose, camera)
    scene_refs         list of multi-view scene images
    object_refs        list of multi-view images of the manipulated object

Optional fields
    target_video       the real clip (required for SFT and as the DPO winner; GRPO does not need it)
    panorama           equirectangular scene panorama
    object_mask        per-frame object masks from the render pipeline (.npz with key "masks", (T, H, W) bool,
                       or a video whose bright pixels are the mask)
    hand_mask          per-frame gripper/hand masks, same formats
    white_model_depth  per-frame depth of the render (.npz key "depth", (T, H, W) float)
    camera_c2w         per-frame camera-to-world poses (.npy, (T, 4, 4)), OpenCV convention
    camera_intrinsics  [fx, fy, cx, cy] of the white-model render, in its pixel units
    scene_ref_c2w      camera-to-world pose of every scene reference (.npy (N, 4, 4) or nested list)
    object_ref_c2w     pose of every object reference in the *object* frame, same format
    object_ref_masks   list of mask images, one per object reference (white = object)
    hard               true for clips with large viewpoint changes (preferred for copy-paste negatives)
    fps                frame rate of target/white-model videos (default 24; resampled onto H3's 24 fps)

Relative paths resolve against the manifest's directory.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class SampleSpec:
    id: str
    caption: str
    white_model_video: str
    scene_refs: list[str]
    object_refs: list[str]
    target_video: str | None = None
    panorama: str | None = None
    object_mask: str | None = None
    hand_mask: str | None = None
    white_model_depth: str | None = None
    camera_c2w: str | None = None
    camera_intrinsics: list[float] | None = None
    scene_ref_c2w: str | list | None = None
    object_ref_c2w: str | list | None = None
    object_ref_masks: list[str] | None = None
    hard: bool = False
    fps: float = 24.0
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_json(cls, record: dict, root: Path) -> SampleSpec:
        known = set(cls.__dataclass_fields__) - {"extra"}
        missing = [k for k in ("id", "caption", "white_model_video", "scene_refs", "object_refs") if k not in record]
        if missing:
            raise ValueError(f"manifest record {record.get('id', '?')} is missing {missing}")
        kwargs = {k: v for k, v in record.items() if k in known}
        kwargs["extra"] = {k: v for k, v in record.items() if k not in known}
        spec = cls(**kwargs)
        spec._resolve(root)
        if not spec.scene_refs and not spec.object_refs and spec.panorama is None:
            raise ValueError(f"{spec.id}: at least one appearance reference is needed")
        return spec

    def _resolve(self, root: Path) -> None:
        def fix(p):
            if p is None or isinstance(p, list) and not all(isinstance(x, str) for x in p):
                return p
            if isinstance(p, list):
                return [fix(x) for x in p]
            path = Path(p)
            return str(path if path.is_absolute() else (root / path))

        for name in (
            "white_model_video",
            "target_video",
            "panorama",
            "object_mask",
            "hand_mask",
            "white_model_depth",
            "camera_c2w",
        ):
            setattr(self, name, fix(getattr(self, name)))
        self.scene_refs = fix(self.scene_refs) or []
        self.object_refs = fix(self.object_refs) or []
        self.object_ref_masks = fix(self.object_ref_masks)
        for name in ("scene_ref_c2w", "object_ref_c2w"):
            value = getattr(self, name)
            if isinstance(value, str):
                setattr(self, name, fix(value))


def read_manifest(path: str | Path) -> list[SampleSpec]:
    path = Path(path)
    specs, seen = [], set()
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            spec = SampleSpec.from_json(json.loads(line), path.parent)
        except Exception as error:  # noqa: BLE001 - re-raise with location
            raise ValueError(f"{path}:{line_no}: {error}") from error
        if spec.id in seen:
            raise ValueError(f"{path}:{line_no}: duplicate id {spec.id!r}")
        seen.add(spec.id)
        specs.append(spec)
    return specs
