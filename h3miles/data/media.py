"""Put clips on the H3 serving grid miles' SFT encoder requires: 24 fps, ``17n + 5`` frames, an exact canvas.

The target, the white-model render, the masks and the depth all go through the *same* crop and resize, so they stay
pixel-aligned; camera intrinsics are adjusted to match.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

FPS = 24.0


def is_valid_num_frames(n: int) -> bool:
    return n >= 5 and (n - 5) % 17 == 0


def read_video(path: str | Path) -> tuple[np.ndarray, float]:
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate) if stream.average_rate else FPS
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    if not frames:
        raise ValueError(f"{path}: no video frames")
    return np.stack(frames), fps


def resample_to_fps(frames: np.ndarray, fps: float, target_fps: float = FPS) -> np.ndarray:
    """Constant-rate resample by dropping/duplicating whole frames (ffmpeg's fps filter, H3's own rule)."""
    if fps <= 0:
        raise ValueError(f"frame rate must be positive, got {fps}")
    if math.isclose(fps, target_fps):
        return frames
    scale = target_fps / fps
    slots = np.floor(np.arange(frames.shape[0]) * scale + 0.5).astype(np.int64)
    repeats = np.diff(slots, append=math.floor(frames.shape[0] * scale + 0.5))
    return np.repeat(frames, repeats, axis=0)


@dataclass(frozen=True)
class Crop:
    """Center crop of the source to the canvas aspect ratio, then a resize to ``(height, width)``."""

    src_h: int
    src_w: int
    top: int
    left: int
    crop_h: int
    crop_w: int
    height: int
    width: int

    @classmethod
    def for_canvas(cls, src_h: int, src_w: int, height: int, width: int) -> Crop:
        target = width / height
        if src_w / src_h > target:
            crop_h, crop_w = src_h, round(src_h * target)
        else:
            crop_h, crop_w = round(src_w / target), src_w
        return cls(src_h, src_w, (src_h - crop_h) // 2, (src_w - crop_w) // 2, crop_h, crop_w, height, width)

    def _apply(self, frame: np.ndarray, resample) -> np.ndarray:
        if frame.shape[:2] != (self.src_h, self.src_w):
            raise ValueError(f"frame {frame.shape[:2]} does not match the crop source {(self.src_h, self.src_w)}")
        cropped = frame[self.top : self.top + self.crop_h, self.left : self.left + self.crop_w]
        if cropped.shape[:2] == (self.height, self.width):
            return cropped
        return np.asarray(Image.fromarray(cropped).resize((self.width, self.height), resample))

    def rgb(self, frames: np.ndarray) -> np.ndarray:
        return np.stack([self._apply(f, Image.Resampling.LANCZOS) for f in frames])

    def masks(self, masks: np.ndarray) -> np.ndarray:
        return np.stack([self._apply(m.astype(np.uint8) * 255, Image.Resampling.NEAREST) > 127 for m in masks])

    def depth(self, depth: np.ndarray) -> np.ndarray:
        return np.stack([self._apply(d.astype(np.float32), Image.Resampling.NEAREST) for d in depth])

    def intrinsics(self, k: list[float]) -> list[float]:
        fx, fy, cx, cy = k
        sx, sy = self.width / self.crop_w, self.height / self.crop_h
        return [fx * sx, fy * sy, (cx - self.left) * sx, (cy - self.top) * sy]


def fit_length(x: np.ndarray, n: int, what: str) -> np.ndarray:
    if x.shape[0] < n:
        raise ValueError(f"{what} has {x.shape[0]} frames at 24 fps, needs {n}")
    return x[:n]


def write_video(frames: np.ndarray, path: str | Path, fps: float = FPS, crf: int = 12) -> Path:
    """``(T, H, W, 3)`` uint8 -> H.264 mp4 (near-lossless by default; SFT targets are re-encoded by the VAE)."""
    import av

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=int(round(fps)))
        codec = getattr(stream, "codec_context", stream)
        codec.width, codec.height = frames.shape[2], frames.shape[1]
        codec.pix_fmt = "yuv420p"
        codec.options = {"crf": str(crf), "preset": "veryfast"}
        for frame in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def load_masks(path: str | Path, fps: float) -> np.ndarray:
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path) as data:
            masks = data["masks"].astype(bool)
    elif path.suffix == ".npy":
        masks = np.load(path).astype(bool)
    else:
        frames, container_fps = read_video(path)
        fps = fps or container_fps
        masks = frames.mean(axis=-1) > 127
    return resample_to_fps(masks, fps)


def load_depth(path: str | Path, fps: float) -> np.ndarray:
    with np.load(path) as data:
        return resample_to_fps(data["depth"].astype(np.float32), fps)


def load_poses(value, fps: float | None = None) -> np.ndarray | None:
    if value is None:
        return None
    poses = np.load(value) if isinstance(value, str) else np.asarray(value, dtype=np.float64)
    poses = np.asarray(poses, dtype=np.float64).reshape(-1, 4, 4)
    return resample_to_fps(poses, fps) if fps else poses
