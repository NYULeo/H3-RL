"""A manifest from the public grey-box dataset ``Enderfga/SolarRenderer-Data`` (its Magpie part).

    python -m h3miles.data.magpie --tars /abs/data/magpie --out /abs/data/magpie_clips --num 336 --eval-size 16
    python -m h3miles.data.convert --manifest /abs/data/magpie_clips/manifest.jsonl --out /abs/data/h3 \
        --height 384 --width 672 --num-frames 124 --variants 1 --eval-size 16

Every clip in the tars is a game recording (``render.mp4``), the same clip as an untextured grey box
(``condition.mp4``) and a prompt; 158 frames, 24 fps, 1344x768. That gives a row

* the grey box as the white-model render and the recording as the target, over a window in the middle of the clip;
* the frames just outside that window as scene references: the same place at another moment, never a target frame;
* the prompt's ``summary`` as the caption, without the sentences that number the dataset's own inputs.

The dataset has no object pictures and no masks, so these rows train "follow the render, look like the scene"; the
object half of the reward (object similarity, crosstalk, hands) needs clips that have them.

Clips are taken from the scenes in turn. The evaluation clips come last and from scenes the training clips never show
(``convert --eval-size`` holds out the last rows). Clips whose references already look like the whole window are left
out: there a pasted reference is a correct answer.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import tarfile
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import islice, zip_longest
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from PIL import Image

from .media import FPS, is_valid_num_frames, read_video, write_video

PARTS = ("render.mp4", "condition.mp4", "json")
SECTIONS = (
    "subject_definitions",
    "summary",
    "retention_analysis",
    "detailed_description",
    "overall_soundscape",
    "non_diegetic_music",
)


@dataclass(frozen=True)
class Clip:
    tar: str
    key: str  # member name up to the first dot
    scene: str

    @property
    def sample_id(self) -> str:
        return "magpie_" + re.sub(r"[^A-Za-z0-9_-]", "_", self.key.rsplit("/", 1)[-1])


def scan(tar_path: Path) -> list[Clip]:
    """The complete clips of one tar. The scene is read off names like ``scene19_player11_018250``."""
    parts: dict[str, set[str]] = defaultdict(set)
    with tarfile.open(tar_path) as tar:
        for member in tar:
            folder, _, name = member.name.rpartition("/")
            stem, _, part = name.partition(".")
            if member.isfile() and part in PARTS:
                parts[f"{folder}/{stem}" if folder else stem].add(part)
    clips = []
    for key, found in parts.items():
        if found == set(PARTS):
            scene = re.search(r"scene\d+", key)
            clips.append(Clip(str(tar_path), key, scene.group(0) if scene else tar_path.stem))
    return clips


def split_order(clips: list[Clip], eval_size: int, seed: int) -> tuple[list[Clip], list[Clip]]:
    """``(train, eval)`` candidates, scenes in turn. Evaluation scenes are left out of training."""
    rng = random.Random(seed)
    by_scene: dict[str, list[Clip]] = defaultdict(list)
    for clip in sorted(clips, key=lambda c: c.key):
        by_scene[clip.scene].append(clip)
    scenes = sorted(by_scene)
    rng.shuffle(scenes)
    for scene in scenes:
        rng.shuffle(by_scene[scene])
    # the smallest scenes, a quarter of them at most, until there are three times the clips wanted (some get skipped)
    held: list[str] = []
    if eval_size and len(scenes) > 1:
        for scene in sorted(scenes, key=lambda s: len(by_scene[s])):
            if held and (sum(len(by_scene[s]) for s in held) >= 3 * eval_size or len(held) >= max(1, len(scenes) // 4)):
                break
            held.append(scene)

    def in_turn(names: list[str]) -> list[Clip]:
        return [c for group in zip_longest(*(by_scene[s] for s in names)) for c in group if c is not None]

    train = in_turn([s for s in scenes if s not in held])
    if eval_size and not held:  # one scene only: evaluation clips are new, their scene is not
        cut = min(3 * eval_size, len(train) // 4)
        return train[cut:], train[:cut]
    return train, in_turn(held)


def caption_of(prompt: str) -> str:
    """The ``summary`` (else ``detailed_description``) in plain words: no tags, no ``<Video n>`` sentences."""
    marks = [(m.start(), m.end(), m.group(1)) for m in re.finditer(rf"^\s*({'|'.join(SECTIONS)}):", prompt, re.M)]
    if not marks:
        marks = [(0, 0, "summary")]
    ends = [m[0] for m in marks[1:]] + [len(prompt)]
    text = {name: prompt[end:stop] for (_, end, name), stop in zip(marks, ends, strict=True)}
    for name in ("summary", "detailed_description"):
        plain = re.sub(r"\[[^\]]*\]", " ", text.get(name, ""))
        kept = [s for s in re.split(r"(?<=[.!?])\s+", " ".join(plain.split())) if s and not re.search(r"<\w+ \d+>", s)]
        if kept:
            return " ".join(kept)
    return ""


def _small(frames: np.ndarray) -> np.ndarray:
    """``(N, 36, 64)`` luminance in [0, 1]: enough to see whether the view changed."""
    grays = [Image.fromarray(f).convert("L").resize((64, 36), Image.Resampling.BOX) for f in frames]
    return np.stack([np.asarray(g, dtype=np.float32) for g in grays]) / 255.0


def view_change(refs: np.ndarray, window: np.ndarray) -> float:
    """How far a typical frame of the window is from its nearest reference (mean absolute luminance difference)."""
    picks = window[np.linspace(0, len(window) - 1, 9).round().astype(int)]
    diff = np.abs(_small(picks)[:, None] - _small(refs)[None]).mean((-1, -2))
    return float(np.median(diff.min(1)))


def prepare(clip: Clip, out: str, num_frames: int, min_change: float) -> dict:
    """Write one clip's media. Returns its manifest row, or ``{"skip": reason}``."""
    folder = Path(out) / "clips" / clip.sample_id
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(clip.tar) as tar:
            data = {part: tar.extractfile(f"{clip.key}.{part}").read() for part in PARTS}
        record = json.loads(data["json"])
        caption = caption_of(record.get("prompt") or "")
        if not caption:
            return {"skip": "no caption"}
        videos = {}
        for part in ("render.mp4", "condition.mp4"):
            path = Path(tmp) / part
            path.write_bytes(data[part])
            videos[part], fps = read_video(path)
            if abs(fps - FPS) > 0.01:
                return {"skip": f"{fps:g} fps"}
    render, box = videos["render.mp4"], videos["condition.mp4"]
    if render.shape != box.shape:
        return {"skip": "render and grey box differ in size"}
    spare = len(render) - num_frames
    if spare < 2:
        return {"skip": "too short"}
    start = spare // 2
    window = slice(start, start + num_frames)
    refs = render[[0, len(render) - 1]]
    change = view_change(refs, render[window])
    if change < min_change:
        return {"skip": "the view hardly changes"}
    folder.mkdir(parents=True, exist_ok=True)
    write_video(render[window], folder / "target.mp4")
    write_video(box[window], folder / "white.mp4")
    for i, ref in enumerate(refs):
        Image.fromarray(ref).save(folder / f"scene_{i}.jpg", quality=95)
    return {
        "id": clip.sample_id,
        "caption": caption,
        "white_model_video": f"clips/{clip.sample_id}/white.mp4",
        "target_video": f"clips/{clip.sample_id}/target.mp4",
        "scene_refs": [f"clips/{clip.sample_id}/scene_{i}.jpg" for i in range(len(refs))],
        "object_refs": [],
        "hard": change >= 3 * min_change,
        "fps": FPS,
        "scene": clip.scene,
        "view_change": round(change, 4),
    }


def collect(pool, clips: list[Clip], want: int, skipped: Counter, *args) -> list[dict]:
    """The first ``want`` usable clips, in order, working on a few more than needed at a time."""
    rows: list[dict] = []
    todo = iter(clips)
    while len(rows) < want:
        batch = list(islice(todo, max(8, want - len(rows))))
        if not batch:
            break
        for clip, row in zip(batch, pool.map(prepare, batch, *([a] * len(batch) for a in args)), strict=True):
            if "skip" in row:
                skipped[row["skip"]] += 1
            elif len(rows) < want:
                rows.append(row)
            print(f"\r{len(rows)}/{want} clips, {sum(skipped.values())} skipped  ({clip.scene})   ", end="", flush=True)
    print()
    return rows


def preview(rows: list[dict], out: Path, count: int = 6) -> Path:
    """One line per clip: reference, reference, grey box, target (middle frame)."""
    lines = []
    for row in [rows[i] for i in np.unique(np.linspace(0, len(rows) - 1, min(count, len(rows))).round().astype(int))]:
        images = [np.asarray(Image.open(out / p)) for p in row["scene_refs"]]
        for name in ("white_model_video", "target_video"):
            frames, _ = read_video(out / row[name])
            images.append(frames[len(frames) // 2])
        lines.append(np.hstack([np.asarray(Image.fromarray(x).resize((448, 256))) for x in images]))
    path = out / "preview.jpg"
    Image.fromarray(np.vstack(lines)).save(path, quality=88)
    return path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tars", required=True, help="folder with magpie-*.tar")
    p.add_argument("--out", required=True)
    p.add_argument("--num", type=int, default=336, help="clips in all, evaluation included")
    p.add_argument("--eval-size", type=int, default=16, help="give the same number to convert")
    p.add_argument("--num-frames", type=int, default=124, help="give the same number to convert")
    p.add_argument("--min-change", type=float, default=0.03, help="skip clips whose view changes less than this")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    if not is_valid_num_frames(a.num_frames):
        raise SystemExit(f"--num-frames {a.num_frames} must be 17n+5 (124, 141, ...)")
    if not 0 <= a.eval_size < a.num:
        raise SystemExit("--eval-size must be smaller than --num")
    clips: list[Clip] = []
    for tar in sorted(Path(a.tars).glob("*.tar")):
        try:
            found = scan(tar)
        except tarfile.ReadError as error:
            raise SystemExit(f"{tar} is not a complete tar ({error}): download it again") from error
        print(f"{tar.name}: {len(found)} clips, {len({c.scene for c in found})} scenes")
        clips += found
    if not clips:
        raise SystemExit(f"no clips in {a.tars}/*.tar")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    train, held = split_order(clips, a.eval_size, a.seed)
    skipped: Counter = Counter()
    with ProcessPoolExecutor(a.workers, get_context("spawn")) as pool:  # fork can hang once torch has threads
        evals = collect(pool, held, a.eval_size, skipped, str(out), a.num_frames, a.min_change) if a.eval_size else []
        rows = collect(pool, train, a.num - a.eval_size, skipped, str(out), a.num_frames, a.min_change)
    if len(evals) < a.eval_size:
        raise SystemExit(f"only {len(evals)} evaluation clips of {a.eval_size}: add tars or lower --min-change")
    if not rows:
        raise SystemExit(f"no usable training clip; skipped: {dict(skipped)}")
    (out / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows + evals))
    shared = {r["scene"] for r in rows} & {r["scene"] for r in evals}
    print(f"skipped: {dict(skipped) or 'none'}")
    print(f"train: {len(rows)} clips from {len({r['scene'] for r in rows})} scenes")
    note = " (also in training)" if shared else ""
    print(f"eval:  {len(evals)} clips from {len({r['scene'] for r in evals})} scenes{note}")
    print(f"first captions:\n  1. {rows[0]['caption']}\n  2. {rows[-1]['caption']}")
    print(f"look at {preview(rows, out)}: reference, reference, grey box, target")
    print(f"manifest: {(out / 'manifest.jsonl').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
