import numpy as np
import torch

from h3miles.rewards.appearance import AppearanceReward, view_weights
from h3miles.rewards.backends import StubDepth, StubFeatures, StubFlow
from h3miles.rewards.composite import CompositeReward
from h3miles.rewards.config import AppearanceRewardConfig, GeometryRewardConfig, LeakageRewardConfig
from h3miles.rewards.context import Reference, RewardContext, SampleAux, frame_indices
from h3miles.rewards.geometry import GeometryReward, pearson
from h3miles.rewards.leakage import LeakageReward
from h3miles.rewards.panorama import perspective_from_equirect


def scene(T=6, H=32, W=48, shift=0, textured=True, seed=0):
    rng = np.random.default_rng(seed)
    bg = torch.from_numpy(rng.random((3, H, W))).float() * 0.5 + 0.25
    frames, masks = [], []
    for t in range(T):
        f = bg.clone()
        if not textured:
            f[:] = 0.4
        m = torch.zeros(H, W, dtype=torch.bool)
        x0 = 4 + 3 * t + shift
        m[10:22, x0 : x0 + 10] = True
        f[:, m] = torch.tensor([0.9, 0.1, 0.1])[:, None] if textured else 0.6
        frames.append(f)
        masks.append(m)
    return torch.stack(frames), torch.stack(masks)


def make_aux(white, mask):
    obj = torch.zeros(3, 24, 24)
    obj[:] = torch.tensor([0.9, 0.1, 0.1])[:, None, None]
    obj += 0.05 * torch.rand(3, 24, 24)
    bg = scene()[0][0]
    return SampleAux("x", "caption", white, object_mask=mask, scene_refs=[Reference(bg)], object_refs=[Reference(obj)])


def objectness(frames):
    """Test depth stand-in: how far each pixel is from the frame's median color (the box pops out in both)."""
    med = frames.flatten(2).median(dim=2).values[..., None, None]
    return (frames - med).abs().sum(1)


def centroid_flow(first, second):
    """Test flow stand-in: the displacement of the objectness centroid, everywhere."""

    def centroid(x):
        o = objectness(x)
        o = o / o.flatten(1).sum(1)[:, None, None]
        ys, xs = torch.meshgrid(torch.arange(x.shape[-2]).float(), torch.arange(x.shape[-1]).float(), indexing="ij")
        return torch.stack([(o * xs).flatten(1).sum(1), (o * ys).flatten(1).sum(1)], dim=1)

    d = centroid(second) - centroid(first)
    return d[:, :, None, None].expand(-1, -1, *first.shape[-2:]).clone()


def test_geometry_prefers_aligned_motion():
    gen, mask = scene()
    white, _ = scene(textured=False)
    shifted, _ = scene(shift=12)
    static = gen[:1].expand(6, -1, -1, -1).clone()  # a pasted still: right look, no motion
    reward = GeometryReward(GeometryRewardConfig(), objectness, centroid_flow)
    aux = make_aux(white, mask)
    idx = frame_indices(6, 1, 8)
    good = reward(RewardContext(aux, gen, idx))
    bad = reward(RewardContext(aux, shifted, idx))
    pasted = reward(RewardContext(aux, static, idx))
    assert good["geometry"] > bad["geometry"]
    assert good["geometry/flow"] > pasted["geometry/flow"]
    assert set(good) >= {"geometry/depth", "geometry/flow", "geometry/edge"}


def test_stub_backends_shapes():
    x = torch.rand(2, 3, 16, 24)
    assert StubDepth()(x).shape == (2, 16, 24)
    assert StubFlow()(x, x).shape == (2, 2, 16, 24)
    cls, patches = StubFeatures(grid=4)(x)
    assert cls.shape[0] == 2 and patches.shape[:3] == (2, 4, 4)


def test_leakage_flags_gray_render_copy():
    gen, mask = scene()
    white, _ = scene(textured=False)
    aux = make_aux(white, mask)
    idx = frame_indices(6, 1, 8)
    reward = LeakageReward(LeakageRewardConfig())
    assert reward(RewardContext(aux, gen, idx))["leakage"] > reward(RewardContext(aux, white.clone(), idx))["leakage"]


def test_appearance_detects_swapped_textures():
    gen, mask = scene()
    white, _ = scene(textured=False)
    aux = make_aux(white, mask)
    swapped = gen.clone()
    bg = scene()[0][0]
    for t in range(6):
        obj_region = mask[t]
        swapped[t][:, obj_region] = bg[:, obj_region]  # scene texture pasted onto the object
        swapped[t][:, ~obj_region] = torch.tensor([0.9, 0.1, 0.1])[:, None]  # object color spilled on the scene
    reward = AppearanceReward(AppearanceRewardConfig(), StubFeatures())
    idx = frame_indices(6, 1, 8)
    good = reward(RewardContext(aux, gen, idx))
    bad = reward(RewardContext(aux, swapped, idx))
    assert good["appearance"] > bad["appearance"]
    assert bad["appearance/crosstalk"] > good["appearance/crosstalk"]


def test_view_weights_favor_closest_reference():
    def pose(direction):
        c2w = np.eye(4)
        c2w[:3, 2] = np.asarray(direction) / np.linalg.norm(direction)
        return c2w

    refs = [
        Reference(torch.zeros(3, 2, 2), pose([0, 0, 1])),
        Reference(torch.zeros(3, 2, 2), pose([1, 0, 0])),
    ]
    w = view_weights(np.array([0.1, 0, 1.0]) / np.linalg.norm([0.1, 0, 1.0]), refs, 0.1)
    assert w[0] > 0.9
    assert torch.allclose(view_weights(None, refs, 0.1), torch.tensor([0.5, 0.5]))


def test_panorama_forward_view_samples_center():
    pano = torch.zeros(3, 64, 128)
    pano[0, :, 60:68] = 1.0  # a red stripe at longitude 0 (panorama center)
    view = perspective_from_equirect(pano, np.eye(3), 30.0, (16, 16))
    assert view.shape == (3, 16, 16)
    assert view[0, :, 7:9].mean() > 0.5


def test_composite_weights_and_nan():
    fns = {"geometry": lambda ctx: {"geometry": 0.8}, "vlm": lambda ctx: {"vlm": float("nan")}}
    comp = CompositeReward({"geometry": 1.0, "vlm": 1.0}, fns)
    res = comp(None)
    assert res.total == 0.8  # a failed judge drops out instead of poisoning the total
    flat = res.flat()
    assert {k: v for k, v in flat.items() if not k.startswith("time_")} == {
        "total": 0.8,
        "geometry": 0.8,
        "vlm": flat["vlm"],
    }
    assert set(flat) >= {"time_geometry", "time_vlm"} and flat["time_geometry"] >= 0  # per-component wall time


def test_pearson_masked():
    a = torch.arange(10.0)[None]
    assert torch.allclose(pearson(a, 2 * a + 1), torch.tensor([1.0]))
