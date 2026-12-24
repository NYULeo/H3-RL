"""miles plug-in: the task reward as ``--custom-rm-path h3miles.rewards.miles_rm.task_rm``.

    --custom-rm-path h3miles.rewards.miles_rm.task_rm
    --custom-rm-args configs/rewards.yaml       # this module's config (weights, backends, pool placement)
    --reward-key total                          # the scalar GRPO normalizes; every sub-score is logged too

Scoring runs in a pool of Ray actors built on miles' ``AsyncRewardActorPool``, so ``--use-output-store`` works
unchanged (the pool reads stored rollouts for the actor). Two things differ from the built-in rewards:

* each actor gets the row's ``metadata["h3miles"]`` (white-model render, masks, poses, references) through the
  ``prompts`` channel, JSON-encoded next to the prompt, because the pool forwards only media and prompts;
* the pool returns per-sample dicts instead of floats, so components and sub-scores reach the rollout logs and
  :func:`h3miles.advantages.pairwise_post_process`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from functools import lru_cache

import torch

from .config import RewardsConfig, load_rewards_config
from .context import RewardContext, downscale_frames, fit_aux, frame_indices, generated_frames, load_aux

logger = logging.getLogger(__name__)

META_KEY = "h3miles"


class TaskRewardActor:
    """Ray actor body: ``score_batch(outputs, payloads) -> list[dict]``."""

    required_media = frozenset({"visual"})

    def __init__(self, config_path: str | None = None, config: dict | None = None):
        from .. import typed_yaml
        from .composite import build_reward

        self.cfg: RewardsConfig = (
            typed_yaml.build(RewardsConfig, config, "") if config is not None else load_rewards_config(config_path)
        )
        torch.set_num_threads(max(1, self.cfg.pool.cpu_threads_per_worker))
        device = torch.device("cuda" if torch.cuda.is_available() and self.cfg.pool.gpus_per_worker > 0 else "cpu")
        self.reward = build_reward(self.cfg, device)
        self._aux = lru_cache(maxsize=8)(self._load_aux)  # a clip is up to 0.8 GB decoded; its versions come together

    def _load_aux(self, meta_json: str):
        return load_aux(json.loads(meta_json), self.cfg.use_target)

    def score_one(self, visual, payload: dict) -> dict[str, float]:
        t0 = time.perf_counter()
        frames = downscale_frames(generated_frames(visual), self.cfg.resize_short_side)
        meta = payload["meta"]
        aux = self._aux(json.dumps(meta, sort_keys=True))
        aux = fit_aux(aux, frames.shape[0], tuple(frames.shape[-2:]))
        idx = frame_indices(frames.shape[0], self.cfg.frame_stride, self.cfg.max_frames)
        t1 = time.perf_counter()
        out = self.reward(RewardContext(aux, frames, idx)).flat()
        out["time_prepare"] = t1 - t0  # decode + load / fit the render, masks, depth (cached per sample)
        out["time_score"] = time.perf_counter() - t0
        return out

    def score_batch(self, outputs, prompts: list[str]) -> list[dict[str, float]]:
        # outside the per-sample guard: a missing reward model must stop the run, not score every video 0
        self.reward.load()
        results = []
        for output, raw in zip(outputs, prompts, strict=True):
            payload = json.loads(raw)
            try:
                results.append(self.score_one(output.visual, payload))
            except Exception:  # noqa: BLE001 - one bad sample must not kill the rollout
                logger.exception("task reward failed for %s", payload.get("meta", {}).get("sample_id"))
                results.append({"total": 0.0, "failed": 1.0})
        return results


_POOL_CLASS = None


def _pool_class():
    """Built once (SingletonMeta keys on the class), lazily so this module imports without miles/ray."""
    global _POOL_CLASS
    if _POOL_CLASS is not None:
        return _POOL_CLASS
    from miles.rollout.rm_hub.core import AsyncRewardActorPool
    from miles.utils.misc import SingletonMeta

    class TaskRewardPool(AsyncRewardActorPool, metaclass=SingletonMeta):
        """``AsyncRewardActorPool`` whose ``score`` keeps the per-sample dicts instead of casting to float."""

        def __init__(self, args):
            cfg = load_rewards_config(args.custom_rm_args)
            super().__init__(
                args=args,
                actor_cls=TaskRewardActor,
                actor_kwargs={"config_path": args.custom_rm_args},
                num_workers=cfg.pool.num_workers,
                batch_size=cfg.pool.batch_size,
                num_gpus_per_worker=cfg.pool.gpus_per_worker,
                colocate=False,
                name="h3miles_task",
            )

        async def score(self, outputs, prompts):
            outputs = [self._only_required_fields(o) for o in outputs]
            refs, idxs, depth = [], [], 0
            for start in range(0, len(outputs), self._batch_size):
                i = self._next_actor_idx()
                depth = max(depth, self._inflight[i])
                self._inflight[i] += 1
                idxs.append(i)
                refs.append(
                    self._actors[i].score_batch.remote(
                        outputs[start : start + self._batch_size], prompts[start : start + self._batch_size]
                    )
                )
            import ray

            loop = asyncio.get_running_loop()
            try:
                chunks = await loop.run_in_executor(None, ray.get, refs)
            finally:
                for i in idxs:
                    self._inflight[i] -= 1
            return [r for chunk in chunks for r in chunk], depth

    _POOL_CLASS = TaskRewardPool
    return TaskRewardPool


def payload_for(sample) -> str:
    meta = (sample.metadata or {}).get(META_KEY)
    if meta is None:
        raise ValueError("row metadata has no 'h3miles' block; convert the data with `python -m h3miles.data.convert`")
    return json.dumps({"meta": meta, "prompt": sample.prompt if isinstance(sample.prompt, str) else ""})


async def task_rm(args, samples, **kwargs) -> list[dict[str, float]]:
    """``--custom-rm-path`` entry point (batched: miles passes a list of samples)."""
    from miles.rollout.rm_hub.core import record_reward_queue_depth

    pool = _pool_class()(args)
    results, depth = await pool.score([s.generated_media for s in samples], [payload_for(s) for s in samples])
    record_reward_queue_depth(samples, "h3miles_task", depth)
    return results
