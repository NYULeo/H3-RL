"""A fix for a miles / sglang-miles mismatch, applied only by the h3miles offline encoder.

miles' H3 Ref2VA SFT encoder (``miles.rollout.encoder_hub.h3.ref2va._reference_request``, miles at 0c21958) hands
SGLang's ``minimax_h3_prepare_for_queue`` a request object without ``sampling_params``; the sglang-miles branch
reads ``batch.sampling_params`` when it plans an *image* reference, so any Ref2VA row with an image condition
fails to encode there with ``AttributeError: ... no attribute 'sampling_params'``. (miles' own CPU test stubs the
SGLang planner, which is why it does not see this.)

``patch_reference_request()`` wraps that function: it calls the original, and only on that exact error redoes the
request with an empty ``sampling_params`` - SGLang then uses its default reference resize mode, which is what the
original call meant. Pre-encoding with ``python -m h3miles.encode`` therefore never trips over it, and a miles SFT
run over a fully pre-encoded cache never calls the encoder at all.
"""

from __future__ import annotations

from types import SimpleNamespace


def _reference_request_with_sampling_params(sample, media_clip: dict, seed: int):
    from miles.rollout.encoder_hub.h3 import common, ref2va
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.prequeue import (
        minimax_h3_prepare_for_queue,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.request_validation import (  # noqa: E501
        minimax_h3_validate_canonical_request,
    )

    height, width = media_clip["video"].shape[-2:]
    canonical = minimax_h3_validate_canonical_request(
        task="ref2va",
        prompt=sample.prompt,
        conditions=sample.conditions,
        target={
            **ref2va._target_canvas_spec(height, width),
            "duration_seconds": common.target_duration_seconds(media_clip),
        },
        seed=seed,
    )
    batch = SimpleNamespace(extra={"minimax_h3_canonical_request": canonical}, sampling_params=SimpleNamespace())
    return batch, minimax_h3_prepare_for_queue(batch)


def patch_reference_request() -> bool:
    """Idempotent; returns whether the wrapper is installed."""
    from miles.rollout.encoder_hub.h3 import ref2va

    original = ref2va._reference_request
    if getattr(original, "_h3miles_wrapped", False):
        return True

    def reference_request(sample, media_clip, seed):
        try:
            return original(sample, media_clip, seed)
        except AttributeError as error:
            if "sampling_params" not in str(error):
                raise
            return _reference_request_with_sampling_params(sample, media_clip, seed)

    reference_request._h3miles_wrapped = True
    ref2va._reference_request = reference_request
    return True
