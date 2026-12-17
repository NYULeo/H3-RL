# h3miles

Multi-view reference fine-tuning of **MiniMax H3 Ref2VA** on **[miles_diffusion](https://github.com/radixark/miles_diffusion)**:
SFT → Flow-DPO → Flow-GRPO. The task: scene views, object views, a panorama and a frame-aligned untextured
(white-model) render go in, and the clip that follows the render's geometry, pose and camera with the references'
real appearance comes out. The three failure modes it targets:

| failure | where it is attacked |
| --- | --- |
| **view copy-paste** (a reference view pasted instead of the render's viewpoint) | SFT reference augmentation; DPO `copy_paste` losers; GRPO geometry reward (depth / flow / edges vs the render) |
| **wrong reference / texture crosstalk** | role-labelled prompts; DPO `wrong_object` / `wrong_scene` losers; GRPO appearance reward (right refs up, wrong refs down) |
| **white-model leakage** (gray, flat-shaded surfaces) | DPO `drop_refs` losers; GRPO leakage reward |

This repo is a set of **miles plug-ins plus the offline tools around them**. miles does the distributed work
(FSDP2 trainer, LoRA, SGLang-diffusion rollouts, weight sync, checkpoints); h3miles adds what is specific to this
task. Nothing in miles is modified.

| stage | miles provides | h3miles adds |
| --- | --- | --- |
| data | the Ref2VA row schema and encoder | `h3miles.data.convert`: manifest → grid-exact media, role-labelled prompts, augmented reference variants, reward metadata |
| SFT | `--loss-type sft_loss` (unchanged) | `recipes/sft_ref2va.py`; `h3miles.encode sft` pre-encoder |
| Flow-DPO | `--loss-type custom_loss` hooks, the reference-model forward | the loss (`h3miles.dpo.loss`), a train-pipeline config that runs winner/loser micro-batches (`h3miles.dpo.config`), a cached-pair rollout, the loser builder, the pair encoder, `recipes/dpo_ref2va.py` |
| Flow-GRPO | the whole Ref2VA Flow-GRPO loop | the task reward (`--custom-rm-path`), Pref-GRPO pairwise advantages (`--custom-reward-post-process-path`), `recipes/grpo_ref2va.py` |
| tools | LoRA export | PEFT / diffusers LoRA conversion, a diffusers renderer for losers and evaluation |

## Install

Set up miles first, as its README says (its Docker image is the supported route: CUDA, torch 2.11, the
`sglang-miles` engine, flash-attn). Then, in the same environment:

```bash
pip install -e .            # h3miles (numpy, pillow, pyyaml, av); torch / diffusers / peft come with miles
pip install -e ".[rewards]" # torchvision RAFT, transformers Depth Anything V2 + DINOv2, requests for a VLM judge
```

The recipes also put this checkout on the Ray workers' `PYTHONPATH`, so the plug-ins import on every node.

## Data

One JSON line per clip (`examples/manifest_example.jsonl`; every field is documented in
`h3miles/data/manifest.py`): `caption`, `white_model_video`, `scene_refs`, `object_refs`, and optionally
`target_video` (needed for SFT and as the DPO winner), `panorama`, per-frame `object_mask` / `hand_mask` /
`white_model_depth` / `camera_c2w`, `camera_intrinsics`, reference poses and masks, `hard`, `fps`.

```bash
python -m h3miles.data.convert --manifest data/manifest.jsonl --out /abs/data/h3 \
    --height 384 --width 672 --num-frames 124 --variants 4 --eval-size 16
```

* Every clip is put on H3's grid: 24 fps, exactly `17n + 5` frames, an H3 preset canvas (16:9 at short edge 384 is
  672×384). The target, the render, the masks and the depth go through the **same** centre-crop and resize, so
  they stay pixel-aligned; intrinsics follow the crop.
* Conditions are ordered scene views, object views, panorama, render. H3 labels them `<Picture 1..N>` and `<Video 1>`
  in that order, and the prompt says which is which:
  *"<Picture 1>, <Picture 2> and <Picture 3> show the scene from different viewpoints. <Picture 4> and <Picture 5>
  show the manipulated object … <Video 1> is an untextured render that fixes the geometry, the object pose and the
  camera of every frame: follow it exactly, but render the real materials …"*
* `sft.jsonl` holds one clean and `variants − 1` augmented rows per clip (references dropped, shuffled within a
  role, cropped, rotated, colour-jittered, partially masked: the Saber-style anti-copy augmentation);
  `grpo.jsonl` one clean row per clip without a target; `eval.jsonl` the held-out clips.
* Every row carries `metadata.h3miles`: absolute paths of the render, masks, depth and poses, the condition roles,
  the caption. The rewards and the loser builder read it.
* Paths in the rows are **absolute** (miles' SGLang workers and reward actors open them directly): keep the data on
  a filesystem every node mounts at the same path.

## Stage 1 — SFT

```bash
python -m h3miles.encode sft --rows /abs/data/h3/sft.jsonl --height 384 --width 672 --num-frames 124  # per GPU: --shard i --num-shards 8
python recipes/sft_ref2va.py --data-dir /abs/data/h3 --output-dir /abs/runs/sft
python -m h3miles.tools.lora peft      --ckpt-dir /abs/runs/sft/<run>/ckpt/iter_XXXXXXX --out /abs/runs/sft/peft --rank 64 --alpha 128
python -m h3miles.tools.lora diffusers --ckpt-dir /abs/runs/sft/<run>/ckpt/iter_XXXXXXX --out /abs/runs/sft/lora.safetensors --rank 64 --alpha 128
```

This is miles' own Ref2VA LoRA SFT (velocity MSE on video and audio, LoRA r=64 / α=128 on `transformer_ref`). The
pre-encode step is optional — miles encodes cache misses in-run — but it writes the same cache under miles' own
keys and avoids the encoder issue described under *Known issue*. Each encode process holds H3's encoders
(Qwen3-VL text encoder, video and audio VAEs) on one GPU, as miles' own encode actors do.

## Stage 2 — Flow-DPO

```bash
python -m h3miles.dpo.losers build --rows /abs/data/h3/sft.jsonl --lora /abs/runs/sft/lora.safetensors \
    --rewards configs/rewards.yaml --height 384 --width 672 --num-frames 124      # per GPU: --shard i --num-shards 8
python -m h3miles.dpo.losers merge --rows /abs/data/h3/sft.jsonl                  # -> /abs/data/h3/dpo/dpo_pairs.jsonl
python -m h3miles.encode dpo --rows /abs/data/h3/dpo/dpo_pairs.jsonl --height 384 --width 672 --num-frames 124
python recipes/dpo_ref2va.py --data-dir /abs/data/h3 --sft-adapter /abs/runs/sft/peft --output-dir /abs/runs/dpo
```

**Pairs.** The winner is the ground-truth clip. Losers are rendered by the SFT policy (diffusers' H3 modular
pipeline with the SFT LoRA) from a perturbed request — another sample's object views (`wrong_object`), another
sample's scene views and panorama (`wrong_scene`), the render alone (`drop_refs`) — or, for `copy_paste`, the lowest
geometry-reward render of `--copy-paste-candidates` seeds of the correct request (`--copy-paste-hard-only` limits
it to rows marked `hard`). Every pair keeps the **correct** request: DPO learns "given these references, not that".

**How it runs in miles.**

* `--loss-type custom_loss` with `h3miles.dpo.loss.prepare_dpo_batch` / `dpo_loss_formula`. One micro-batch is one
  pair; both members are noised at one grid index with one noise draw, so the comparison is about the targets alone.
  The loss is Diffusion-DPO on the rectified-flow velocity error:
  `−log σ(−β/2 · [(e_w − e_w^ref) − (e_l − e_l^ref)]) + sft_weight · e_w`, with `e` miles' SFT reduction of the
  video stream (the soundtrack is fed, not scored).
* miles' H3 config packs one sample per forward, so `--train-pipeline-config-path h3miles.dpo.config.H3DPOTrainPipelineConfig`
  subclasses it: a DPO micro-batch runs the inherited forward once per member against the same packed conditioning
  (sequence parallelism and the native packed model are untouched); every other batch takes the parent path. Its
  `validate_args` applies the parent's SFT checks to DPO runs.
* The reference is the frozen SFT model (`--ref-mode ref --ref-load MiniMaxAI/MiniMax-H3 --ref-lora-adapter-path <SFT>`);
  the policy continues from the same adapter (`--lora-adapter-path`). `--ref-to-base` uses the base model instead
  (`--ref-mode lora_base`, no second copy). Add `--extra-args "--ref-cpu-offload"` when memory is short. A pair
  costs four H3 forwards (two members × policy and reference) and one backward.
* miles seats its SFT encoders only for `sft_loss`, so DPO is `--train-only` over pairs pre-encoded by
  `h3miles.encode dpo` (the loser is encoded with the winner's seed, so both share their conditioning exactly); the
  rollout `h3miles.dpo.rollout` serves them and names the encode command on a cache miss.
* Logged per step: `dpo_logit`, `dpo_accuracy` and per-kind `dpo_accuracy_<kind>`, policy and reference errors of
  both members. `--beta 2000` is a starting point: if `dpo_accuracy` saturates at once and the logit explodes, lower
  it; if nothing moves, raise it or the learning rate.

## Stage 3 — Flow-GRPO

```bash
python recipes/grpo_ref2va.py --data-dir /abs/data/h3 --init-adapter /abs/runs/dpo/peft --output-dir /abs/runs/grpo --num-nodes 2
```

miles' Ref2VA Flow-GRPO recipe (SGLang rollouts of 10 steps, LoRA IPC weight sync, output store), with the SDE
moved earlier — a random contiguous 3-step window inside steps 0–5 (`--sde-window 0,6`; miles' recipe uses `0,9`),
where layout and materials are decided, as the plan recommends — and:

* `--custom-rm-path h3miles.rewards.miles_rm.task_rm --custom-rm-args configs/rewards.yaml --reward-key total`:
  the composite reward, scored by a pool of Ray actors built on miles' `AsyncRewardActorPool` (so the output store
  works unchanged). Each actor gets the row's `metadata.h3miles`; every sub-score is logged as
  `rollout/reward/<name>_mean`. miles reserves its colocated reward slots for built-in rewards, so the actors run
  on CPU next to the colocated GPUs (`pool.gpus_per_worker` > 0 to put them on GPUs outside the placement group).
  * **geometry** — Depth Anything V2 depth and RAFT flow of the output against the render's (and its depth when
    given), plus edge agreement: copying a reference view breaks all three.
  * **appearance** — DINOv2 features of the object region (masks) against the object views and of the background
    against the scene views (or the matching panorama crop), each reference weighted by viewpoint when poses are
    given; penalties when the object region looks more like the scene references than the object references (or
    the reverse) and when the hand region looks like the object.
  * **leakage** — gray, low-texture, flat-shaded object regions.
  * optional **quality** callable and **VLM** judge (OpenAI-compatible endpoint), both off by default.
* `--custom-reward-post-process-path h3miles.advantages.pairwise_post_process` (unless `--no-pairwise`): each
  rollout's advantage is its weighted pairwise win rate against its group, normalized and clipped (Pref-GRPO style),
  so a reward with a larger range cannot dominate and near-identical rollouts are not blown apart by a tiny std.
* `--kl-beta` > 0 anchors to the init adapter's model (a second, CPU-offloaded H3 copy).

`scripts/run_pipeline.sh` chains everything (data, three stages, exports, final renders).

## A profiled GRPO trial

```bash
# no real data yet? a synthetic set with the production request shapes (canvas, frames, 3 + 3 views + panorama)
python -m h3miles.tools.synthetic --out /abs/data/synthetic --num 64
python -m h3miles.data.convert --manifest /abs/data/synthetic/manifest.jsonl --out /abs/data/h3_syn \
    --height 384 --width 672 --num-frames 124 --variants 1

python recipes/grpo_trial.py --data-dir /abs/data/h3_syn --output-dir /abs/runs/trial --num-gpus-per-node 2  # 2 GPUs
python recipes/grpo_trial.py --data-dir /abs/data/h3_syn --output-dir /abs/runs/trial                         # 8 GPUs
python recipes/grpo_trial.py --data-dir /abs/data/h3_syn --output-dir /abs/runs/trial --num-nodes 2           # 16 GPUs
```

`recipes/grpo_trial.py` is the GRPO recipe with its per-request shapes untouched (canvas, frames, references,
groups of 8, 10 steps, SDE window, LoRA, TP-2 engines with 2 requests in flight, colocated) for 4 steps, without
eval. The batch is the production 32 prompts from 16 GPUs up and 2 prompts per engine below (16 videos per engine
and step, the size of miles' own 2-GPU H3 recipe); on 2 GPUs the FSDP master copy and gradient reduce are bf16, as in
that recipe, because an fp32 copy of the 31B DiT does not fit. It adds:

* miles' dashboard on (`--use-miles-dashboard`): every Timer phase of the rollout manager and the train ranks, each
  sample's generate / deserialize / reward span, and NVML utilization, memory and power of the first node's GPUs;
* every metric miles logs mirrored to `metrics.jsonl` (`MILES_METRICS_JSONL`), including `perf/*` and the reward's
  per-component wall times (`rollout/reward/time_*`);
* at the end, even after a failure, `h3miles.tools.profile_report` writes into `<output-dir>/<run>/profile/`:
  `report.md` (step wall time, throughput and projected hours for 80 steps, seconds per step per phase, GPU
  utilization during rollout / training / weight sync, peak memory, per-sample generate and reward latency, how many
  of the engines' request slots were busy, reward cost per component), `report.json`, and miles' interactive
  `timeline.html`.

Step 0 (engine start-up, first weight sync, allocator warm-up) is left out of the numbers (`--warmup-steps`).
`--reward stub` swaps the reward models for weight-free stand-ins to separate their cost from the rest;
`--no-deterministic` drops `--deterministic-mode` to see what it costs. While the trial runs,
`python -m miles.dashboard.viewer --workspace <profile>/dashboard --serve --port 8000` shows the timeline live.
For kernel-level traces of the slowest phase, run that phase under `nsys` or the PyTorch profiler; miles has no
profiler switch of its own.

## Inspecting a checkpoint

```bash
python -m h3miles.tools.render --rows /abs/data/h3/eval.jsonl --lora /abs/runs/grpo/lora.safetensors \
    --height 384 --width 672 --num-frames 124 --out renders/
```

`h3miles.tools.lora diffusers` writes the training alpha into the file's metadata, where diffusers' H3 LoRA loader
reads it (miles' exporter alone loads at α = r, i.e. at half strength for r=64 / α=128).

## Known issue: miles + sglang-miles reference encoding

With miles at `0c21958` (Dec 11) and the `sglang-miles` branch as of Dec 14, miles' Ref2VA SFT encoder
(`miles/rollout/encoder_hub/h3/ref2va.py::_reference_request`) hands SGLang's `minimax_h3_prepare_for_queue` a
request without `sampling_params`, which SGLang reads for **image** references; every Ref2VA row with an image
condition then fails to encode with `AttributeError: ... no attribute 'sampling_params'`. miles' own CPU test stubs
the SGLang planner, so it does not catch this. `tests/test_convert.py` reproduces it against the real code.
`h3miles.compat` wraps the function (retrying only that error with an empty `sampling_params`, i.e. SGLang's
default reference resize), and `h3miles.encode` applies it. Pre-encode SFT with `h3miles.encode sft` and the SFT
run never calls the encoder; or patch that one line in miles (`SimpleNamespace(extra=..., sampling_params=SimpleNamespace())`);
or pin an `sglang-miles` commit that matches your miles commit.

## What has been tested, and what has not

`pytest` (37 tests, CPU) runs against the real miles and sglang-miles code, not mocks of it:

* all four recipe command lines (SFT, DPO, GRPO, the profiled trial) go through miles' `load_fsdp_args` → `set_default_diffusion_args` →
  `miles_validate_args` with the real configs (only the output store and the `_flash_4` attention backend, which
  need a GPU image, are left out of the GRPO line);
* the DPO prepare hook, `H3DPOTrainPipelineConfig` on top of miles' real `H3TrainPipelineConfig.compute_noise_pred`
  over a real SGLang Ref2VA packed layout, miles' input-dtype casting, the formula, miles' metric buffer, backward
  and a few optimizer steps — with a stand-in for the DiT that has the native model's call signature;
* converted rows through miles' dataset loader, its media checks and SGLang's H3 request validation and queue
  planning (which probes every condition file);
* `task_rm` through a real Ray `AsyncRewardActorPool`, the pairwise post-process, the DPO rollout and its cache
  keys, the LoRA conversions (a DCP checkpoint → PEFT adapter loaded by `PeftModel`, → diffusers file), and the
  loser builder's loop with a stand-in renderer, the synthetic data generator, and the profile report (including
  miles' timeline viewer) on hand-made dashboard files.

**Not run**: anything on GPUs, anything with the H3 weights, an actual miles job (SFT, DPO or GRPO), SGLang engines,
the diffusers renderer, and the real reward backends (the tests use weight-free stand-ins). Expect to tune memory
flags (`--ref-cpu-offload`, SP size, micro-batching) and the reward weights on the first real runs, and check the
first DPO and GRPO steps' logs (`dpo_logit`, `rollout/reward/*`) before long runs.

## Layout

```
h3miles/
  data/       manifest, grid-exact media, prompts, augmentation, convert
  dpo/        loss (custom loss hooks), config (H3 member loop), rollout, cache keys, losers
  rewards/    geometry / appearance / leakage / panorama / VLM, composite, miles_rm (Ray pool), config
  tools/      lora (PEFT + diffusers), render (diffusers H3 pipeline), synthetic (trial data), profile_report
  advantages.py  encode.py  compat.py  typed_yaml.py
recipes/      sft_ref2va.py, dpo_ref2va.py, grpo_ref2va.py, grpo_trial.py (miles execute_train launchers)
configs/      rewards.yaml
scripts/      run_pipeline.sh
tests/
```

## License

Code: Apache-2.0. MiniMax-H3 weights, every adapter trained from them, and everything they generate (rollouts,
DPO losers) fall under the MiniMax H3 Community License — read `NOTICE` before training or shipping anything.
