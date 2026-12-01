# Reproducing SpeechAudio LM

This repository contains training and generation for speech→ambient audio (S2A) and
ambient audio→speech (A2S), along with research alternatives and diagnostic controls.
Dataset construction, cascaded baselines and evaluation live in
[SpeechAudioLM](https://github.com/lovenya/SpeechAudioLM).

A clean Git clone is not yet a complete release. Selected learned checkpoints and the exact
dataset/manifests must be obtained separately; public download links and a fully exercised
clean-environment workflow remain release work. The instructions below describe the current
implementation and selected model lineage without claiming a new independent reproduction.

## Environment and inputs

Use `uv` and an explicit environment interpreter. The observed training stack is recorded in
`configs/runtime_environments.json`; `requirements/salm-train-audioldm.in` declares direct
requirements and `requirements/salm-train-audioldm-py312.txt` contains a hash-pinned resolution.
The lock was prepared for the recorded Python/CUDA cluster stack. Adapt and validate it on
a different platform rather than assuming the native binaries are portable.

Run from the repository root. Set `PYTHONPATH` to include the repository and `src` so both
`salm` and the top-level `configs` package can be imported. Throughout this document,
`TRAIN_ENV` means an existing compatible environment path, and `ARTIFACTS` means the external
model-output root configured in `configs/paths.py`:

```bash
export TRAIN_ENV=/path/to/salm-train-audioldm-env
export ARTIFACTS=/path/to/salm-model-artifacts
export SALM_MODEL_OUTPUTS_ROOT="$ARTIFACTS"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

Runtime defaults retain the research workspace. Set these variables before running:

| Variable | Meaning |
| --- | --- |
| `SALM_RUNTIME_ROOT` | Parent of `datasets/`, `manifests/`, `models/`, and `.venvs/` |
| `SALM_DATASET_ROOT` | Exact TTAS root resolving relative media paths |
| `SALM_MANIFEST_ROOT` | Parent of the `a2s/` and `s2a/` clean-v2 manifests |
| `SALM_MODEL_OUTPUTS_ROOT` | Learned weights, features, caches, and generated outputs |
| `SALM_HF_HOME` | Cache containing exact AudioLDM/CLAP snapshots |
| `SALM_AUDIOLDM_PATH`, `SALM_CLAP_PATH`, `SALM_WHISPER_PATH` | Explicit local model directories |
| `SALM_TRAIN_ENV` | Training environment used by `scripts/setup_env.sh` |

For a new Rorqual environment, run `bash scripts/setup_env.sh` yourself on an
internet-capable login node. Other platforms can set `SALM_SKIP_MODULES=1` after
preparing a compatible Python/CUDA stack; the lock still needs platform validation.
The script refuses to alter existing environments. Neither cleanup nor inspection
requires installing packages or recreating environments.
The source data root must resolve each manifest's relative `audio_file` and `speech_file`.
Use exact direction-specific `clean_v2` manifests and preserve row order. Do not recreate
splits or zip A2S/S2A manifests together: their independently filtered pairs differ.

| Split | A2S | S2A |
|---|---:|---:|
| Train | 17,596 | 15,033 |
| Validation | 2,206 | 1,887 |
| Test | 2,197 | 1,878 |

Required pretrained assets are AudioLDM-S full v2, unfused LAION CLAP, and Whisper large-v3.
The environment registry records resolved revisions. Use local assets for offline compute.
Generated media, caches, checkpoints and environment directories belong outside Git.
`configs/release_assets.json` records byte counts and SHA-256 hashes for the six
selected learned artifacts and exact manifests. Download locations are still pending.

## Selected models

Paths below are relative to the external artifact root and identify the saved model
assemblies used by the current examples and generation workflows.

| Component | Relative path |
|---|---|
| S2A model | `runs/s2a_audioldm_whisper_xformer/long100_L2_o2_rorqual_b64_2gpu/checkpoints/checkpoint_last.pt` |
| A2S renderer | `runs/a2s_audioldm_clapseq_xformer/content_concat_v4_rorqual/checkpoints/checkpoint_ep199.pt` |
| CTC encoder | `ctc_probe/ctc_probe_v1/checkpoints/checkpoint_best.pt` |
| Codebook | `content_codebook/codebook_k2048.pt` |
| Flat planner | `content_lm/dedup_k2048_rorqual/checkpoints/checkpoint_best_loss.pt` |
| Hierarchical planner | `content_lm/hier_k2048_s12_rorqual/checkpoints/checkpoint_best_loss.pt` |

S2A completed 70 epochs within a 100-epoch learning-rate schedule; stored epoch is 69.
The A2S renderer completed 200 epochs; stored epoch is 199. Flat/hierarchical planners
trained for 100 epochs and selected minimum-validation-loss checkpoints after 11/12
completed epochs respectively. The planners use the same renderer and codebook.

## Generate

These commands require the matching pretrained assets, learned checkpoints and manifests.
Run neural workloads on a suitable compute allocation. Use fresh output directories.

```bash
uv run --no-project --offline --python "$TRAIN_ENV/bin/python" python -m salm.generate \
    --direction s2a \
    --checkpoint "$ARTIFACTS/runs/s2a_audioldm_whisper_xformer/long100_L2_o2_rorqual_b64_2gpu/checkpoints/checkpoint_last.pt" \
    --split test --num-samples -1 --batch-size 16 \
    --steps 100 --guidance-scale 3.0 --seed 1337 --out-dir "$ARTIFACTS/generated/s2a"

uv run --no-project --offline --python "$TRAIN_ENV/bin/python" python -m salm.generate \
    --direction a2s --model flat \
    --checkpoint "$ARTIFACTS/runs/a2s_audioldm_clapseq_xformer/content_concat_v4_rorqual/checkpoints/checkpoint_ep199.pt" \
    --content-source codebook_lm \
    --content-lm-checkpoint "$ARTIFACTS/content_lm/dedup_k2048_rorqual/checkpoints/checkpoint_best_loss.pt" \
    --ctc-checkpoint "$ARTIFACTS/ctc_probe/ctc_probe_v1/checkpoints/checkpoint_best.pt" \
    --content-lm-temperature 1.0 --content-lm-top-k 1 \
    --split test --num-samples -1 --batch-size 4 \
    --steps 100 --guidance-scale 3.0 --seed 1337 --out-dir "$ARTIFACTS/generated/a2s-flat"
```

For hierarchical generation, use `--model hierarchical` and its matching planner checkpoint.
The checkpoint loader identifies the planner architecture from metadata and rejects a
requested model that disagrees with its weights. Planner checkpoints embed their codebook;
keep them associated with their original CTC/codebook lineage. Greedy code decoding requires
explicit `--content-lm-top-k 1`; the general CLI default also supports sampling experiments.

The historical full A2S test runs generated 256-row chunks with the same seed and a batch
size of four. A single whole-split command is a convenient workflow but does not promise
identical waveform draws to chunked execution: batching, RNG state and library versions
can affect exact samples. Preserve chunk boundaries/settings for exact-output comparisons.

## Train the main models

The stages are independent experiments with fixed upstream dependencies. Rebuilding an
upstream CTC encoder or codebook requires rebuilding downstream token caches and planners;
matching tensor dimensions does not establish compatible token identity.

1. Verify AudioLDM mel/VAE/vocoder operation with `scripts/check_audioldm_stack.py` or the
   speech-specific `scripts/a2s/check_speech_stack.py` before training.
2. Build target latents with `scripts/precompute_latents.py --direction s2a --target audio`
   or `--direction a2s --target speech`, specifying each split. The selected frontend uses
   `--norm-mode none`, mono 16 kHz and a 10.24-second canvas.
3. For S2A, build CLAP targets with `scripts/precompute_clap_targets.py --direction s2a`.
   For A2S, build ambient features and transcript alignment targets with
   `scripts/a2s/precompute_a2s_conditioning.py` for each split.
4. Train the seeded CTC probe, then freeze its selected checkpoint.
5. Train one A2S frame-concat renderer for 200 epochs, compare matched controls across
   saved checkpoints by listening, then freeze it. The selected original is epoch 199.
6. Fit the codebook on training speech features; validate quantized oracle rendering.
7. Build frame-code and run-length caches, then train flat and hierarchical planners.
   They share frozen inputs and do not require each other's weights.

Current CLI examples for the CTC/codebook/planner stages:

```bash
uv run --no-project --offline --python "$TRAIN_ENV/bin/python" python scripts/a2s/train_ctc_probe.py \
    --run-name ctc_probe_v1 --epochs 60 --batch-size 64 --seed 1337

uv run --no-project --offline --python "$TRAIN_ENV/bin/python" python scripts/a2s/build_content_codebook.py \
    --split train --codes 2048 --seed 0 \
    --ctc-checkpoint "$ARTIFACTS/ctc_probe/ctc_probe_v1/checkpoints/checkpoint_best.pt"

uv run --no-project --offline --python "$TRAIN_ENV/bin/python" python scripts/a2s/train_content_lm.py \
    --codebook "$ARTIFACTS/content_codebook/codebook_k2048.pt" --cache-only --encode-batch-size 64

uv run --no-project --offline --python "$TRAIN_ENV/bin/python" python scripts/a2s/train_content_lm_dedup.py \
    --codebook "$ARTIFACTS/content_codebook/codebook_k2048.pt" --cache-only --max-run 32

uv run --no-project --offline --python "$TRAIN_ENV/bin/python" python scripts/a2s/train_content_lm_dedup.py \
    --codebook "$ARTIFACTS/content_codebook/codebook_k2048.pt" --run-name flat-reproduction \
    --epochs 100 --batch-size 64 --d-model 512 --layers 6 --heads 8 --dropout 0.1 \
    --weight-decay 0.01 --max-run 32 --seed 0

uv run --no-project --offline --python "$TRAIN_ENV/bin/python" python scripts/a2s/train_content_lm_hier.py \
    --codebook "$ARTIFACTS/content_codebook/codebook_k2048.pt" --run-name hier-reproduction \
    --stride 12 --epochs 100 --batch-size 64 --d-model 512 --layers 6 --heads 8 \
    --dropout 0.1 --weight-decay 0.01 --max-run 32 --seed 0
```

The two self-contained configs in `configs/reproduce/` preserve the selected saved
training settings while taking runtime paths from the registry. After their upstream
caches and CTC model are ready, run on two GPU ranks:

```bash
uv run --no-project --offline --python "$TRAIN_ENV/bin/python" python -m torch.distributed.run \
    --standalone --nproc-per-node 2 -m salm.train_ldm \
    --config configs/reproduce/a2s_renderer.yaml \
    --override "ctc_checkpoint=$ARTIFACTS/ctc_probe/ctc_probe_v1/checkpoints/checkpoint_best.pt"

uv run --no-project --offline --python "$TRAIN_ENV/bin/python" python -m torch.distributed.run \
    --standalone --nproc-per-node 2 -m salm.train_ldm \
    --config configs/reproduce/s2a.yaml
```

These commands start new runs; they do not resume or replace the reference artifacts.
S2A's config retains its 100-epoch schedule. The selected original stopped after 70;
running all 100 epochs creates a different final checkpoint. Experiment overlays outside
`configs/reproduce/` remain available and may need explicit checkpoint-path overrides.

Renderer configurations merge base A2S, CLAP-sequence XFormer architecture, O2 alignment,
and content-concat overlays in that order. The selected saved renderer configuration sets
200 epochs, 13,600 total optimizer schedule steps, batch 64 per rank with accumulation 2
on two GPUs, conditioner/projector LR 1e-4, U-Net LR 1e-5, seed 1337, full eight-channel
content projection, and transcript cosine alignment weight 1. The checked-in concat overlay
also serves shorter experiments, so its defaults alone do not reproduce the selected run.

S2A uses base S2A, Whisper-XFormer, long100 and O2 overlays. The selected saved configuration
uses batch 64 per rank on two GPUs, accumulation 1, 11,700 total schedule steps and seed
1337. Train on the same 100-epoch schedule even when comparing the selected 70-epoch point;
changing the epoch budget can change a derived learning-rate schedule.

These settings identify recipes, not a guarantee of bitwise-identical retraining across
hardware, numerical libraries, distributed world sizes or random initialization. Select and
report regenerated checkpoints using matched controls and listening, rather than assigning
old measurements to newly trained weights.

## Evaluate and retain evidence

`scripts/export_eval_manifest.py` converts generation manifests into the evaluator schema.
Use `--stage a2s` or `--stage s2a` with `--generation-dir` and `--out-dir`, plus explicit
model/dataset/split labels. Evaluation runs in the companion repository and its separate
environments. Preserve generation settings, sample IDs, output paths, reference manifests,
evaluator configuration and coverage alongside scores.

Retain UTMOS/DNSMOS for speech quality, FAD/KAD/Inception Score for ambient corpus metrics,
and G-Eval's modality/quality/context criteria for their distinct purposes. Judge prompt
versions and mismatched-pair protocols are experimental choices: keep them explicit instead
of silently substituting newer prompts. Historical inter-ASR diagnostics do not measure
contextual correctness or substitute for human listening.

## Remaining release work

- Publish acquisition locations for the selected weights inventoried in
  `configs/release_assets.json`, together with compatible code/config revisions.
- Provide dataset access/rebuild instructions for the exact manifest identities in
  `configs/release_assets.json`.
- Exercise environment setup, caches, training, inference and evaluation from a clean clone.
- Document the supported research alternatives and controls alongside the main recipes.
- Preserve anonymized human-study provenance and analysis where distribution is appropriate.

The cluster keeps detailed research history and earlier artifacts separately from public
source. Their exclusion from Git does not mean they have been deleted or that unsuccessful
experiments did not happen.
