# SpeechAudio LM

Training and generation code for contextual generation between environmental audio
and speech. Given an acoustic scene, generate something plausibly said there (A2S);
given an utterance, generate a plausible surrounding soundscape (S2A).

| Repository | Contents |
| --- | --- |
| **SALM-model** (here) | Learned models, preprocessing, training, generation, and model controls |
| [SpeechAudioLM](https://github.com/lovenya/SpeechAudioLM) | Dataset preparation, cascaded baselines, objective metrics, and G-Eval |
| [Demo website](https://lovenya.github.io/speechaudiolm-paper/) | Examples, comparisons, results, and model explanations |

## Models

**S2A:** frozen Whisper encoder → Transformer conditioner → AudioLDM diffusion
model → VAE decoder/vocoder. The conditioner predicts a normalized global CLAP-space
vector. Training combines diffusion noise prediction with target-audio cosine alignment.
The encoder, VAE, and vocoder stay frozen; the conditioner and U-Net learn.

**A2S:** frozen CLAP scene features → flat or hierarchical content planner →
codebook lookup and duration expansion → frame-aligned content projection →
AudioLDM speech renderer. The two planners share a frozen renderer and CTC-derived
codebook. The hierarchical planner generates a coarse prefix before the fine sequence.
A global scene condition also enters the renderer.

A2S training is staged: transcript-supervised CTC features train the renderer and
supply quantized planner targets. Inference takes ambient audio without a supplied
transcript or an external ASR/LLM/TTS cascade. The two directions have separately
trained weights.

Research alternatives remain available, including global-only conditioning, content
attention, continuous predictors, retrieval controls, text-content bridges, and latent
regression. Their presence does not imply that they are selected model defaults.

## Getting started

Read [REPRODUCING.md](REPRODUCING.md) for selected checkpoints, exact split counts,
training stages, generation examples, and release limitations. The source is available;
a complete clean-clone reproduction still requires separately distributed data and weights.

Use `uv` with an explicit compatible environment. The reviewed Python 3.12 training
requirements are in `requirements/`; `scripts/setup_env.sh` creates a new environment
from the hash-pinned lock and refuses to overwrite an existing one. Its default module
stack targets Rorqual; other machines need a compatible native stack.

Runtime paths are configured in [configs/paths.py](configs/paths.py). Override
`SALM_RUNTIME_ROOT`, `SALM_DATASET_ROOT`, `SALM_MANIFEST_ROOT`, and
`SALM_MODEL_OUTPUTS_ROOT` to use another workspace. Pretrained asset overrides and
exact upstream revisions are documented in the reproduction guide.

For an already prepared environment, run from this checkout:

```bash
export SALM_TRAIN_ENV=/absolute/path/to/salm-train-audioldm-env
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
uv run --offline --no-project --python "$SALM_TRAIN_ENV/bin/python" python -m salm.generate \
    --direction s2a --checkpoint /path/to/s2a.pt \
    --split test --num-samples 8 --out-dir /path/to/new-output
```

Neural inference and preprocessing require a suitable compute allocation. Model
assets are read locally; the examples assume they have already been acquired.

## Source map

| Path | Purpose |
| --- | --- |
| `src/salm/data/` | Manifests, waveform frontend, latent datasets |
| `src/salm/encoders/`, `conditioners.py`, `architectures/` | Frozen encoders and trainable conditioning |
| `src/salm/a2s/` | CTC features, codebooks, planners, content injection, and research alternatives |
| `src/salm/train_ldm.py`, `generate.py` | Diffusion training and generation |
| `scripts/precompute_*.py`, `scripts/a2s/` | Cache construction, planner training, diagnostics |
| `configs/base/`, `arch/`, `exp/` | Layered training configurations |
| `tests/` | CLI, runtime-path, lossless-codec, and speech-boundary regression checks |

Audio, learned weights, caches, generated outputs, cluster launchers, private research
notes, and conversation exports are kept outside the public source tree. Website
publishing is maintained separately from the model code.

## Lightweight checks

These checks require no model weights or neural inference:

```bash
uv run --offline --no-project --python "$SALM_TRAIN_ENV/bin/python" python -m unittest discover \
    -s tests -p 'test_inference_options.py'
uv run --offline --no-project --python "$SALM_TRAIN_ENV/bin/python" python -m unittest discover \
    -s tests -p 'test_runtime_paths.py'
uv run --offline --no-project --python "$SALM_TRAIN_ENV/bin/python" python -m unittest discover \
    -s tests -p 'test_content_dedup.py'
uv run --offline --no-project --python "$SALM_TRAIN_ENV/bin/python" python -m unittest discover \
    -s tests -p 'test_a2s_speech_extent.py'
uv run --offline --no-project --python "$SALM_TRAIN_ENV/bin/python" python -m unittest discover \
    -s tests -p 'test_generation_exports.py'
```

The array checks verify exact duration expansion and preservation of speech boundaries.
