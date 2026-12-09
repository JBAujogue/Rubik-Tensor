# rubik.train.sft

Multitask SFT pipeline for training an LLM on Rubik's cube state recovery
(masked-token objective), built on the repo's tensor engine (`src/rubik`).

## Files

- `engine.py` — thin adapter over `rubik.Cube`: batched scrambles (`scramble_batch`),
  move application, any cube size. Move notation is the engine-native `(axis, slice, orient)`
  triples (e.g. `X2 X1i`), which scale to any N.
- `data.py` — example generation: 6 labeled square grids per state, with exact
  per-sticker token spans for masking.
- `collator.py` — on-the-fly masking collator emitting the loss mask (loss on masked
  tokens only; optional whole-face masking).
- `train.py` — TRL `SFTTrainer` + QLoRA entry point (8GB-VRAM-safe config).
- `eval.py` — masked-token exact-match evaluation on held-out scrambles.
- `reference_cube.py` — original pure-python 3x3 simulator, kept only as the
  reference for `test_equivalence.py`.
- `test_equivalence.py` — proves the tensor engine reproduces the reference
  simulator exactly (derives the Singmaster->engine move mapping, then checks
  50 random scrambles at depths 1-30).

## Setup

```bash
uv sync --group train --extra torch-cu126   # Windows/GPU box (CUDA 12.6)
uv sync --group train --extra torch-cpu     # CPU-only
# optional, enables flash-attention-2 (FA2) in train.py; without it train.py falls back to SDPA:
#   pip install flash-attn --no-build-isolation  (wheels: https://github.com/Dao-AILab/flash-attention/releases)
```

## Run

```bash
python -m rubik.train.sft.test_equivalence   # engine validation
python -m rubik.train.sft.train --model Qwen/Qwen2.5-3B-Instruct \
    --examples 50000 --size 3 --max-depth 20 --epochs 2 --out ./cube-sft-out
python -m rubik.train.sft.eval --model ./cube-sft-out --n 200
```

## Experiment tracking

Training logs to TrackIO automatically (`report_to="trackio"` in `train.py`, project
`rubik-sft`), including a per-epoch `eval/masked_token_acc` on a held-out scramble set.
Run names encode hyperparams and the git commit hash. View with:

```bash
TRACKIO_ROOT=./trackio trackio ui --project rubik-sft
```

Runs are stored locally under the `tracking.root` path from the config (default `./trackio/`).

Useful flags: `--size N` (any N>=2), `--all-slices` (include middle-slice moves),
`--mlm-prob`, `--face-mask-prob`.

## State format

```
<task:mask-state>
U:
U R R
U U B
...
```

Six labeled NxN grids, single-space-separated stickers (one token per sticker).
