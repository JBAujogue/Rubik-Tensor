# cube_sft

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
pip install -e .            # installs the rubik engine (torch)
pip install -r cube_sft/requirements.txt
```

## Run

```bash
PYTHONPATH=src:cube_sft python cube_sft/test_equivalence.py   # engine validation
PYTHONPATH=src:cube_sft python cube_sft/train.py --model Qwen/Qwen2.5-3B-Instruct \
    --examples 50000 --size 3 --max-depth 20 --epochs 2 --out ./cube-sft-out
PYTHONPATH=src:cube_sft python cube_sft/eval.py --model ./cube-sft-out --n 200
```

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
