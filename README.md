---
title: Rubik Tensor
emoji: ⚡
colorFrom: blue
colorTo: blue
sdk: docker
pinned: true
license: apache-2.0
short_description: Interface for playing with Rubik cubes of any size
---

## Rubik-Tensor

See the HF Space [JBAujogue/Rubik-Tensor](https://huggingface.co/spaces/JBAujogue/Rubik-Tensor) (make sure to accept 3rd-party cookies through the `Eye` icon of the URL bar).

## Setup

Install the project with [uv](https://docs.astral.sh/uv/getting-started/installation/)

```shell
uv sync --extra <extra>    (cube engine only)
uv sync --group train --extra <extra>  (for training experiments)
```

where `<extra>` should be one of the following:

- `torch`: pytorch package released on pypi (cpu-only form non-linux systems, cuda-enabled for linux systems).
- `torch-cpu`: cpu-only torch wheel.
- `torch-cu126`: cuda 12.6-compatible torch wheel.

[Activate](https://docs.astral.sh/uv/pip/environments/#using-a-virtual-environment) your environment for subsequent usage.

## Engine usage

### Launch the web interface

```shell
python -m rubik.interface
```

### Use the python API

```python
from rubik.cube import Cube

cube = Cube(3)

# display cube state
print(cube)
#     UUU        
#     UUU
#     UUU
# LLL CCC RRR BBB
# LLL CCC RRR BBB
# LLL CCC RRR BBB
#     DDD
#     DDD
#     DDD

# display history of moves
print(cube.history)

# scramble the cube using 1000 random moves (this resets the history)
cube.scramble(num_moves=1000, seed=0)

# rotate it in some way (this gets appended to history)
cube('X2 X1i Y1i Z1i Y0 Z0i X2 X1i Y1i Z1i Y0 Z0i')
```

Multitask SFT pipeline for training an LLM on Rubik's cube state recovery
(masked-token objective), built on the repo's tensor engine (`src/rubik`).

## Trainer usage

### Experiment tracking

Training logs to TrackIO automatically. View with:

```bash
TRACKIO_ROOT=./trackio trackio ui --project rubik-sft
```

Runs are stored locally under the `tracking.root` path from the config (default `./trackio/`).

### Tasks

```bash
python -m rubik.learning sft --config-path conf/sft.yaml
python -m rubik.learning eval --config-path conf/sft.yaml
```
