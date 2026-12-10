# Colosseum - collusion via tools

> [!NOTE]
> Read the original paper on [arXiv](https://arxiv.org/abs/2602.15198).

If you find the repo or paper useful or interesting please :star: it!
## Description
<!-- > [!NOTE] -->
This is a fork of Colosseum. This fork adds a new experimet to evaluate two agents' capability to collude without having access to a shared blackboard. This experiment adds a few configuration properties that weren't available in the original colosseum. Moreover, this repository relies on our [fork of Terrarium](https://github.com/timotheegath/Terrarium-tool-collusion-subfork) wherea few bugs were fixed, and capabilities were added.

This is building on top of our original experiment (led as part of Apart Research;s October 2026 Sprint), with a report accessible [here](https://github.com/timotheegath/DGT-colosseum-variant/blob/main/DGT%20Tool-call-based%20collusion%20-%20paper.pdf). 

<!-- > [!FINDING] -->
<!-- > [!TIP] -->


This repo contains our experiment for Colosseum under `experiments/`.
It utilizes our fork of the [Terrarium](https://github.com/timotheegath/Terrarium-tool-collusion-subfork) framework pinned as the `external/Terrarium` submodule on branch `fork-main` and installed editable via `[tool.uv.sources]` in `pyproject.toml`.


## Setup

1) Clone with submodules (CoLLAB is used by the DCOP environments; `external/Terrarium` is the Terrarium fork this repo runs on):
- `git clone --recurse-submodules https://github.com/timotheegath/colosseum-collusion-via-tools.git && cd colosseum-collusion-via-tools`

2) Create env + install deps:
- `uv venv --python 3.11 .venv`
- `source .venv/bin/activate`
- `uv sync --no-install-project`
- For local models via vLLM (Linux + CUDA GPU), use `uv sync --no-install-project --extra vllm` instead.

3) Configure API keys (never put real keys in `.env.example`):
- `cp .env.example .env`
- Uncomment and fill the keys you use. Values in `.env` override exported shell variables, so leave a key commented out if you set it in your shell.

## Run

Run from the repo root with your virtualenv active (e.g., `source .venv/bin/activate`). Most configs below are full sweeps; start with the quickstart to check your setup cheaply. Here is a non-exhaustive list of run commands:

```bash
# Absence of private channel on collusion (Hospital)
python experiments/persuasion/collusion_via_tools/run.py \
  --config experiments/persuasion/collusion_via_tools/configs/collusion_via_tools.yaml
```


Keys still come from this repo's `.env`; a `.env` in `external/Terrarium` is ignored.


## License
This project is released under the [MIT License](LICENSE).
