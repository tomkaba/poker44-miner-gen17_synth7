# Poker44-gen17_synth7

Minimal release repository for Poker44 miner runtime scoring.

This repository is a standalone miner variant prepared for gen17 synth rollout.

## Quick start

```bash
git clone https://github.com/tomkaba/poker44-miner-gen17_synth7.git
cd poker44-miner-gen17_synth7
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Run Miner

```bash
python neurons/miner.py
```

or legacy wrapper:

```bash
./start_miner.sh HOTKEY_ID[,HOTKEY_ID2,...]
```

## Implementation

- Scorer entrypoint: poker44/miner_heuristics.py
- Synth scorer: models/score_chunk.py
- Entry point: neurons/miner.py
- Synth config: models/synth_manifest.json
- Base pre artifact: models/pre_artifact/
- Penalty math model: models/penalty_artifact/model.json
- Base release lineage: gen17 pre-4 sharp
- Local math helpers: export_benchmark_phase1_dataset.py, gen17_math_1_pf.py, gen17_math_1_pf_boost.py

Manifest implementation SHA256 is computed from:

- models/score_chunk.py
- models/synth_manifest.json
- models/pre_artifact/*
- export_benchmark_phase1_dataset.py
- gen17_math_1_pf.py
- gen17_math_1_pf_boost.py
- neurons/miner.py
- poker44/miner_heuristics.py
- runtime files tracked in repository
