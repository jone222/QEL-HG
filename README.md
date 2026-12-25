# QEL-HG

Query-Conditioned Hypergraph Learning With Explicit and Latent Relational Reasoning for Drug–Microbe–Disease Association Prediction.

## Installation

Requires Python 3.10+, PyTorch 2.2+, and `g++` with C++17/OpenMP support.

```bash
pip install -e .
```

## Training

Run from the repository root:

```bash
CUDA_VISIBLE_DEVICES=0 python -m qel_hg.train --config configs/hard.json
```

Available configurations: `hard`, `random`, `hard_1to5`, `hard_1to10`, `replacement`, `cold_drug`, `cold_microbe`, and `cold_disease`.

```bash
# Train with another seed
python -m qel_hg.train --config configs/hard.json --seed 42 --output runs/hard_seed42

# Evaluate the saved best checkpoint
python -m qel_hg.train --config configs/hard.json --evaluate-only

# Small CPU forward/backward check
python -m qel_hg.train --config configs/hard.json --device cpu --no-amp --output runs/smoke --smoke
```

Binary checkpoints are selected by validation AUC, with classification thresholds selected by validation F1. Ranking checkpoints use mean validation NDCG@3 across four scenarios. Test and independent-test results are saved in `result.json`.

## Data and model

`data/` contains numerical features and frozen splits for 1,176 drugs, 565 microbes, and 452 diseases. Triples use zero-based indices in `[drug, microbe, disease]` order. Binary split files contain `positive` and `negative` arrays. Ranking files contain four `[N,30,3]` arrays, each with the positive at position 0.



## Checks

```bash
python -m unittest discover -s tests -v
python -m qel_hg.audit
```
