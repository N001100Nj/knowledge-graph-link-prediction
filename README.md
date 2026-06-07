# Knowledge Graph Link Prediction with Graph Neural Networks

Link prediction on FB15k-237 using DistMult and R-GCN + DistMult, implemented in PyTorch and PyTorch Geometric.

## Problem

A Knowledge Graph stores facts as triples `(head, relation, tail)`. Real KGs are incomplete — most true facts are missing. Link prediction infers missing edges:

```
(Paris, capital_of, ?)  → France
(?, CEO_of, Tesla)      → Elon Musk
```

## Dataset

FB15k-237 — derived from Freebase.

| Split | Triples |
|-------|---------|
| Train | 272,115 |
| Valid | 17,535  |
| Test  | 20,466  |
| Entities | 14,541 |
| Relations | 237 |

## Models

### DistMult
Scoring function: `score(h, r, t) = sum(h * r * t)`

Simple elementwise product of head, relation, tail vectors. Limitation: symmetric by math — cannot model asymmetric relations.

### R-GCN + DistMult
R-GCN encoder updates each entity's embedding by aggregating neighbor information through relation-specific weight matrices. Basis decomposition reduces parameters from 9.4M to 1.2M. Inverse relations added so every entity aggregates from both directions. DistMult decoder scores the context-aware embeddings.

```
Entity ID → nn.Embedding → R-GCN (2 layers) → DistMult → Score
```

## Results

Evaluated using filtered MRR and Hits@K on 500 test triples.

| Model | MRR | Hits@1 | Hits@3 | Hits@10 |
|-------|-----|--------|--------|---------|
| DistMult (EMB_DIM=200) | 0.350 | 0.272 | 0.372 | 0.510 |
| R-GCN + DistMult (EMB_DIM=100) | 0.316 | 0.214 | 0.366 | 0.502 |

Note: R-GCN trained with EMB_DIM=100 due to 4GB GPU constraint. Published R-GCN baseline on FB15k-237 is MRR ~0.248 with full settings.

## Training Details

- Negative sampling: k=3 negatives per positive, head and tail corruption, filtered sampling
- Loss: margin ranking loss (γ=1.0)
- Optimizer: Adam with LR scheduler (step=5, gamma=0.5)
- Gradient clipping: max_norm=1.0
- R-GCN: 2 layers, basis decomposition (num_bases=10), dropout=0.2, inverse relations

## Setup

```bash
pip install torch torch-geometric fastapi uvicorn tqdm
```

Download FB15k-237 and place under `data/fb15k/processed/` and `data/fb15k/raw/`.

## Run

```bash
# train
python train_rgcn.py

# evaluate
python eval_dist.py

# inference API
uvicorn api:app --reload
# open http://127.0.0.1:8000/docs
```

## API

```bash
POST /predict
{
  "head": "/m/0q9kd",
  "relation": "/award/award_nominee/award_nominations./award/award_nomination/award_nominee",
  "top_k": 5
}
```

Returns top-k predicted tail entities with scores.

## Project Structure

```
link_prediction/
├── data_pipeline.py   — data loading, negative sampling, PyG graph
├── model_dist.py      — R-GCN encoder + DistMult decoder
├── train_rgcn.py      — training loop
├── eval_dist.py       — filtered MRR evaluation
├── api.py             — FastAPI inference endpoint
└── README.md
```

## Stack

PyTorch, PyTorch Geometric, FastAPI, CUDA