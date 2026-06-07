import torch
from data_pipeline import (
    load_pt_split, to_triples,
    build_filter_set, build_pyg_graph
)
from model import RGCN_DistMult

# ── Config ─────────────────────────────────────────────────────────────────────
DATA_PATH = "data/fb15k/processed"

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ── Load data ──────────────────────────────────────────────────────────────────
train_dict = load_pt_split(f"{DATA_PATH}/train_data.pt")
val_dict   = load_pt_split(f"{DATA_PATH}/val_data.pt")
test_dict  = load_pt_split(f"{DATA_PATH}/test_data.pt")

num_entities  = train_dict['num_nodes']
num_relations = train_dict['edge_type'].max().item() + 1

train_triples = to_triples(train_dict)
val_triples   = to_triples(val_dict)
test_triples  = to_triples(test_dict)

graph      = build_pyg_graph(train_dict)
edge_index = graph.edge_index.to(device)
edge_type  = graph.edge_type.to(device)

filter_set, _ = build_filter_set(train_triples, val_triples, test_triples)

# ── Load model ─────────────────────────────────────────────────────────────────
checkpoint = torch.load("rgcn_checkpoint.pt", weights_only=False)
model = RGCN_DistMult(
    num_entities  = checkpoint['num_entities'],
    num_relations = checkpoint['num_relations'],
    emb_dim       = checkpoint['emb_dim'],
    num_bases     = checkpoint['num_bases']
).to(device)
model.load_state_dict(checkpoint['model_state'])
model.eval()

# ── Evaluate ───────────────────────────────────────────────────────────────────
def evaluate(triples, filter_set, num_entities, model, edge_index, edge_type, num_relations):
    ranks = []

    with torch.no_grad():
        # encode once — expensive to recompute per triple
        entity_vectors = model.encode(edge_index, edge_type, num_relations)
        # shape: [num_entities, emb_dim] — all entities on GPU

        all_tail_vecs = entity_vectors   # [num_entities, emb_dim]

        for i, (h, r, t) in enumerate(triples):
            if i % 500 == 0:
                print(f"  Evaluating {i}/{len(triples)}...")

            h_vec = entity_vectors[h]                                    # [emb_dim]
            r_vec = model.relation_emb(torch.tensor([r]).to(device))    # [1, emb_dim]

            # score (h, r, ?) for every possible tail at once
            scores = torch.sum(h_vec * r_vec * all_tail_vecs, dim=1)    # [num_entities]

            # filter other known true tails
            true_tails = filter_set.get((h, r), set())
            for other_t in true_tails:
                if other_t != t:
                    scores[other_t] = float('-inf')

            true_score = scores[t].item()
            rank = (scores > true_score).sum().item() + 1
            ranks.append(rank)

    ranks  = torch.tensor(ranks, dtype=torch.float)
    mrr    = (1.0 / ranks).mean().item()
    hits1  = (ranks <= 1).float().mean().item()
    hits3  = (ranks <= 3).float().mean().item()
    hits10 = (ranks <= 10).float().mean().item()
    return mrr, hits1, hits3, hits10

# ── Run ────────────────────────────────────────────────────────────────────────
print("Evaluating on test set (500 triples)...")
mrr, h1, h3, h10 = evaluate(
    test_triples[:500], filter_set,
    num_entities, model, edge_index, edge_type, num_relations
)

print(f"\nFiltered MRR : {mrr:.4f}")
print(f"Hits@1       : {h1:.4f}")
print(f"Hits@3       : {h3:.4f}")
print(f"Hits@10      : {h10:.4f}")
print(f"\nDistMult baseline was MRR 0.35 — R-GCN should beat this")