import time
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader

from data_pipeline import (
    load_pt_split, to_triples,
    KGDataset, build_pyg_graph, build_filter_set
)
from model_dist import RGCN_DistMult

# ── Config ─────────────────────────────────────────────────────────────────────
EMB_DIM    = 100
NUM_BASES  = 10
BATCH_SIZE = 1024
K_NEG      = 3
EPOCHS     = 50
LR         = 0.001
MARGIN     = 1.0
POOL_SIZE  = 64
DATA_PATH  = "data/fb15k"

# ── Device ─────────────────────────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ── Load data ──────────────────────────────────────────────────────────────────
print("\nLoading dataset...")
train_dict = load_pt_split(f"{DATA_PATH}/processed/train_data.pt")
val_dict   = load_pt_split(f"{DATA_PATH}/processed/val_data.pt")
test_dict  = load_pt_split(f"{DATA_PATH}/processed/test_data.pt")

num_entities  = train_dict['num_nodes']
num_relations = train_dict['edge_type'].max().item() + 1

print(f"Entities : {num_entities}")
print(f"Relations: {num_relations}")

train_triples = to_triples(train_dict)
val_triples   = to_triples(val_dict)
test_triples  = to_triples(test_dict)

print(f"Train : {len(train_triples)}")
print(f"Val   : {len(val_triples)}")
print(f"Test  : {len(test_triples)}")

print("\nBuilding filter sets...")
filter_set, head_filter = build_filter_set(train_triples, val_triples, test_triples)

print("Building graph...")
graph      = build_pyg_graph(train_dict)
edge_index = graph.edge_index.to(device)
edge_type  = graph.edge_type.to(device)

print("Creating dataset...")
dataset = KGDataset(
    train_triples, num_entities,
    filter_set, head_filter,
    k=K_NEG, pool_size=POOL_SIZE
)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
print(f"Batches per epoch: {len(loader)}")

# ── Model ──────────────────────────────────────────────────────────────────────
print("\nBuilding model...")
model     = RGCN_DistMult(num_entities, num_relations, EMB_DIM, NUM_BASES).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
print("Model ready.")

# ── Loss ───────────────────────────────────────────────────────────────────────
def margin_ranking_loss(pos_score, neg_scores, margin=MARGIN):
    pos_expanded = pos_score.unsqueeze(1).expand_as(neg_scores)
    loss = torch.relu(margin + neg_scores - pos_expanded)
    return loss.mean()

# ── Training ───────────────────────────────────────────────────────────────────
print("\nStarting training...\n")
training_start = time.time()

for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0.0
    epoch_start = time.time()

    # encode ONCE per epoch
    # detach from R-GCN computation graph so backward() works cleanly per batch
    # requires_grad_(True) allows gradients to flow through decode step
    entity_vectors = model.encode(edge_index, edge_type, num_relations)
    entity_vectors = entity_vectors.detach().requires_grad_(True)

    pbar = tqdm(loader, desc=f"Epoch {epoch:02d}/{EPOCHS}", leave=True)

    for pos_batch, neg_batch in pbar:
        pos_batch = pos_batch.to(device)
        neg_batch = neg_batch.to(device)
        batch_size = pos_batch.shape[0]

        # encode inside loop — correct gradients, small model fits in 4GB
        entity_vectors = model.encode(edge_index, edge_type, num_relations)

        h = entity_vectors[pos_batch[:, 0]]
        r = model.relation_emb(pos_batch[:, 1])
        t = entity_vectors[pos_batch[:, 2]]
        pos_score = model.decode(h, r, t)

        neg_flat  = neg_batch.view(-1, 3)
        h = entity_vectors[neg_flat[:, 0]]
        r = model.relation_emb(neg_flat[:, 1])
        t = entity_vectors[neg_flat[:, 2]]
        neg_score = model.decode(h, r, t).view(batch_size, K_NEG)

        loss = margin_ranking_loss(pos_score, neg_score)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "lr":   f"{optimizer.param_groups[0]['lr']:.6f}"
        })

    scheduler.step()
    avg_loss   = total_loss / len(loader)
    epoch_time = time.time() - epoch_start
    print(f"Epoch {epoch:02d} | Loss: {avg_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.6f} | Time: {epoch_time:.1f}s")

# ── Save ───────────────────────────────────────────────────────────────────────
torch.save({
    'model_state':  model.state_dict(),
    'num_entities': num_entities,
    'num_relations':num_relations,
    'emb_dim':      EMB_DIM,
    'num_bases':    NUM_BASES
}, "rgcn_checkpoint.pt")

total_time = time.time() - training_start
print(f"\nTraining complete! Total time: {total_time/60:.2f} minutes")
print("Model saved to rgcn_checkpoint.pt")