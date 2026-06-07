import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from data_pipeline import load_pt_split, build_pyg_graph
from model import RGCN_DistMult

app = FastAPI(title="Link Prediction API")

# ── Load string mappings from raw text files ──────────────────────────────────
def load_raw_mappings(train_path, valid_path, test_path):
    entities  = set()
    relations = set()
    for path in [train_path, valid_path, test_path]:
        with open(path) as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) == 3:
                    h, r, t = parts
                    entities.update([h, t])
                    relations.add(r)
    ent2id = {e: i for i, e in enumerate(sorted(entities))}
    rel2id = {r: i for i, r in enumerate(sorted(relations))}
    id2ent = {i: e for e, i in ent2id.items()}
    id2rel = {i: r for r, i in rel2id.items()}
    return ent2id, rel2id, id2ent, id2rel

# ── Startup — load everything once ────────────────────────────────────────────
DATA_PATH  = "data/fb15k"
DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("Loading mappings...")
ent2id, rel2id, id2ent, id2rel = load_raw_mappings(
    f"{DATA_PATH}/raw/train.txt",
    f"{DATA_PATH}/raw/valid.txt",
    f"{DATA_PATH}/raw/test.txt"
)

print("Loading graph...")
train_dict = load_pt_split(f"{DATA_PATH}/processed/train_data.pt")
graph      = build_pyg_graph(train_dict)
edge_index = graph.edge_index.to(DEVICE)
edge_type  = graph.edge_type.to(DEVICE)

num_entities  = train_dict['num_nodes']
num_relations = train_dict['edge_type'].max().item() + 1

print("Loading model...")
checkpoint = torch.load("rgcn_checkpoint.pt", weights_only=False)
model = RGCN_DistMult(
    num_entities  = checkpoint['num_entities'],
    num_relations = checkpoint['num_relations'],
    emb_dim       = checkpoint['emb_dim'],
    num_bases     = checkpoint['num_bases']
).to(DEVICE)
model.load_state_dict(checkpoint['model_state'])
model.eval()

# pre-compute entity embeddings once — expensive to recompute per request
print("Pre-computing entity embeddings...")
with torch.no_grad():
    entity_vectors = model.encode(edge_index, edge_type, num_relations)
print(f"Ready. Running on {DEVICE}")

# ── Request/Response schemas ──────────────────────────────────────────────────
class PredictRequest(BaseModel):
    head: str       # entity name e.g. "/m/0f8l9c"
    relation: str   # relation name e.g. "/location/location/contains"
    top_k: int = 5  # how many predictions to return

class Prediction(BaseModel):
    entity: str
    entity_id: int
    score: float

class PredictResponse(BaseModel):
    head: str
    relation: str
    predictions: list[Prediction]

# ── Endpoint ──────────────────────────────────────────────────────────────────
@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    # validate inputs
    if req.head not in ent2id:
        raise HTTPException(status_code=404, detail=f"Entity '{req.head}' not found")
    if req.relation not in rel2id:
        raise HTTPException(status_code=404, detail=f"Relation '{req.relation}' not found")

    h_id = ent2id[req.head]
    r_id = rel2id[req.relation]

    with torch.no_grad():
        h_vec = entity_vectors[h_id]                                      # [emb_dim]
        r_vec = model.relation_emb(torch.tensor([r_id]).to(DEVICE))       # [1, emb_dim]

        # score all entities as candidate tails
        scores = torch.sum(h_vec * r_vec * entity_vectors, dim=1)         # [num_entities]
        scores = scores.cpu()

        # get top_k
        top_scores, top_ids = torch.topk(scores, req.top_k)

    predictions = [
        Prediction(
            entity    = id2ent[idx.item()],
            entity_id = idx.item(),
            score     = round(score.item(), 4)
        )
        for idx, score in zip(top_ids, top_scores)
    ]

    return PredictResponse(
        head        = req.head,
        relation    = req.relation,
        predictions = predictions
    )

# ── Health check ──────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "status"   : "running",
        "entities" : num_entities,
        "relations": num_relations,
        "device"   : str(DEVICE)
    }

# ── List available relations ───────────────────────────────────────────────────
@app.get("/relations")
def get_relations():
    return {"relations": sorted(rel2id.keys())}