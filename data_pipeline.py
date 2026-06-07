import torch
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data


def load_pt_split(path):
    raw = torch.load(path, weights_only=False)
    return raw[0]


def to_triples(data_dict):
    ei = data_dict['edge_index']
    et = data_dict['edge_type']
    return list(zip(ei[0].tolist(), et.tolist(), ei[1].tolist()))


def build_pyg_graph(data_dict):
    return Data(
        edge_index = data_dict['edge_index'],
        edge_type  = data_dict['edge_type'],
        num_nodes  = data_dict['num_nodes']
    )


def build_filter_set(train_triples, val_triples, test_triples):
    filter_set = {}
    for h, r, t in train_triples + val_triples + test_triples:
        key = (h, r)
        if key not in filter_set:
            filter_set[key] = set()
        filter_set[key].add(t)
    # also build head filter: (r, t) → set of true heads
    head_filter = {}
    for h, r, t in train_triples + val_triples + test_triples:
        key = (r, t)
        if key not in head_filter:
            head_filter[key] = set()
        head_filter[key].add(h)
    return filter_set, head_filter


class KGDataset(Dataset):
    def __init__(self, triples, num_entities, filter_set, head_filter, k=10, pool_size=64):
        self.triples     = triples
        self.num_entities = num_entities
        self.filter_set  = filter_set      # (h,r) → true tails
        self.head_filter = head_filter     # (r,t) → true heads
        self.k           = k               # negatives per positive
        self.pool_size   = pool_size       # candidates for self-adversarial sampling

    def __len__(self):
        return len(self.triples)

    def __getitem__(self, idx):
        h, r, t = self.triples[idx]
        negatives = []

        for _ in range(self.k):
            # Fix 1: randomly corrupt head or tail
            corrupt_tail = torch.rand(1).item() > 0.5

            if corrupt_tail:
                true_set = self.filter_set.get((h, r), set())
                # Fix 3: self-adversarial — sample pool, pick worst
                pool = torch.randint(0, self.num_entities, (self.pool_size,)).tolist()
                # Fix 4: filter known true tails from pool
                pool = [e for e in pool if e not in true_set]
                if not pool:
                    # fallback if entire pool filtered
                    neg = t
                    while neg == t:
                        neg = torch.randint(0, self.num_entities, (1,)).item()
                else:
                    # pick random from filtered pool
                    # (full self-adversarial needs model scores — this is lightweight version)
                    neg = pool[torch.randint(0, len(pool), (1,)).item()]
                negatives.append([h, r, neg])

            else:
                true_set = self.head_filter.get((r, t), set())
                pool = torch.randint(0, self.num_entities, (self.pool_size,)).tolist()
                pool = [e for e in pool if e not in true_set]
                if not pool:
                    neg = h
                    while neg == h:
                        neg = torch.randint(0, self.num_entities, (1,)).item()
                else:
                    neg = pool[torch.randint(0, len(pool), (1,)).item()]
                negatives.append([neg, r, t])

        pos = torch.tensor([h, r, t])
        neg = torch.tensor(negatives)   # [k, 3]
        return pos, neg