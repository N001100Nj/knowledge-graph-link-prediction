import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv


class RGCN_DistMult(nn.Module):
    def __init__(self, num_entities, num_relations, emb_dim, num_bases=30):
        super().__init__()

        self.entity_emb = nn.Embedding(num_entities, emb_dim)
        nn.init.uniform_(self.entity_emb.weight, -0.1, 0.1)

        # num_relations * 2 because inverse relations double the count
        self.conv1 = RGCNConv(emb_dim, emb_dim, num_relations * 2, num_bases=num_bases)
        self.conv2 = RGCNConv(emb_dim, emb_dim, num_relations * 2, num_bases=num_bases)

        # only original relations for DistMult scoring
        self.relation_emb = nn.Embedding(num_relations, emb_dim)
        nn.init.uniform_(self.relation_emb.weight, -0.1, 0.1)

    def encode(self, edge_index, edge_type, num_relations):
        x = self.entity_emb.weight

        # inverse edges: flip head and tail, shift relation ID by num_relations
        # (Paris, capital_of, France) → (France, capital_of_inv, Paris)
        inv_edge_index = torch.stack([edge_index[1], edge_index[0]], dim=0)
        inv_edge_type  = edge_type + num_relations

        # combine original + inverse
        full_edge_index = torch.cat([edge_index, inv_edge_index], dim=1)
        full_edge_type  = torch.cat([edge_type,  inv_edge_type],  dim=0)

        # layer 1: 1-hop neighbors
        x = F.relu(self.conv1(x, full_edge_index, full_edge_type))

        # dropout after layer 1
        x = F.dropout(x, p=0.2, training=self.training)

        # layer 2: 2-hop neighbors
        x = self.conv2(x, full_edge_index, full_edge_type)

        return x

    def decode(self, h, r, t):
        return torch.sum(h * r * t, dim=1)

    def forward(self, triples, edge_index, edge_type, num_relations):
        entity_vectors = self.encode(edge_index, edge_type, num_relations)
        h = entity_vectors[triples[:, 0]]
        r = self.relation_emb(triples[:, 1])
        t = entity_vectors[triples[:, 2]]
        return self.decode(h, r, t)