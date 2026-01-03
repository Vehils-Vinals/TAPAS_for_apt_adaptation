import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import defaultdict
from torch_geometric.nn import SAGEConv
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# -------------------------------------------------
# Model definition (same as training)
# -------------------------------------------------
class GNNEncoder(nn.Module):
    def __init__(self, in_dim, hid):
        super().__init__()
        self.c1 = SAGEConv(in_dim, hid)
        self.c2 = SAGEConv(hid, hid)

    def forward(self, x, edge_index):
        x = F.relu(self.c1(x, edge_index))
        x = F.relu(self.c2(x, edge_index))
        return x

class TAPASLikeConditioned(nn.Module):
    def __init__(self, x_dim=64, hid=128, num_classes=2):
        super().__init__()
        self.hid = hid
        self.gnn = GNNEncoder(x_dim + hid, hid)
        self.lstm = nn.LSTMCell(hid, hid)
        self.gru  = nn.GRUCell(hid, hid)
        self.clf  = nn.Linear(hid, num_classes)

    def forward_stream(self, graphs, backbone_mask_fn):
        device = graphs[0].x.device
        h, c = {}, {}
        all_logits, all_labels = [], []

        for g in graphs:
            N = g.num_nodes
            h_prev = torch.zeros((N, self.hid), device=device)

            backbone_mask = backbone_mask_fn(g)
            idx_backbone = torch.nonzero(backbone_mask).view(-1)

            for i in idx_backbone.tolist():
                key = g.node_keys[i]
                if key not in h:
                    h[key] = torch.zeros(self.hid, device=device)
                    c[key] = torch.zeros(self.hid, device=device)
                h_prev[i] = h[key]

            x_in = torch.cat([g.x, h_prev], dim=1)
            node_emb = self.gnn(x_in, g.edge_index)

            src = g.edge_index[0].tolist()
            dst = g.edge_index[1].tolist()
            out_nbrs = [[] for _ in range(N)]
            for s, d in zip(src, dst):
                out_nbrs[s].append(d)

            node_type = g.node_type

            for i in idx_backbone.tolist():
                key = g.node_keys[i]
                zb = node_emb[i]
                red = [j for j in out_nbrs[i] if int(node_type[j].item()) == 1]
                r = node_emb[torch.tensor(red, device=device)].mean(dim=0) if red else torch.zeros_like(zb)
                h_lstm, c_lstm = self.lstm(zb, (h[key], c[key]))
                h_new = self.gru(r, h_lstm)
                h[key], c[key] = h_new, c_lstm
                all_logits.append(self.clf(h_new))
                all_labels.append(int(g.y.item()))

        logits = torch.stack(all_logits, dim=0)
        labels = torch.tensor(all_labels, dtype=torch.long, device=device)
        return logits, labels

def backbone_mask_fn(g):
    return (g.node_type == 0)

# -------------------------------------------------
# Evaluation
# -------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", required=True)
    ap.add_argument("--model", required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    graphs = torch.load(args.graphs, weights_only=False)
    graphs = sorted(graphs, key=lambda g: g.t_start)

    for g in graphs:
        g.x = g.x.to(device)
        g.edge_index = g.edge_index.to(device)
        g.node_type = g.node_type.to(device)

    model = TAPASLikeConditioned(
        x_dim=graphs[0].x.size(1),
        hid=128,
        num_classes=2
    ).to(device)

    model.load_state_dict(torch.load(args.model, map_location=device))
    model.eval()

    with torch.no_grad():
        logits, labels = model.forward_stream(graphs, backbone_mask_fn)

    probs = F.softmax(logits, dim=1)[:, 1].cpu().numpy()

    window_scores = defaultdict(list)
    window_labels = {}

    idx = 0
    for g in graphs:
        y = int(g.y.item())
        window_labels[g.t_start] = y
        n_backbone = int(backbone_mask_fn(g).sum().item())
        for _ in range(n_backbone):
            window_scores[g.t_start].append(probs[idx])
            idx += 1

    y_true, y_pred = [], []
    print("\n[WINDOW SCORES]")
    for t in sorted(window_scores.keys()):
        score = float(np.mean(window_scores[t]))
        label = window_labels[t]
        pred = int(score >= 0.5)
        print(f"{t} | label={label} | score={score:.3f} | pred={pred}")
        y_true.append(label)
        y_pred.append(pred)

    print("\n[FINAL METRICS]")
    print(f"Accuracy : {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"Recall   : {recall_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"F1-score : {f1_score(y_true, y_pred, zero_division=0):.4f}")

if __name__ == "__main__":
    main()
