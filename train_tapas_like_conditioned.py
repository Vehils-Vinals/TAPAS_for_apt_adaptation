import argparse
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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

        h = {}
        c = {}

        all_logits = []
        all_labels = []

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

            x_in = torch.cat([g.x.to(device), h_prev], dim=1)

            node_emb = self.gnn(x_in, g.edge_index.to(device))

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
                if red:
                    r = node_emb[torch.tensor(red, device=device)].mean(dim=0)
                else:
                    r = torch.zeros_like(zb)

                h_lstm, c_lstm = self.lstm(zb, (h[key], c[key]))
                h_new = self.gru(r, h_lstm)

                h[key], c[key] = h_new, c_lstm

                all_logits.append(self.clf(h_new))
                all_labels.append(int(g.y.item()))

        if not all_logits:
            raise RuntimeError("No backbone nodes found during streaming.")

        logits = torch.stack(all_logits, dim=0)
        labels = torch.tensor(all_labels, dtype=torch.long, device=device)
        return logits, labels


def backbone_mask_fn(g):
    return (g.node_type == 0)



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_model", default="out/tapas_like_conditioned.pt")
    args = ap.parse_args()

    set_seed(args.seed)

    graphs = torch.load(args.graphs, weights_only=False)

    if hasattr(graphs[0], "t_start"):
        graphs = sorted(graphs, key=lambda g: g.t_start)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for g in graphs:
        g.x = g.x.to(device)
        g.edge_index = g.edge_index.to(device)
        g.node_type = g.node_type.to(device)

    model = TAPASLikeConditioned(
        x_dim=graphs[0].x.size(1),
        hid=128,
        num_classes=2
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    for ep in range(1, args.epochs + 1):
        model.train()
        logits, labels = model.forward_stream(graphs, backbone_mask_fn)
        loss = F.cross_entropy(logits, labels)

        opt.zero_grad()
        loss.backward()
        opt.step()

        if ep in (1, 10, 20, 40, args.epochs):
            pred = logits.argmax(dim=1)
            acc = (pred == labels).float().mean().item()
            print(f"[EPOCH {ep}] loss={loss.item():.4f} acc={acc:.4f} (node-level)")

    torch.save(model.state_dict(), args.out_model)
    print("[OK] saved model ->", args.out_model)

if __name__ == "__main__":
    main()
    