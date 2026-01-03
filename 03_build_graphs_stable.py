# src/03_build_graphs_stable.py
import argparse
import pandas as pd
import torch
from torch_geometric.data import Data

def norm_path(s):
    return str(s).strip().lower().replace("\\\\", "\\")

def hash_onehot(key: str, dim=64):
    h = abs(hash(key)) % dim
    x = torch.zeros(dim, dtype=torch.float)
    x[h] = 1.0
    return x

def build_graph(df_slice: pd.DataFrame):
    node2id = {}
    ntype = {}  # node_type: 0=procimg, 1=file
    def nid(k, t):
        if k not in node2id:
            node2id[k] = len(node2id)
            ntype[node2id[k]] = t
        return node2id[k]

    edges = []
    etypes = []  # 0=spawn,1=filewrite,2=access

    for _, r in df_slice.iterrows():
        host = str(r["host"])
        eid = int(r["event_id"])

        img = r.get("image")
        parent_img = r.get("parent_image")
        tf = r.get("target_filename")
        ti = r.get("target_image")

        img_k = f"procimg:{norm_path(img)}@{host}" if pd.notna(img) and str(img) else None
        parent_k = f"procimg:{norm_path(parent_img)}@{host}" if pd.notna(parent_img) and str(parent_img) else None

        if eid == 1:
            # spawn: ParentImage -> Image
            if img_k and parent_k:
                edges.append((nid(parent_k, 0), nid(img_k, 0)))
                etypes.append(0)

        elif eid == 11:
            # file create/write: Image -> File
            if img_k and pd.notna(tf) and str(tf):
                file_k = f"file:{norm_path(tf)}@{host}"
                edges.append((nid(img_k, 0), nid(file_k, 1)))
                etypes.append(1)

        elif eid == 10:
            # access: Image -> TargetImage (still procimg)
            if img_k and pd.notna(ti) and str(ti):
                tgt_k = f"procimg:{norm_path(ti)}@{host}"
                edges.append((nid(img_k, 0), nid(tgt_k, 0)))
                etypes.append(2)

    if not edges:
        return None

    keys = list(node2id.keys())
    x = torch.stack([hash_onehot(k, dim=64) for k in keys], dim=0)

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    edge_type = torch.tensor(etypes, dtype=torch.long)
    node_type = torch.tensor([ntype[i] for i in range(len(keys))], dtype=torch.long)

    g = Data(x=x, edge_index=edge_index, edge_type=edge_type, node_type=node_type)
    g.node_keys = keys  # important: identity stable for TAPAS-like state tracking
    return g

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", required=True)
    ap.add_argument("--windows", required=True)
    ap.add_argument("--out_graphs", required=True)
    args = ap.parse_args()

    events = pd.read_parquet(args.events)
    windows = pd.read_parquet(args.windows)

    graphs = []
    for _, w in windows.iterrows():
        start = pd.to_datetime(w["start"], utc=True)
        end   = pd.to_datetime(w["end"], utc=True)
        label = int(w["label"])
        name  = str(w["window"])

        df_slice = events[(events["ts"] >= start) & (events["ts"] < end)].copy()
        g = build_graph(df_slice)
        if g is None:
            continue
        g.y = torch.tensor([label], dtype=torch.long)
        g.t_start = start.isoformat()
        graphs.append(g)
        print(f"[OK] {name}: events={len(df_slice)} nodes={g.num_nodes} edges={g.num_edges} label={label}")

    torch.save(graphs, args.out_graphs)
    print("[OK] saved ->", args.out_graphs, "n_graphs=", len(graphs))

if __name__ == "__main__":
    main()
