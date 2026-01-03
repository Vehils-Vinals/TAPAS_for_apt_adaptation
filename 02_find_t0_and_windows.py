import argparse
import pandas as pd

SUSP_PROC = ("vssadmin.exe", "diskshadow.exe", "ntdsutil.exe", "esentutl.exe", "wbadmin.exe")
SUSP_FILE = ("\\ntds.dit", "harddiskvolumeshadowcopy", "globalroot\\device\\harddiskvolumeshadowcopy")

def find_t0(df: pd.DataFrame):
    d = df.copy()
    d["img_l"] = d["image"].fillna("").str.lower()
    d["cmd_l"] = d["command_line"].fillna("").str.lower()
    d["tfn_l"] = d["target_filename"].fillna("").str.lower()

    c_proc = (d["event_id"] == 1) & (
        d["img_l"].apply(lambda s: any(x in s for x in SUSP_PROC)) |
        d["cmd_l"].apply(lambda s: any(x in s for x in SUSP_PROC))
    )

    c_file = (d["event_id"] == 11) & d["tfn_l"].apply(lambda s: any(x in s for x in SUSP_FILE))

    cand = d[c_proc | c_file].sort_values("ts")
    if cand.empty:
        raise RuntimeError(
            "Impossible to find t0"
        )

    first = cand.iloc[0]
    return first["ts"], first

def make_windows(t0, benign_minutes=30, gap_minutes=1, attack_minutes=20):
    benign_start = t0 - pd.Timedelta(minutes=benign_minutes)
    benign_end   = t0 - pd.Timedelta(minutes=gap_minutes)
    attack_start = t0
    attack_end   = t0 + pd.Timedelta(minutes=attack_minutes)

    return pd.DataFrame([
        {"window": "benign", "start": benign_start, "end": benign_end, "label": 0},
        {"window": "attack", "start": attack_start, "end": attack_end, "label": 1},
    ])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", required=True)
    ap.add_argument("--out_windows", required=True)
    ap.add_argument("--benign_minutes", type=int, default=10)
    ap.add_argument("--gap_minutes", type=int, default=1)
    ap.add_argument("--attack_minutes", type=int, default=5)
    args = ap.parse_args()

    df = pd.read_parquet(args.events).sort_values("ts").reset_index(drop=True)
    t0, proof = find_t0(df)

    print("[OK] T0 =", t0)
    with open("out/t0.txt", "w") as f:
        f.write(t0.isoformat())
    print("[OK] saved T0 -> out/t0.txt")

    w = make_windows(t0, args.benign_minutes, args.gap_minutes, args.attack_minutes)

    for _, row in w.iterrows():
        n = ((df["ts"] >= row["start"]) & (df["ts"] < row["end"])).sum()
        print(f"[COUNT] {row['window']}: {n} events")

    w.to_parquet(args.out_windows, index=False)
    print("[OK] Saved windows ->", args.out_windows)

if __name__ == "__main__":
    main()
