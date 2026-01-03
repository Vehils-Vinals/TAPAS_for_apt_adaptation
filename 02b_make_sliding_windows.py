import argparse
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", required=True)
    ap.add_argument("--t0", required=True)
    ap.add_argument("--win_sec", type=int, default=30)
    ap.add_argument("--stride_sec", type=int, default=10)
    ap.add_argument("--benign_minutes", type=int, default=5)
    ap.add_argument("--attack_minutes", type=int, default=5)
    ap.add_argument("--gap_sec", type=int, default=0)
    ap.add_argument("--out_windows", required=True)
    args = ap.parse_args()

    events = pd.read_parquet(args.events)
    if events.empty:
        raise RuntimeError("events.parquet is empty")

    events["ts"] = pd.to_datetime(events["ts"], utc=True, errors="coerce")
    events = events.dropna(subset=["ts"]).sort_values("ts").reset_index(drop=True)

    t0 = pd.to_datetime(args.t0, utc=True)

    first_event = events["ts"].min()
    last_event = events["ts"].max()

    win = pd.Timedelta(seconds=args.win_sec)
    stride = pd.Timedelta(seconds=args.stride_sec)

    desired_benign_start = t0 - pd.Timedelta(minutes=args.benign_minutes)
    desired_benign_end   = t0 - pd.Timedelta(seconds=1)

    desired_attack_start = t0 + pd.Timedelta(seconds=args.gap_sec)
    desired_attack_end   = t0 + pd.Timedelta(minutes=args.attack_minutes)

    benign_start = max(desired_benign_start, first_event)
    benign_end   = min(desired_benign_end, last_event)

    attack_start = max(desired_attack_start, first_event)
    attack_end   = min(desired_attack_end, last_event)

    if benign_end <= benign_start:
        print("[WARN] benign range is empty after clipping:",
              benign_start, "->", benign_end)
    if attack_end <= attack_start:
        print("[WARN] attack range is empty after clipping:",
              attack_start, "->", attack_end)

    rows = []

    cur = benign_start
    while cur + win <= benign_end:
        rows.append({"window": "benign", "start": cur, "end": cur + win, "label": 0})
        cur += stride

    cur = attack_start
    while cur + win <= attack_end:
        rows.append({"window": "attack", "start": cur, "end": cur + win, "label": 1})
        cur += stride

    w = pd.DataFrame(rows)
    if w.empty:
        raise RuntimeError("No windows generated (after clipping). Try smaller win_sec or adjust minutes.")

    # Summary
    n_b = int((w["label"] == 0).sum())
    n_a = int((w["label"] == 1).sum())
    print("[INFO] events span :", first_event, "->", last_event)
    print("[INFO] T0         :", t0)
    print("[INFO] benign span:", benign_start, "->", benign_end)
    print("[INFO] attack span:", attack_start, "->", attack_end)
    print("[OK] benign windows:", n_b)
    print("[OK] attack windows:", n_a)

    w.to_parquet(args.out_windows, index=False)
    print("[OK] saved ->", args.out_windows)

if __name__ == "__main__":
    main()
