# TAPAS-like APT Detection (Student Project)

This repository contains a **lightweight, experimental implementation inspired by TAPAS** (USENIX Security 2025) for **APT detection from Sysmon logs**.

---

## Pipeline Overview

```
Sysmon logs
 → parsing
 → time windows
 → process graphs
 → model training
 → evaluation
```

The system builds **process-centric graphs per time window** and classifies them as benign or malicious.

---

## Repository Structure

```
src/
├── 01_parse_sysmon.py          # Parse raw Sysmon logs
├── 02_find_t0_and_windows.py   # Fixed window labeling
├── 02b_make_sliding_windows.py # Sliding windows (alternative)
├── 03_build_graphs_stable.py   # Graph construction
├── train_tapas_like_conditioned.py # Model training
├── 05_eval_tapas_metrics.py    # Evaluation metrics
```

---

## Usage (typical)

```bash
# 1. Parse Sysmon logs
python src/01_parse_sysmon.py ^
  --input data/windows-sysmon.log/ ^
  --output out/events.parquet


# 2. Create time windows (fixed windows)
python src/02_find_t0_and_windows.py ^
  --events out/events.parquet ^
  --output out/windows.parquet

# or: sliding windows (alternative)
python src/02b_make_sliding_windows.py ^
  --events out/events.parquet ^
  --output out/windows.parquet


# 3. Build process graphs
python src/03_build_graphs_stable.py ^
  --events out/events.parquet ^
  --windows out/windows.parquet ^
  --out_graphs out/graphs_stable.pt


# 4. Train TAPAS-like model
python src/train_tapas_like_conditioned.py ^
  --graphs out/graphs_stable.pt ^
  --out_model out/tapas_like_model.pt


# 5. Evaluate the model
python src/05_eval_tapas_metrics.py ^
  --graphs out/graphs_stable.pt ^
  --model out/tapas_like_model.pt

```

