import sys
import json
import numpy as np
import pandas as pd

from .config import RESULTS, ROOT

METRIC_DIR = RESULTS / "metrics"
SCEN = ["semua_data", "polusi_tinggi"]
METRICS = ["MAE", "RMSE", "R2"]


def load_runs(cell, tag):
    files = sorted(METRIC_DIR.glob(f"{cell}_{tag}_seed*.json"))
    return [json.load(open(f)) for f in files]


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "direct"
    runs = {c: load_runs(c, tag) for c in ["lstm", "gru"]}
    base = json.load(open(METRIC_DIR / "baseline_naif.json"))
    rows = []

    for scen in SCEN:
        b = base[scen]
        rows.append({"Skenario": scen, "Model": "NAIF", "n_seed": 1,
                     **{m: f"{b[m]:.3f}" for m in METRICS}})
        for cell, rr in runs.items():
            row = {"Skenario": scen, "Model": cell.upper(), "n_seed": len(rr)}
            for m in METRICS:
                v = np.array([r[scen][m] for r in rr])
                row[m] = f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"
            rows.append(row)

    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(METRIC_DIR / f"ringkasan_{tag}.csv", index=False)

    # Berapa seed GRU lebih baik dari LSTM (seed yang sama)
    print("\nJumlah seed di mana GRU lebih baik dari LSTM:")
    n = min(len(runs["lstm"]), len(runs["gru"]))
    for scen in SCEN:
        for m in METRICS:
            l = np.array([r[scen][m] for r in runs["lstm"][:n]])
            g = np.array([r[scen][m] for r in runs["gru"][:n]])
            wins = (g > l).sum() if m == "R2" else (g < l).sum()
            print(f"  {scen:14s} {m:5s}: {wins}/{n}")


if __name__ == "__main__":
    main()
    