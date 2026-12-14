import json
import numpy as np
from .config import RESULTS

METRIC_DIR = RESULTS / "metrics"


def load():
    data = {}
    for cell in ["lstm", "gru"]:
        for f in sorted(METRIC_DIR.glob(f"{cell}_w*_seed*.json")):
            w = float(f.stem.split("_w")[1].split("_seed")[0])
            j = json.load(open(f))
            data.setdefault((cell, w), []).append(
                (j["val_rmse_polusi_tinggi"], j["val_rmse_semua"]))
    return data


def pick(stats, tol=0.05):
    best_all = min(v[1] for v in stats.values())
    ok = {w: v for w, v in stats.items() if v[1] <= best_all * (1 + tol)}
    return min(ok, key=lambda w: ok[w][0])


def main():
    data = load()
    stats = {}
    print(f"{'model':5s} {'W':>4s} {'n':>2s}  {'val_tinggi':>16s}  {'val_semua':>16s}")
    for (cell, w), v in sorted(data.items()):
        a = np.array(v)
        sd = a.std(axis=0, ddof=1) if len(a) > 1 else np.zeros(2)
        stats.setdefault(cell, {})[w] = (a[:, 0].mean(), a[:, 1].mean())
        print(f"{cell.upper():5s} {w:4g} {len(a):2d}  "
              f"{a[:, 0].mean():7.2f} ± {sd[0]:5.2f}  {a[:, 1].mean():7.2f} ± {sd[1]:5.2f}")

    print("\nPemilihan (val_tinggi terkecil, val_semua <= 105% dari yang terbaik):")
    for cell, s in stats.items():
        print(f"  {cell.upper():5s}: W = {pick(s):g}")
    common = set.intersection(*[set(s) for s in stats.values()])
    pooled = {w: tuple(np.mean([stats[c][w] for c in stats], axis=0)) for w in common}
    print(f"  GABUNGAN (rata-rata LSTM dan GRU): W = {pick(pooled):g}")


if __name__ == "__main__":
    main() 
    