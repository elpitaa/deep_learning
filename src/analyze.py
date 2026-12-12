import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow import keras

from .config import RESULTS, ROOT
from .data import prepare_data, inverse_target

MODEL_DIR = RESULTS / "models"
METRIC_DIR = RESULTS / "metrics"
FIG_DIR = RESULTS / "figures"
SEEDS = list(range(42, 52))

TAG = sys.argv[1] if len(sys.argv) > 1 else "direct"

def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def block_boot(y, pa, pb, mask, B=1000, L=24, seed=0):
    """Selisih RMSE (B - A) dengan block bootstrap. Mengembalikan (rata-rata, CI95)."""
    rng = np.random.default_rng(seed)
    n = len(y) // L * L
    ea = ((pa - y) ** 2)[:n].reshape(-1, L)
    eb = ((pb - y) ** 2)[:n].reshape(-1, L)
    mk = mask[:n].reshape(-1, L)
    nb = ea.shape[0]
    d = []
    for _ in range(B):
        idx = rng.integers(0, nb, nb)
        m = mk[idx]
        d.append(np.sqrt(eb[idx][m].mean()) - np.sqrt(ea[idx][m].mean()))
    return float(np.mean(d)), np.percentile(d, [2.5, 97.5])


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = prepare_data()
    thr, t = data["threshold"], data["target_idx"]
    y = inverse_target(data["y_test"], data)
    naive = inverse_target(data["X_test"][:, -1, t], data)

    preds = {"NAIF": [naive]}
    for cell in ["lstm", "gru"]:
        preds[cell.upper()] = []
        for s in SEEDS:
            m = keras.models.load_model(MODEL_DIR / f"{cell}_{TAG}_seed{s}.keras")
            p = m.predict(data["X_test"], batch_size=1024, verbose=0).ravel()
            preds[cell.upper()].append(inverse_target(p, data))
    ens = {k: np.mean(v, axis=0) for k, v in preds.items()}

    high = y > thr
    allm = np.ones_like(high)

    # 1. Bias saat polusi tinggi (negatif = meremehkan)
    print("\n== BIAS (prediksi - aktual), polusi tinggi, ug/m3 ==")
    for k, v in preds.items():
        b = np.array([np.mean(p[high] - y[high]) for p in v])
        sd = f" ± {b.std(ddof=1):.2f}" if len(b) > 1 else ""
        print(f"  {k:5s}: {b.mean():7.2f}{sd}")

    # 2. RMSE per rentang konsentrasi aktual
    cands = [0, 35, 75, 115, 300]
    edges = sorted([c for c in cands if abs(c - thr) > 10] + [thr]) + [np.inf]
    labels = [f"{lo:.0f}-{hi:.0f}" if np.isfinite(hi) else f">{lo:.0f}"
              for lo, hi in zip(edges[:-1], edges[1:])]
    rows = []
    for lo, hi, lb in zip(edges[:-1], edges[1:], labels):
        m = (y > lo) & (y <= hi)
        if m.sum() == 0:
            continue
        row = {"Rentang": lb, "n": int(m.sum())}
        for k, v in preds.items():
            row[k] = round(np.mean([rmse(p[m], y[m]) for p in v]), 2)
        rows.append(row)
    tab = pd.DataFrame(rows)
    print("\n== RMSE per rentang PM2.5 aktual ==")
    print(tab.to_string(index=False))
    tab.to_csv(METRIC_DIR / f"rmse_per_rentang_{TAG}.csv", index=False)

    # 3. Uji selisih GRU vs LSTM (ensemble rata-rata 5 seed)
    print("\n== Selisih RMSE GRU - LSTM (negatif = GRU lebih baik) ==")
    for name, mask in [("semua_data", allm), ("polusi_tinggi", high)]:
        mean_d, ci = block_boot(y, ens["LSTM"], ens["GRU"], mask)
        sig = "tidak signifikan" if ci[0] <= 0 <= ci[1] else "SIGNIFIKAN"
        print(f"  {name:14s}: {mean_d:+.3f}  CI95 [{ci[0]:+.3f}, {ci[1]:+.3f}]  -> {sig}")

    # 4a. Grafik RMSE per rentang
    ax = tab.set_index("Rentang")[["NAIF", "LSTM", "GRU"]].plot(
        kind="bar", figsize=(8, 4), rot=0)
    ax.set_ylabel("RMSE (µg/m³)")
    ax.set_title("RMSE per rentang PM2.5 aktual (rata-rata 5 seed)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"rmse_per_rentang_{TAG}.png", dpi=150)
    plt.close()

    # 4b. Episode polusi tinggi (jendela 72 jam dengan rata-rata aktual tertinggi)
    W = 72
    roll = np.convolve(y, np.ones(W) / W, mode="valid")
    i0 = int(np.argmax(roll))
    sl = slice(i0, i0 + W)
    plt.figure(figsize=(11, 4))
    plt.plot(y[sl], "k", lw=2, label="Aktual")
    plt.plot(naive[sl], color="gray", ls="--", label="Naif")
    plt.plot(preds["LSTM"][0][sl], label="LSTM (seed 42)")
    plt.plot(preds["GRU"][0][sl], label="GRU (seed 42)")
    plt.axhline(thr, color="orange", ls=":", label=f"Ambang P90 = {thr:.0f}")
    plt.xlabel("Jam ke-")
    plt.ylabel("PM2.5 (µg/m³)")
    plt.title("Episode polusi tinggi pada data uji")
    plt.legend(ncol=5, fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"episode_polusi_tinggi_{TAG}.png", dpi=150)
    plt.close()
    print("\nGrafik tersimpan di results/figures/")


if __name__ == "__main__":
    main()
    
    
    