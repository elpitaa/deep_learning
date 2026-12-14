import glob
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.preprocessing import StandardScaler

from .config import (RAW_DIR, DATASET, NUM_FEATURES, TARGET, LOOKBACK, HORIZON,
                     TRAIN_RATIO, VAL_RATIO, HIGH_POLLUTION_PCT)


def load_raw():
    if DATASET == "unijoyo":
        df = pd.read_csv(RAW_DIR / "unijoyo_hourly.csv", parse_dates=["datetime"])
        return df.sort_values(["station", "datetime"]).reset_index(drop=True)
    files = sorted(glob.glob(str(RAW_DIR / "**" / "PRSA_Data_*.csv"), recursive=True))
    assert len(files) == 12, f"Harusnya 12 file, ketemu {len(files)}"
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["datetime"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    return df.sort_values(["station", "datetime"]).reset_index(drop=True)


def fill_missing(df):
    """Isi NA per stasiun (ffill lalu bfill), tanpa melintasi stasiun.
    Simpan penanda NA asli di target supaya tidak dipakai sebagai label."""
    df = df.copy()
    df["target_missing"] = df[TARGET].isna()
    cols = NUM_FEATURES + ["wd"]
    df[cols] = df.groupby("station")[cols].transform(lambda s: s.ffill().bfill())
    return df


def encode(df):
    wd = pd.get_dummies(df["wd"], prefix="wd", dtype=np.float32)
    st = (pd.get_dummies(df["station"], prefix="st", dtype=np.float32)
          if df["station"].nunique() > 1 else pd.DataFrame(index=df.index))
    df = pd.concat([df, wd, st], axis=1)
    return df, list(wd.columns), list(st.columns)


def split_station(g):
    n = len(g)
    n_tr = int(n * TRAIN_RATIO)
    n_va = int(n * VAL_RATIO)
    return g.iloc[:n_tr], g.iloc[n_tr:n_tr + n_va], g.iloc[n_tr + n_va:]


def make_windows(feat, y, miss, meta, L=LOOKBACK, H=HORIZON):
    n = len(feat) - L - H + 1
    X = sliding_window_view(feat, (L, feat.shape[1]))[:n, 0]
    yy = y[L - 1 + H:]
    mm = miss[L - 1 + H:]
    mt = meta.iloc[L - 1 + H:]
    keep = ~mm
    return X[keep], yy[keep], mt[keep]


def prepare_data():
    df = encode(fill_missing(load_raw()))
    df, wd_cols, st_cols = df
    onehot_cols = wd_cols + st_cols

    # 1. Split per stasiun berdasar waktu
    segs = {"train": [], "val": [], "test": []}
    for _, g in df.groupby("station", sort=True):
        tr, va, te = split_station(g)
        segs["train"].append(tr)
        segs["val"].append(va)
        segs["test"].append(te)

    # 2. Scaler hanya dari data train
    train_all = pd.concat(segs["train"])
    scaler = StandardScaler().fit(train_all[NUM_FEATURES])
    t_idx = NUM_FEATURES.index(TARGET)

    # 3. Ambang polusi tinggi (P90) dari train, abaikan NA asli
    valid = train_all.loc[~train_all["target_missing"], TARGET]
    threshold = float(np.percentile(valid, HIGH_POLLUTION_PCT))

    # 4. Sliding window per stasiun per split
    out = {"scaler": scaler, "target_idx": t_idx, "threshold": threshold,
           "n_features": len(NUM_FEATURES) + len(onehot_cols)}
    for name, seg_list in segs.items():
        Xs, ys, ms = [], [], []
        for seg in seg_list:
            num = scaler.transform(seg[NUM_FEATURES]).astype(np.float32)
            feat = np.hstack([num, seg[onehot_cols].values.astype(np.float32)])
            X, y, m = make_windows(feat, num[:, t_idx],
                                   seg["target_missing"].values,
                                   seg[["station", "datetime"]])
            Xs.append(X)
            ys.append(y)
            ms.append(m)
        out[f"X_{name}"] = np.concatenate(Xs)
        out[f"y_{name}"] = np.concatenate(ys)
        out[f"meta_{name}"] = pd.concat(ms, ignore_index=True)
    return out


def inverse_target(y_scaled, data):
    """Kembalikan target ke skala asli (ug/m3)."""
    s, i = data["scaler"], data["target_idx"]
    return y_scaled * s.scale_[i] + s.mean_[i]
