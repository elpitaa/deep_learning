import json
import sys

import numpy as np
from tensorflow import keras

from .config import BATCH_SIZE, EPOCHS
from .data import prepare_data, inverse_target
from .models import build_model
from .evaluate import evaluate_both
from .train import set_seed, to_float, MODEL_DIR, METRIC_DIR


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main(W, seeds):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)

    data = prepare_data()
    thr = data["threshold"]
    sc, ti = data["scaler"], data["target_idx"]
    thr_sc = (thr - sc.mean_[ti]) / sc.scale_[ti]      # ambang di skala ter-normalisasi

    w_tr = np.where(data["y_train"] > thr_sc, W, 1.0).astype("float32")
    w_va = np.where(data["y_val"] > thr_sc, W, 1.0).astype("float32")

    y_test = inverse_target(data["y_test"], data)
    y_val = inverse_target(data["y_val"], data)
    hi_test, hi_val = y_test > thr, y_val > thr
    input_shape = data["X_train"].shape[1:]

    for seed in seeds:
        for cell in ["lstm", "gru"]:
            print(f"\n=== {cell.upper()} | bobot W={W} | seed {seed} ===")
            set_seed(seed)
            model = build_model(cell, input_shape)
            hist = model.fit(
                data["X_train"], data["y_train"], sample_weight=w_tr,
                validation_data=(data["X_val"], data["y_val"], w_va),
                epochs=EPOCHS, batch_size=BATCH_SIZE, shuffle=True,
                callbacks=[keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=5, restore_best_weights=True)],
                verbose=2,
            )
            pv = inverse_target(
                model.predict(data["X_val"], batch_size=1024, verbose=0).ravel(), data)
            pt = inverse_target(
                model.predict(data["X_test"], batch_size=1024, verbose=0).ravel(), data)

            res = to_float(evaluate_both(y_test, pt, thr))
            res["bias_polusi_tinggi"] = float(np.mean(pt[hi_test] - y_test[hi_test]))
            res["val_rmse_polusi_tinggi"] = rmse(pv[hi_val], y_val[hi_val])
            res["val_rmse_semua"] = rmse(pv, y_val)
            res["epochs_dijalankan"] = len(hist.history["loss"])

            name = f"{cell}_w{W:g}_seed{seed}"
            model.save(MODEL_DIR / f"{name}.keras")
            json.dump(res, open(METRIC_DIR / f"{name}.json", "w"), indent=2)
            print(cell.upper(), f"W={W:g}", res)


if __name__ == "__main__":
    W = float(sys.argv[1])
    seeds = [int(s) for s in sys.argv[2:]] or [42]
    main(W, seeds)
    