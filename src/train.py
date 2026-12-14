import json
import random
import sys

import numpy as np
import tensorflow as tf
from tensorflow import keras

from .config import RESULTS, ROOT, BATCH_SIZE, EPOCHS
from .data import prepare_data, inverse_target
from .models import build_model
from .evaluate import evaluate_both

SEEDS = [42, 43, 44, 45, 46]
MODES = ["direct"]

MODEL_DIR = RESULTS / "models"
METRIC_DIR = RESULTS / "metrics"


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    tf.random.set_seed(s)


def to_float(d):
    return {k: {m: float(v) for m, v in sub.items()} for k, sub in d.items()}


def main(epochs=EPOCHS):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)

    data = prepare_data()
    thr, t = data["threshold"], data["target_idx"]
    y_true = inverse_target(data["y_test"], data)

    naive = inverse_target(data["X_test"][:, -1, t], data)
    res = to_float(evaluate_both(y_true, naive, thr))
    json.dump(res, open(METRIC_DIR / "baseline_naif.json", "w"), indent=2)
    print("BASELINE NAIF", res)

    input_shape = data["X_train"].shape[1:]
    last = {k: data[f"X_{k}"][:, -1, t] for k in ["train", "val", "test"]}

    for mode in MODES:
        for seed in SEEDS:
            for cell in ["lstm", "gru"]:
                print(f"\n=== {cell.upper()} | {mode} | seed {seed} ===")
                set_seed(seed)

                ytr, yva = data["y_train"], data["y_val"]
                if mode == "residual":
                    ytr = ytr - last["train"]
                    yva = yva - last["val"]

                model = build_model(cell, input_shape)
                hist = model.fit(
                    data["X_train"], ytr,
                    validation_data=(data["X_val"], yva),
                    epochs=epochs, batch_size=BATCH_SIZE, shuffle=True,
                    callbacks=[keras.callbacks.EarlyStopping(
                        monitor="val_loss", patience=5, restore_best_weights=True)],
                    verbose=2,
                )
                pred = model.predict(data["X_test"], batch_size=1024, verbose=0).ravel()
                if mode == "residual":
                    pred = pred + last["test"]
                pred = inverse_target(pred, data)

                res = to_float(evaluate_both(y_true, pred, thr))
                res["epochs_dijalankan"] = len(hist.history["loss"])
                name = f"{cell}_{mode}_seed{seed}"
                model.save(MODEL_DIR / f"{name}.keras")
                json.dump(res, open(METRIC_DIR / f"{name}.json", "w"), indent=2)
                print(cell.upper(), mode, res)


if __name__ == "__main__":
    ep = int(sys.argv[1]) if len(sys.argv) > 1 else EPOCHS
    main(ep)
    