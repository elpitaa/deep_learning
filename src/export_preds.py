import json
import sys

import numpy as np
from tensorflow import keras

from .config import RESULTS, ROOT
from .data import prepare_data, inverse_target

TAG = sys.argv[1] if len(sys.argv) > 1 else "w8"
SEEDS = [42, 43, 44, 45, 46]


def main():
    data = prepare_data()
    t = data["target_idx"]

    out = data["meta_test"].copy()
    out["aktual"] = inverse_target(data["y_test"], data)
    out["naif"] = inverse_target(data["X_test"][:, -1, t], data)

    for cell in ["lstm", "gru"]:
        ps = []
        for s in SEEDS:
            m = keras.models.load_model(
                RESULTS / "models" / f"{cell}_{TAG}_seed{s}.keras")
            p = m.predict(data["X_test"], batch_size=1024, verbose=0).ravel()
            ps.append(inverse_target(p, data))
        out[cell] = np.mean(ps, axis=0)       # rata-rata 5 seed

    out.round(2).to_csv(RESULTS / f"predictions_{TAG}.csv", index=False)
    json.dump({"threshold": data["threshold"]},
              open(RESULTS / f"predictions_{TAG}.json", "w"))
    print("Selesai:", out.shape)


if __name__ == "__main__":
    main()
    