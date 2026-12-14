import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
DATASET = os.environ.get("DATASET", "beijing")
RESULTS = ROOT / "results" if DATASET == "beijing" else ROOT / "results" / DATASET

SEED = 42
LOOKBACK = 24
HORIZON = 1
TRAIN_RATIO, VAL_RATIO = 0.70, 0.15   # sisanya test
HIGH_POLLUTION_PCT = 90

NUM_FEATURES = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3",
                "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
TARGET = "PM2.5"

BATCH_SIZE = 128
EPOCHS = 50
UNITS = 64

