from tensorflow import keras
from tensorflow.keras import layers
from .config import UNITS

def build_model(cell, input_shape):
    rnn = {"lstm": layers.LSTM, "gru": layers.GRU}[cell]
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        rnn(UNITS),
        layers.Dropout(0.2),
        layers.Dense(1),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return model
