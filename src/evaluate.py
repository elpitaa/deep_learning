import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
    }

def evaluate_both(y_true, y_pred, threshold):
    mask = y_true > threshold
    return {"semua_data": metrics(y_true, y_pred),
            "polusi_tinggi": metrics(y_true[mask], y_pred[mask])}
    
    