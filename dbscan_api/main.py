from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Why: this finds the files next to main.py, from any terminal folder.
FOLDER = Path(__file__).parent

# Load once when the server starts, not on every request.
model = joblib.load(FOLDER / "dbscan_model.joblib")
scaler = joblib.load(FOLDER / "scaler.joblib")

app = FastAPI(title="DBSCAN API")


class Point(BaseModel):
    values: list[float]  # one number for each column, in training order


@app.get("/")
def home():
    return {
        "message": "DBSCAN API is running",
        "columns_needed": model.n_features_in_,
    }


@app.post("/predict")
def predict(point: Point):
    if len(point.values) != model.n_features_in_:
        raise HTTPException(
            status_code=422,
            detail=f"Send exactly {model.n_features_in_} numbers",
        )

    # Why: new data must be scaled the same way as the training data.
    x = scaler.transform([point.values])[0]

    # DBSCAN has no predict(), so we find the nearest core point ourselves.
    cluster = -1  # -1 means noise (belongs to no cluster)
    if len(model.components_) > 0:
        distances = np.linalg.norm(model.components_ - x, axis=1)
        nearest = distances.argmin()
        if distances[nearest] <= model.eps:
            cluster = int(model.labels_[model.core_sample_indices_[nearest]])

    return {"cluster": cluster, "is_noise": cluster == -1}
