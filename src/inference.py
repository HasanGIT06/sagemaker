import json
import os
import joblib
import numpy as np
import pandas as pd
from feature_engineering.feature_engineering import feature_engineering
from preprocessing.preprocessing import preprocess_data

JSON_CONTENT_TYPE = "application/json"
CLASS_NAMES = ["Not Transported", "Transported"]

def model_fn(model_dir: str):
    return joblib.load(os.path.join(model_dir, "model.pkl"))

def input_fn(request_body, request_content_type: str) -> pd.DataFrame:
    if request_content_type == JSON_CONTENT_TYPE:
        payload = json.loads(request_body)
        instances = payload["instances"]
        return pd.DataFrame(instances)

    raise ValueError(f"Unsupported content type: {request_content_type}")

def predict_fn(input_data: pd.DataFrame, pipeline) -> dict:
    """Run inference. Returns probabilities, predicted class IDs, and labels."""
    input_data = feature_engineering(input_data)
    input_data = preprocess_data(input_data, is_train=False)
    if "Transported" in input_data.columns:
        input_data = input_data.drop(columns=["Transported"])
    probs = pipeline.predict_proba(input_data)
    class_ids = np.argmax(probs, axis=1)
    labels = [CLASS_NAMES[int(i)] for i in class_ids]
    return {
        "probabilities": probs.tolist(),
        "predictions": class_ids.tolist(),
        "labels": labels,
    }

def output_fn(prediction: dict, accept_content_type: str):
    """Serialize the prediction dict for the response body."""
    if accept_content_type == JSON_CONTENT_TYPE:
        return json.dumps(prediction), JSON_CONTENT_TYPE
    raise ValueError(f"Unsupported accept type: {accept_content_type}")