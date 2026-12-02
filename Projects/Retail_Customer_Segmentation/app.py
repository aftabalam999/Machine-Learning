from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "retail_customer_segmentation.joblib"

app = Flask(__name__)

# Load trained model bundle once at startup
model_bundle = joblib.load(MODEL_PATH)
kmeans = model_bundle["model"]
scaler = model_bundle["scaler"]
FEATURES = list(model_bundle["features"])
SEGMENT_DESCRIPTIONS = model_bundle.get("segment_descriptions", {})

FEATURE_LABELS = {
    "Fresh": "Fresh Products",
    "Milk": "Milk & Dairy",
    "Grocery": "Grocery",
    "Frozen": "Frozen Goods",
    "Detergents_Paper": "Detergents & Paper",
    "Delicassen": "Delicatessen",
}

DEFAULT_INPUTS = {
    "Fresh": 12000,
    "Milk": 5000,
    "Grocery": 7000,
    "Frozen": 1500,
    "Detergents_Paper": 2500,
    "Delicassen": 1000,
}


def compute_cluster_profiles() -> list[dict]:
    """Convert scaled K-Means centroids back to approximate original spending."""
    centers_orig = np.expm1(scaler.inverse_transform(kmeans.cluster_centers_))
    profiles = []
    for cluster_id, row in enumerate(centers_orig):
        values = {feat: round(float(val)) for feat, val in zip(FEATURES, row)}
        profiles.append(
            {
                "cluster": cluster_id,
                "description": SEGMENT_DESCRIPTIONS.get(
                    cluster_id, f"Customer Cluster {cluster_id}"
                ),
                "centroids": values,
            }
        )
    return profiles


CLUSTER_PROFILES = compute_cluster_profiles()


def parse_spending_inputs(raw_data: dict) -> tuple[dict[str, float] | None, str | None]:
    """Validate and parse spending inputs for all model features."""
    parsed: dict[str, float] = {}
    for feat in FEATURES:
        raw_val = raw_data.get(feat)
        if raw_val is None or str(raw_val).strip() == "":
            return None, f"Please provide a value for {FEATURE_LABELS.get(feat, feat)}."
        try:
            num = float(raw_val)
        except (TypeError, ValueError):
            return None, f"Invalid number for {FEATURE_LABELS.get(feat, feat)}."
        if not np.isfinite(num) or num < 0:
            return None, f"{FEATURE_LABELS.get(feat, feat)} must be a non-negative number."
        parsed[feat] = num
    return parsed, None


def predict_segment(spending: dict[str, float]) -> dict:
    """Apply log1p + StandardScaler and predict the K-Means cluster."""
    input_df = pd.DataFrame([spending])[FEATURES]
    log_transformed = np.log1p(input_df)
    scaled = scaler.transform(log_transformed)
    cluster_id = int(kmeans.predict(scaled)[0])

    centroid = CLUSTER_PROFILES[cluster_id]["centroids"]
    comparison = []
    for feat in FEATURES:
        cust_val = spending[feat]
        cent_val = centroid[feat]
        max_val = max(cust_val, cent_val, 1)
        comparison.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS.get(feat, feat),
                "customer": round(cust_val, 2),
                "centroid": cent_val,
                "customer_pct": round((cust_val / max_val) * 100, 1),
                "centroid_pct": round((cent_val / max_val) * 100, 1),
            }
        )

    return {
        "cluster": cluster_id,
        "description": SEGMENT_DESCRIPTIONS.get(
            cluster_id, f"Customer Cluster {cluster_id}"
        ),
        "comparison": comparison,
    }


@app.route("/", methods=["GET", "POST"])
def index():
    form_values = dict(DEFAULT_INPUTS)
    prediction = None
    error = None

    if request.method == "POST":
        form_values = {feat: request.form.get(feat, "") for feat in FEATURES}
        parsed, error = parse_spending_inputs(form_values)
        if parsed is not None:
            prediction = predict_segment(parsed)

    return render_template(
        "index.html",
        features=FEATURES,
        feature_labels=FEATURE_LABELS,
        form_values=form_values,
        prediction=prediction,
        error=error,
        cluster_profiles=CLUSTER_PROFILES,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Expected a JSON object with spending features."}), 400

    parsed, error = parse_spending_inputs(payload)
    if error:
        return jsonify({"error": error}), 400

    return jsonify(predict_segment(parsed))


if __name__ == "__main__":
    app.run(debug=True, port=5000)
