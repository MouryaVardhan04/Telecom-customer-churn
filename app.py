import os
import json
import pickle
from typing import Any, Dict, List

from flask import Flask, jsonify, render_template, request, url_for
import numpy as np
import pandas as pd
 # conda activate telecom_env

APP_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_ROOT_DIR, "Model", "telecom_churn_rf_model.pkl")
DATA_PATH = os.path.join(APP_ROOT_DIR, "dataset", "telecom_dataset.csv")
METRICS_PATH = os.path.join(APP_ROOT_DIR, "Model", "metrics.json")


def load_model(model_path: str) -> Any:
    with open(model_path, "rb") as f:
        return pickle.load(f)


app = Flask(__name__)

# Feature names inferred from dataset header (excluding target `Churn`)
FEATURE_NAMES: List[str] = [
    "State",
    "Account length",
    "Area code",
    "International plan",
    "Voice mail plan",
    "Number vmail messages",
    "Total day minutes",
    "Total day calls",
    "Total day charge",
    "Total eve minutes",
    "Total eve calls",
    "Total eve charge",
    "Total night minutes",
    "Total night calls",
    "Total night charge",
    "Total intl minutes",
    "Total intl calls",
    "Total intl charge",
    "Customer service calls",
]


raw_loaded = load_model(MODEL_PATH)
bundle_mode = isinstance(raw_loaded, dict) and all(k in raw_loaded for k in ("model", "scaler", "feature_names"))
if bundle_mode:
    model = raw_loaded["model"]
    scaler = raw_loaded.get("scaler")
    trained_feature_names = raw_loaded.get("feature_names")
    label_encoders_bundle = raw_loaded.get("label_encoders", {})
else:
    model = raw_loaded
    scaler = None
    trained_feature_names = None
    label_encoders_bundle = {}

# --------- Correlation cache for analysis ---------
_CHURN_CORR_CACHE: Dict[str, float] = {}

def _compute_churn_correlations() -> Dict[str, float]:
    """Compute Pearson correlations of features with churn (encoded to 0/1). Cached in-memory."""
    global _CHURN_CORR_CACHE
    if _CHURN_CORR_CACHE:
        return _CHURN_CORR_CACHE
    try:
        df = pd.read_csv(DATA_PATH)
        df_enc = df.copy()
        df_enc["Churn"] = (
            df_enc["Churn"].astype(str).str.lower().isin(["true", "yes", "1"]).astype(int)
        )
        for col in df_enc.select_dtypes(include=["object"]).columns:
            if col != "Churn":
                df_enc[col] = df_enc[col].astype("category").cat.codes
        corr = df_enc.corr(numeric_only=True)
        churn_corr = corr["Churn"].drop("Churn", errors="ignore")
        _CHURN_CORR_CACHE = {str(k): float(v) for k, v in churn_corr.items()}
    except Exception:
        _CHURN_CORR_CACHE = {}
    return _CHURN_CORR_CACHE

def _feature_stats() -> Dict[str, Dict[str, float]]:
    """Return per-feature mean/std for numeric comparison."""
    stats: Dict[str, Dict[str, float]] = {}
    try:
        df = pd.read_csv(DATA_PATH)
        # encode yes/no to numeric for the two binary plans
        tmp = df.copy()
        for col in ["International plan", "Voice mail plan"]:
            if col in tmp.columns:
                tmp[col] = tmp[col].astype(str).str.lower().isin(["yes", "true", "1"]).astype(float)
        for col in FEATURE_NAMES:
            if col in tmp.columns:
                s = pd.to_numeric(tmp[col], errors="coerce")
                stats[col] = {"mean": float(s.mean()), "std": float(s.std(ddof=0) or 0.0)}
    except Exception:
        pass
    return stats

def _zscore(value: float, mean: float, std: float) -> float:
    if std and std > 0:
        return (value - mean) / std
    return 0.0

def generate_customer_analysis(record: Dict[str, Any], churn_probability: float, predicted_label: Any = None) -> Dict[str, Any]:
    """
    Build:
    - summary: short text
    - insights: up to 5 feature-driven bullets
    - recommendations: up to 5 action bullets
    Uses dataset correlations to justify cause-effect.
    """
    corr_map = _compute_churn_correlations()
    stats = _feature_stats()

    # Normalize key binary fields for reasoning
    def yn_to_float(v: Any) -> float:
        s = str(v).strip().lower()
        if s in ("yes", "y", "true", "1"): return 1.0
        if s in ("no", "n", "false", "0"): return 0.0
        try:
            return float(v)
        except Exception:
            return np.nan

    # Build comparable numeric view of the record
    numeric_view: Dict[str, float] = {}
    for name in FEATURE_NAMES:
        v = record.get(name)
        if name in ("International plan", "Voice mail plan"):
            numeric_view[name] = yn_to_float(v)
        elif name == "State":
            continue
        else:
            try:
                numeric_view[name] = float(v)
            except Exception:
                numeric_view[name] = np.nan

    # Rank features by contribution proxy: |corr| * standardized value sign-aligned
    scored: List[Dict[str, Any]] = []
    for feat, val in numeric_view.items():
        if feat not in corr_map or np.isnan(val):
            continue
        corr = corr_map[feat]
        feat_stats = stats.get(feat, {"mean": 0.0, "std": 0.0})
        z = _zscore(val, feat_stats.get("mean", 0.0), feat_stats.get("std", 0.0))
        direction = np.sign(corr) * np.sign(z)  # +1 if value moves risk-aligned with corr
        score = abs(corr) * abs(z) * (1 if direction >= 0 else 0.5)
        scored.append({"feature": feat, "value": val, "corr": corr, "z": z, "score": score})

    # Sort by score descending and take top explanations
    top = sorted(scored, key=lambda d: d["score"], reverse=True)[:8]

    # Build human-readable insights referencing correlation (simple daily language)
    insights: List[str] = []
    for t in top:
        feat = t["feature"]
        corr = t["corr"]
        z = t["z"]
        if abs(t["score"]) < 0.05:
            continue
        magnitude = "on the higher side" if z > 0.5 else ("on the lower side" if z < -0.5 else "around average")
        effect = "usually makes people think of leaving" if corr > 0 else "usually keeps people comfortable to stay"
        # Keep a short cause-effect note with correlation number in simple words
        insights.append(f"{feat} is {magnitude}. This {effect} (corr {corr:+.2f}).")
        if len(insights) >= 5:
            break

    # Use predicted label to decide messaging; fall back to probability threshold if label missing
    high = None
    try:
        if predicted_label is not None:
            high = int(predicted_label) == 1
    except Exception:
        high = None
    if high is None:
        high = churn_probability is not None and churn_probability > 0.5
    # Summary
    prob_txt = f"{churn_probability:.2f}" if churn_probability is not None else "N/A"
    if high:
        summary = (
            "Customer looks at risk of leaving. Let’s act quickly with simple, helpful offers."
        )
    else:
        summary = (
            "Customer looks comfortable—not likely to leave. Let’s add a few thoughtful benefits to keep them happy."
        )

    # Recommendations based on dominant drivers
    recommendations: List[str] = []
    # Map feature keywords to actions
    def add(rec: str):
        if len(recommendations) < 5:
            recommendations.append(rec)

    # Heuristics for key features in this dataset
    feat_index = {d["feature"]: d for d in top}
    cust_calls = feat_index.get("Customer service calls")
    if cust_calls and cust_calls["z"] > 0.5:
        if high:
            add("Arrange a quick call-back from a senior agent; solve the issue end‑to‑end.")
            add("Give a small bill credit as a goodwill gesture after fixing the problem.")
        else:
            add("Do a friendly follow‑up call/WhatsApp to confirm everything is okay now.")

    day_minutes = feat_index.get("Total day minutes")
    if day_minutes and day_minutes["z"] > 0.7:
        if high:
            add("Offer a plan with more daytime benefits or rollover so the bill feels lighter.")
        else:
            add("Suggest a value plan that fits daytime usage; add a small loyalty discount.")

    intl_plan = feat_index.get("International plan")
    if intl_plan and intl_plan["value"] == 1.0:
        if high:
            add("Share a limited‑time cheaper international pack or bundle to reduce worry about costs.")
        else:
            add("Give a small bonus on international calls as a thank‑you for staying.")

    vmail = feat_index.get("Voice mail plan")
    if vmail and vmail["value"] == 0.0 and not high:
        add("Offer voicemail/free caller‑tunes combo at a friendly loyalty price.")

    eve_or_night_heavy = any(
        (feat_index.get(f) and feat_index[f]["z"] > 0.7)
        for f in ["Total eve minutes", "Total night minutes"]
    )
    if eve_or_night_heavy:
        if high:
            add("Give an off‑peak pack at a special price for 3 months to build trust.")
        else:
            add("Invite the customer to an off‑peak rewards plan with small monthly perks.")

    # Fallback generic recs to reach 3-5 items
    if len(recommendations) < 3:
        if high:
            add("Provide a simple savings offer: 5–10% bill relief for 2–3 months.")
            add("Promise hassle‑free service: one WhatsApp point of contact and quick callbacks.")
        else:
            add("Say thank you: add small monthly cashback/points for continued usage.")
            add("Festival‑time surprise: extra data or OTT pack for the family for a month.")

    # Ensure max 5
    recommendations = recommendations[:5]

    return {
        "summary": summary,
        "insights": insights,
        "recommendations": recommendations,
    }

# Build a stable mapping for State if needed (based on dataset)
STATE_TO_CODE: Dict[str, int] = {}
NUMERIC_MEANS: Dict[str, float] = {}
try:
    _df_small = pd.read_csv(DATA_PATH)
    unique_states = sorted(_df_small["State"].astype(str).unique().tolist())
    STATE_TO_CODE = {s: i for i, s in enumerate(unique_states)}
    # compute means for numeric fields to fill NAs
    for col in [
        "Account length",
        "Area code",
        "Number vmail messages",
        "Total day minutes",
        "Total day calls",
        "Total day charge",
        "Total eve minutes",
        "Total eve calls",
        "Total eve charge",
        "Total night minutes",
        "Total night calls",
        "Total night charge",
        "Total intl minutes",
        "Total intl calls",
        "Total intl charge",
        "Customer service calls",
    ]:
        if col in _df_small.columns:
            try:
                NUMERIC_MEANS[col] = float(pd.to_numeric(_df_small[col], errors="coerce").mean())
            except Exception:
                pass
except Exception:
    STATE_TO_CODE = {}
    NUMERIC_MEANS = {}


def coerce_types(record: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert incoming values to likely types. Assumes a model/pipeline handles any
    remaining preprocessing (e.g., categorical encoders for `State`, Yes/No fields).
    """
    numeric_fields = {
        "Account length",
        "Area code",
        "Number vmail messages",
        "Total day minutes",
        "Total day calls",
        "Total day charge",
        "Total eve minutes",
        "Total eve calls",
        "Total eve charge",
        "Total night minutes",
        "Total night calls",
        "Total night charge",
        "Total intl minutes",
        "Total intl calls",
        "Total intl charge",
        "Customer service calls",
    }

    yes_no_fields = {"International plan", "Voice mail plan"}

    coerced: Dict[str, Any] = {}
    for key in FEATURE_NAMES:
        value = record.get(key, None)
        if key in numeric_fields:
            try:
                coerced[key] = float(value) if value is not None and value != "" else np.nan
            except Exception:
                coerced[key] = np.nan
        elif key in yes_no_fields:
            if value is None:
                coerced[key] = value
            else:
                v = str(value).strip().lower()
                if v in ("yes", "y", "true", "1"):
                    coerced[key] = "Yes"
                elif v in ("no", "n", "false", "0"):
                    coerced[key] = "No"
                else:
                    coerced[key] = value
        else:
            coerced[key] = value
    return coerced


def _build_feature_vectors_numeric(record: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Return candidate numeric vectors: with and without state.
    Order follows dataset column order, mapping Yes/No to 1/0, floats otherwise.
    """
    # Map Yes/No
    def yesno(v: Any) -> float:
        if v is None:
            return np.nan
        s = str(v).strip().lower()
        if s in ("yes", "y", "true", "1"):
            return 1.0
        if s in ("no", "n", "false", "0"):
            return 0.0
        return np.nan

    # Build values in declared FEATURE_NAMES order
    vals_no_state: List[float] = []
    vals_with_state: List[float] = []

    for name in FEATURE_NAMES:
        v = record.get(name)
        if name == "State":
            # Use training-time label encoding for State when available; fall back to dataset mapping
            if bundle_mode and "State" in label_encoders_bundle:
                try:
                    code = float(v) if v is not None and str(v) != "" else -1.0
                except Exception:
                    code = -1.0
            else:
                code = float(STATE_TO_CODE.get(str(v), -1)) if v is not None else -1.0
            vals_with_state.append(code)
            # skip adding to vals_no_state
            continue
        if name in ("International plan", "Voice mail plan"):
            val = yesno(v)
        else:
            try:
                val = float(v) if v is not None and v != "" else np.nan
            except Exception:
                val = np.nan
            if np.isnan(val):
                # fill with dataset mean if available
                mean_val = NUMERIC_MEANS.get(name)
                if mean_val is not None:
                    val = float(mean_val)
        vals_no_state.append(val)
        vals_with_state.append(val)

    X_with = np.asarray(vals_with_state, dtype=float).reshape(1, -1)
    X_without = np.asarray(vals_no_state, dtype=float).reshape(1, -1)
    # Apply scaler if we have a trained bundle and feature names length matches
    if bundle_mode and scaler is not None and trained_feature_names is not None:
        # If training excluded 'State', prefer without_state
        if len(trained_feature_names) == X_without.shape[1]:
            X_without = scaler.transform(X_without)
        elif len(trained_feature_names) == X_with.shape[1]:
            X_with = scaler.transform(X_with)
    return {"with_state": X_with, "without_state": X_without}


def predict_from_record(record: Dict[str, Any]) -> Dict[str, Any]:
    # Prepare numeric candidate inputs
    if bundle_mode and label_encoders_bundle:
        # Apply label encoders to categorical inputs to mirror training
        rec = dict(record)
        for col, le in label_encoders_bundle.items():
            if col in rec:
                try:
                    rec[col] = le.transform([str(rec[col])])[0]
                except Exception:
                    # unseen label -> map to 0
                    rec[col] = 0
        candidates = _build_feature_vectors_numeric(rec)
    else:
        candidates = _build_feature_vectors_numeric(coerce_types(record))
    X_with = candidates["with_state"]
    X_without = candidates["without_state"]

    # Choose vector matching model input size if available
    X = None
    try:
        n_expected = getattr(model, "n_features_in_", None)
        if n_expected is not None:
            if X_without.shape[1] == n_expected:
                X = X_without
            elif X_with.shape[1] == n_expected:
                X = X_with
    except Exception:
        X = None
    if X is None:
        # default to without_state (most common when model trained on numeric only)
        X = X_without

    # Debug logging to help diagnose constant predictions
    try:
        print(
            {
                "expected_features": getattr(model, "n_features_in_", None),
                "chosen_shape": X.shape,
                "first5": X.flatten().tolist()[:5],
            }
        )
    except Exception:
        pass

    y_pred = model.predict(X)
    proba = None
    if hasattr(model, "predict_proba"):
        try:
            proba_arr = model.predict_proba(X)
            if isinstance(proba_arr, list):
                proba_arr = np.array(proba_arr)
            if proba_arr.ndim == 2 and proba_arr.shape[1] >= 2:
                proba = float(proba_arr[0, 1])
            elif proba_arr.ndim == 1:
                proba = float(proba_arr[0])
        except Exception:
            proba = None

    # Apply configurable decision threshold if probability available (default 0.30)
    pred_value = (y_pred[0].item() if hasattr(y_pred[0], "item") else y_pred[0])
    threshold_env = os.getenv("CHURN_DECISION_THRESHOLD")
    try:
        threshold = float(threshold_env) if threshold_env is not None else 0.30
    except Exception:
        threshold = 0.30
    if proba is not None:
        pred_value = 1 if proba >= threshold else 0

    return {
        "prediction": pred_value,
        "probability": proba,
        "threshold": threshold,
    }


def _prepare_eda_context() -> Dict[str, Any]:
    df = pd.read_csv(DATA_PATH)
    df["Churn"] = df["Churn"].astype(str)
    df["International plan"] = df["International plan"].astype(str)
    df["Voice mail plan"] = df["Voice mail plan"].astype(str)

    total_customers = len(df)
    churn_rate = (df["Churn"].str.lower().isin(["true", "yes", "1"]).mean()) * 100.0
    avg_cust_serv_calls = float(df["Customer service calls"].mean())
    avg_day_minutes = float(df["Total day minutes"].mean())
    intl_plan_rate = (df["International plan"].str.lower().eq("yes").mean()) * 100.0
    voicemail_plan_rate = (df["Voice mail plan"].str.lower().eq("yes").mean()) * 100.0

    # Home page no longer shows correlation matrix or churn-by-state chart

    kpis = {
        "total_customers": total_customers,
        "churn_rate": churn_rate,
        "avg_cust_serv_calls": avg_cust_serv_calls,
        "avg_day_minutes": avg_day_minutes,
        "intl_plan_rate": intl_plan_rate,
        "voicemail_plan_rate": voicemail_plan_rate,
    }

    metrics = None
    try:
        with open(METRICS_PATH, "r") as f:
            metrics = json.load(f)
    except Exception:
        metrics = None

    return {
        "kpis": kpis,
        "metrics": metrics,
    }


@app.route("/", methods=["GET", "POST"])
def index():
    eda_ctx = _prepare_eda_context()
    result = None
    inputs = None
    analysis = None
    if request.method == "POST":
        form_data: Dict[str, Any] = {key: request.form.get(key) for key in FEATURE_NAMES}
        inputs = form_data
        result = predict_from_record(form_data)
        try:
            analysis = generate_customer_analysis(form_data, result.get("probability"), result.get("prediction"))
        except Exception:
            analysis = None
    return render_template(
        "index.html",
        feature_names=FEATURE_NAMES,
        result=result,
        inputs=inputs,
        analysis=analysis,
        kpis=eda_ctx["kpis"],
        metrics=eda_ctx["metrics"],
    )


# --------- Dedicated EDA page ---------
@app.route("/eda", methods=["GET"])
def eda_page():
    df = pd.read_csv(DATA_PATH)
    df["Churn"] = df["Churn"].astype(str).str.lower().isin(["true", "yes", "1"]).map({True: "True", False: "False"})

    numeric_cols = [
        "Account length","Area code","Number vmail messages","Total day minutes","Total day calls","Total day charge",
        "Total eve minutes","Total eve calls","Total eve charge","Total night minutes","Total night calls","Total night charge",
        "Total intl minutes","Total intl calls","Total intl charge","Customer service calls"
    ]

    # Churn distribution
    churn_counts = df["Churn"].value_counts().reindex(["False","True"]).fillna(0)

    # Categorical vs churn
    def cat_stacked(col: str):
        ct = df.groupby([col, "Churn"]).size().unstack(fill_value=0)
        return {
            "labels": ct.index.astype(str).tolist(),
            "false": ct.get("False", pd.Series()).tolist(),
            "true": ct.get("True", pd.Series()).tolist(),
        }
    intl_vs_churn = cat_stacked("International plan")
    vm_vs_churn = cat_stacked("Voice mail plan")

    # Histograms for selected numeric columns (cap to 8 to keep page light)
    sel_cols = numeric_cols[:8]
    histograms = {}
    for col in sel_cols:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        histograms[col] = series.tolist()[:5000]

    # KDE-like two arrays per feature by churn for a couple of key features
    def kde_payload(col: str):
        a = pd.to_numeric(df[df["Churn"]=="False"][col], errors="coerce").dropna().tolist()[:4000]
        b = pd.to_numeric(df[df["Churn"]=="True"][col], errors="coerce").dropna().tolist()[:4000]
        return {"false": a, "true": b}
    kde_day_minutes = kde_payload("Total day minutes")
    kde_cust_calls = kde_payload("Customer service calls")
    kde_intl_calls = kde_payload("Total intl calls")
    kde_vmail = kde_payload("Number vmail messages")

    payload = {
        "churn_distribution": {"labels": ["False","True"], "values": [int(churn_counts.get("False",0)), int(churn_counts.get("True",0))]},
        "intl_vs_churn": intl_vs_churn,
        "vm_vs_churn": vm_vs_churn,
        "histograms": histograms,
        "kde": {
            "Total day minutes": kde_day_minutes,
            "Customer service calls": kde_cust_calls,
            "Total intl calls": kde_intl_calls,
            "Number vmail messages": kde_vmail,
        },
    }

    return render_template("eda.html", eda=json.dumps(payload))


# --------- Report page with metrics and correlation insights ---------
@app.route("/report", methods=["GET"])
def report_page():
    # Load metrics
    metrics = None
    try:
        with open(METRICS_PATH, "r") as f:
            metrics = json.load(f)
    except Exception:
        metrics = None

    # Build correlation matrix, top correlated pairs, and top churn states
    df = pd.read_csv(DATA_PATH)
    df_enc = df.copy()
    df_enc["Churn"] = df_enc["Churn"].astype(str).str.lower().isin(["true","yes","1"]).astype(int)
    for col in df_enc.select_dtypes(include=["object"]).columns:
        if col != "Churn":
            df_enc[col] = df_enc[col].astype("category").cat.codes
    corr = df_enc.corr(numeric_only=True)
    corr_payload = {
        "z": corr.values.tolist(),
        "x": corr.columns.tolist(),
        "y": corr.index.tolist(),
    }

    pairs = []
    cols = corr.columns.tolist()
    for i in range(len(cols)):
        for j in range(i+1, len(cols)):
            pairs.append({
                "a": cols[i],
                "b": cols[j],
                "corr": float(corr.iloc[i,j])
            })
    top_pairs = sorted(pairs, key=lambda d: abs(d["corr"]), reverse=True)[:10]

    # Top 10 states by churn
    churn_by_state = (
        df.groupby("State")["Churn"].apply(lambda s: s.astype(str).str.lower().isin(["true","yes","1"]).mean() * 100)
        .sort_values(ascending=False).head(10)
    )
    top_states = {
        "labels": churn_by_state.index.tolist(),
        "values": [float(x) for x in churn_by_state.values.tolist()],
    }

    insights = [
        "Higher total day minutes associates with churn; consider usage-based retention offers.",
        "Frequent customer service calls correlate with churn; improve first-contact resolution.",
        "International plan adoption and churn show signal; review pricing and messaging.",
    ]
    improvements = [
        "Proactively reach high-usage customers with loyalty discounts.",
        "Flag customers with >3 service calls for priority support callbacks.",
        "Bundle voicemail/international features to increase perceived value.",
    ]

    return render_template(
        "report.html",
        metrics=metrics,
        corr=json.dumps(corr_payload),
        top_states=json.dumps(top_states),
        top_pairs=top_pairs,
        insights=insights,
        improvements=improvements,
    )


@app.route("/api/predict", methods=["POST"])
def predict_api():
    try:
        payload = request.get_json(force=True, silent=False)
        if isinstance(payload, list):
            results: List[Dict[str, Any]] = []
            for row in payload:
                pred = predict_from_record(row)
                analysis = generate_customer_analysis(row, pred.get("probability"), pred.get("prediction"))
                results.append({**pred, **{"analysis": analysis}})
            return jsonify({"results": results})
        elif isinstance(payload, dict):
            result = predict_from_record(payload)
            analysis = generate_customer_analysis(payload, result.get("probability"), result.get("prediction"))
            return jsonify({**result, **{"analysis": analysis}})
        else:
            return jsonify({"error": "Invalid JSON payload"}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5030"))
    app.run(host="0.0.0.0", port=port, debug=True)


