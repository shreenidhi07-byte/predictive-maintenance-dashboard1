"""
Predictive Maintenance ML Pipeline
====================================
Simulates sensor data, engineers features, trains multiple ML models,
validates with confusion matrix + ROC, and exports results as JSON
for the dashboard.
"""

import json
import warnings
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, roc_auc_score, roc_curve,
    classification_report, accuracy_score
)

warnings.filterwarnings("ignore")
np.random.seed(42)


# ─── 1. SYNTHETIC SENSOR DATA ────────────────────────────────────────────────

def generate_sensor_data(n_samples: int = 3000) -> pd.DataFrame:
    """Generate realistic multivariate sensor time-series with failure labels."""
    timestamps = [datetime(2024, 1, 1) + timedelta(hours=i) for i in range(n_samples)]

    # Baseline healthy signals
    temperature = 65 + 10 * np.sin(np.linspace(0, 12 * np.pi, n_samples)) + np.random.normal(0, 2, n_samples)
    pressure    = 120 + 8  * np.cos(np.linspace(0, 8  * np.pi, n_samples)) + np.random.normal(0, 3, n_samples)
    vibration   = 0.3 + 0.1 * np.abs(np.random.normal(0, 1, n_samples))
    rotation    = 1500 + 50 * np.sin(np.linspace(0, 6 * np.pi, n_samples)) + np.random.normal(0, 10, n_samples)
    current     = 12  + 2  * np.sin(np.linspace(0, 10 * np.pi, n_samples)) + np.random.normal(0, 0.5, n_samples)

    # Inject pre-failure degradation patterns (~12% failure rate)
    failure_mask = np.zeros(n_samples, dtype=int)
    failure_windows = []
    i = 0
    while i < n_samples:
        if np.random.random() < 0.04:
            start = max(0, i - 48)
            end   = min(n_samples, i + 1)
            failure_windows.append((start, end))
            # Gradual drift before failure
            for j in range(start, end):
                progress = (j - start) / max(1, end - start)
                temperature[j] += 25 * progress ** 2
                pressure[j]    += 30 * progress
                vibration[j]   += 2.5 * progress ** 1.5
                rotation[j]    -= 200 * progress
                current[j]     += 5 * progress
            failure_mask[max(0, end - 12):end] = 1
            i = end + np.random.randint(50, 150)
        else:
            i += 1

    df = pd.DataFrame({
        "timestamp"  : timestamps,
        "temperature": np.clip(temperature, 40, 130),
        "pressure"   : np.clip(pressure, 80, 220),
        "vibration"  : np.clip(vibration, 0.05, 5.0),
        "rotation"   : np.clip(rotation, 800, 2000),
        "current"    : np.clip(current, 5, 30),
        "failure"    : failure_mask,
    })
    return df, failure_windows


# ─── 2. FEATURE ENGINEERING ──────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Rolling stats, ratios, lag features, cycle counter."""
    d = df.copy()

    sensors = ["temperature", "pressure", "vibration", "rotation", "current"]

    for col in sensors:
        d[f"{col}_roll_mean_24h"] = d[col].rolling(24, min_periods=1).mean()
        d[f"{col}_roll_std_24h"]  = d[col].rolling(24, min_periods=1).std().fillna(0)
        d[f"{col}_roll_max_24h"]  = d[col].rolling(24, min_periods=1).max()
        d[f"{col}_lag_1"]         = d[col].shift(1).fillna(d[col])
        d[f"{col}_lag_6"]         = d[col].shift(6).fillna(d[col])
        d[f"{col}_delta"]         = d[col].diff().fillna(0)

    # Domain-specific composite features
    d["temp_pressure_ratio"]  = d["temperature"] / (d["pressure"] + 1)
    d["vibration_x_rotation"] = d["vibration"] * d["rotation"] / 1000
    d["power_estimate"]       = d["current"] * d["rotation"] / 1000
    d["thermal_stress"]       = (d["temperature"] - 65) ** 2 / 100
    d["cycle_count"]          = np.arange(len(d))
    d["hour_of_day"]          = [ts.hour for ts in d["timestamp"]]
    d["day_of_week"]          = [ts.weekday() for ts in d["timestamp"]]

    return d


# ─── 3. TRAIN MODELS ─────────────────────────────────────────────────────────

def train_models(df_feat: pd.DataFrame):
    feature_cols = [c for c in df_feat.columns
                    if c not in ("timestamp", "failure")]

    X = df_feat[feature_cols].values
    y = df_feat["failure"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    models = {
        "Random Forest"        : RandomForestClassifier(n_estimators=120, max_depth=12, random_state=42, class_weight="balanced"),
        "Gradient Boosting"    : GradientBoostingClassifier(n_estimators=120, learning_rate=0.08, max_depth=5, random_state=42),
        "Logistic Regression"  : LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    }

    results = {}
    best_auc, best_model_name, best_proba = 0, None, None

    for name, clf in models.items():
        X_tr = X_train_s if name == "Logistic Regression" else X_train
        X_te = X_test_s  if name == "Logistic Regression" else X_test

        clf.fit(X_tr, y_train)
        y_pred  = clf.predict(X_te)
        y_proba = clf.predict_proba(X_te)[:, 1]

        cm  = confusion_matrix(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)
        acc = accuracy_score(y_test, y_pred)
        fpr, tpr, _ = roc_curve(y_test, y_proba)

        results[name] = {
            "accuracy"      : round(acc, 4),
            "roc_auc"       : round(auc, 4),
            "confusion_matrix": cm.tolist(),
            "roc_fpr"       : [round(v, 4) for v in fpr.tolist()[::10]],
            "roc_tpr"       : [round(v, 4) for v in tpr.tolist()[::10]],
            "report"        : classification_report(y_test, y_pred, output_dict=True),
        }

        if auc > best_auc:
            best_auc, best_model_name = auc, name
            best_proba = y_proba

        print(f"  ✓ {name:25s} | Acc: {acc:.3f} | AUC: {auc:.3f}")

    # Feature importances from RF
    rf = models["Random Forest"]
    importances = dict(zip(feature_cols,
                           [round(v, 5) for v in rf.feature_importances_]))
    top_features = sorted(importances.items(), key=lambda x: -x[1])[:12]

    return results, best_model_name, X_test, y_test, best_proba, top_features


# ─── 4. SENSOR STATISTICS ────────────────────────────────────────────────────

def sensor_stats(df: pd.DataFrame) -> dict:
    sensors = ["temperature", "pressure", "vibration", "rotation", "current"]
    stats = {}
    for s in sensors:
        stats[s] = {
            "mean"   : round(df[s].mean(), 2),
            "std"    : round(df[s].std(), 2),
            "min"    : round(df[s].min(), 2),
            "max"    : round(df[s].max(), 2),
            "current": round(df[s].iloc[-1], 2),
        }
    return stats


# ─── 5. RECENT TREND (last 168h / 1 week) ───────────────────────────────────

def trend_data(df: pd.DataFrame) -> dict:
    tail = df.tail(168)
    return {
        "timestamps"  : [str(t) for t in tail["timestamp"]],
        "temperature" : [round(v, 2) for v in tail["temperature"]],
        "pressure"    : [round(v, 2) for v in tail["pressure"]],
        "vibration"   : [round(v, 4) for v in tail["vibration"]],
        "rotation"    : [round(v, 2) for v in tail["rotation"]],
        "current"     : [round(v, 2) for v in tail["current"]],
        "failure"     : tail["failure"].tolist(),
    }


# ─── 6. ALERT EVENTS ─────────────────────────────────────────────────────────

def build_alerts(df: pd.DataFrame, failure_windows: list) -> list:
    alerts = []
    for start, end in failure_windows[-8:]:
        ts = df.iloc[end - 1]["timestamp"]
        temp = df.iloc[end - 1]["temperature"]
        vib  = df.iloc[end - 1]["vibration"]
        sev  = "CRITICAL" if temp > 100 else "WARNING"
        alerts.append({
            "time"    : str(ts),
            "severity": sev,
            "message" : f"Failure event detected — Temp {temp:.1f}°C, Vib {vib:.3f} g",
            "sensor"  : "temperature" if temp > 100 else "vibration",
        })
    return alerts[::-1]   # newest first


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main():
    print("\n🔧 Predictive Maintenance ML Pipeline")
    print("=" * 50)

    print("\n[1/5] Generating sensor data…")
    df_raw, failure_windows = generate_sensor_data(3000)
    print(f"      {len(df_raw):,} samples | {df_raw['failure'].sum()} failure events ({df_raw['failure'].mean()*100:.1f}%)")

    print("\n[2/5] Engineering features…")
    df_feat = engineer_features(df_raw)
    print(f"      {df_feat.shape[1]} features created")

    print("\n[3/5] Training ML models…")
    model_results, best_model, X_test, y_test, best_proba, top_features = train_models(df_feat)

    print(f"\n[4/5] Best model: {best_model} (AUC {model_results[best_model]['roc_auc']:.3f})")

    print("\n[5/5] Packaging dashboard data…")
    stats  = sensor_stats(df_raw)
    trends = trend_data(df_raw)
    alerts = build_alerts(df_raw, failure_windows)

    # Failure probability over last 168h
    fail_prob_series = []
    tail_feat = df_feat.tail(168)
    feat_cols  = [c for c in df_feat.columns if c not in ("timestamp", "failure")]
    from sklearn.ensemble import RandomForestClassifier as RF
    rf_quick = RF(n_estimators=60, max_depth=10, random_state=42, class_weight="balanced")
    X_all = df_feat[feat_cols].values
    y_all = df_feat["failure"].values
    rf_quick.fit(X_all[:-168], y_all[:-168])
    probs = rf_quick.predict_proba(tail_feat[feat_cols].values)[:, 1]
    fail_prob_series = [round(float(p), 4) for p in probs]

    payload = {
        "generated_at"  : str(datetime.now()),
        "total_samples" : len(df_raw),
        "failure_rate"  : round(df_raw["failure"].mean() * 100, 2),
        "best_model"    : best_model,
        "models"        : model_results,
        "sensor_stats"  : stats,
        "trends"        : trends,
        "alerts"        : alerts,
        "top_features"  : top_features,
        "fail_prob_series": fail_prob_series,
    }

    with open("/home/claude/dashboard_data.json", "w") as f:
        json.dump(payload, f, indent=2, default=str)

    print("\n✅ Pipeline complete — dashboard_data.json written.")
    print(f"   Alerts logged : {len(alerts)}")
    print(f"   Top feature   : {top_features[0][0]} ({top_features[0][1]:.4f})")
    return payload


if __name__ == "__main__":
    main()
