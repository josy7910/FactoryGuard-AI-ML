import os
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

# -------------------------------
# Paths
# -------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data/processed/cleaned_data.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"

# -------------------------------
# Main Training Function
# -------------------------------
def main():
    print(f"Loading data from: {DATA_PATH}")

    # Load Data
    df = pd.read_csv(DATA_PATH)
    if df.empty:
        raise ValueError(f"CSV is empty: {DATA_PATH}")

    print("\nColumns found:", df.columns.tolist())

    # Drop non-feature columns
    drop_cols = ['UDI', 'Product ID', 'Type',
                 'TWF', 'HDF', 'PWF', 'OSF', 'RNF']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # Rename columns to clean names
    df = df.rename(columns={
        'Air temperature [K]': 'air_temperature',
        'Process temperature [K]': 'process_temperature',
        'Rotational speed [rpm]': 'rotational_speed',
        'Torque [Nm]': 'torque',
        'Tool wear [min]': 'tool_wear',
        'Machine failure': 'failure'
    })

    print("\nPreparing features...")
    X = df.drop("failure", axis=1)
    y = df["failure"]

    print("\nClass Distribution:")
    print(y.value_counts())

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train Random Forest
    print("\nTraining Random Forest model...")
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight='balanced',
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    # Save model
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, REPORTS_DIR / "random_forest_model.pkl")
    print("Model saved!")

    # Evaluation
    y_pred = model.predict(X_test)
    print("\nAccuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Confusion Matrix
    disp = ConfusionMatrixDisplay(
        confusion_matrix=confusion_matrix(y_test, y_pred),
        display_labels=['No Failure', 'Failure']
    )
    disp.plot(cmap='Blues')
    plt.title("FactoryGuard-AI - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close()
    print("Confusion matrix saved!")

    # SHAP Explainability
    print("\nGenerating SHAP explanations...")
    sample_size = min(500, len(X_test))
    X_sample = X_test.sample(n=sample_size, random_state=42)

    explainer = shap.Explainer(model, X_sample)
    shap_values_sample = explainer(X_sample, check_additivity=False)

    # SHAP Summary Plot
    plt.figure()
    shap.summary_plot(
        shap_values_sample.values[:, :, 1],
        X_sample,
        show=False
    )
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "shap_summary_plot.png", dpi=150)
    plt.close()
    print("SHAP summary plot saved!")

    # Feature Importance
    feature_importance = pd.DataFrame({
        "feature": X.columns,
        "importance": model.feature_importances_
    }).sort_values(by="importance", ascending=False)
    feature_importance.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)
    print("Feature importance saved!")

    # Local SHAP explanation
    probs = model.predict_proba(X_test)[:, 1]
    highest_risk_index = probs.argmax()
    single_sample = X_test.iloc[[highest_risk_index]]
    single_shap = explainer(single_sample, check_additivity=False)

    plt.figure()
    shap.plots.waterfall(single_shap[0, :, 1], show=False)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "shap_local_explanation.png", dpi=150)
    plt.close()
    print("Local SHAP explanation saved!")

    print("\nAll outputs saved inside reports folder ✅")

if __name__ == "__main__":
    main()