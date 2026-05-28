import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ---------------------------------
# Load Dataset
# ---------------------------------
df = pd.read_csv("data/processed/cleaned_data.csv")

# ---------------------------------
# Rename Features Properly
# ---------------------------------
df = df.rename(columns={
    "feature_0": "Air Temperature",
    "feature_1": "Process Temperature",
    "feature_2": "Rotational Speed",
    "feature_3": "Torque",
    "feature_4": "Tool Wear",
    "feature_5": "Voltage",
    "feature_6": "Current",
    "feature_7": "Humidity",
    "feature_8": "Pressure",
    "feature_9": "Vibration"
})

# ---------------------------------
# Features + Target
# ---------------------------------
X = df.drop("failure", axis=1)
y = df["failure"]

# ---------------------------------
# Train Test Split
# ---------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ---------------------------------
# Train Model
# ---------------------------------
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# ---------------------------------
# Accuracy
# ---------------------------------
accuracy = accuracy_score(
    y_test,
    model.predict(X_test)
)

print(f"\nAccuracy: {accuracy:.2f}")

# ---------------------------------
# Save Model
# ---------------------------------
joblib.dump(model, "reports/factoryguard_model.pkl")

print("\nModel saved successfully.")