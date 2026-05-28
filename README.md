# 🏭 FactoryGuard-AI
### CNC Machine Predictive Maintenance Engine

---

## 📌 Project Overview

FactoryGuard-AI is an industrial predictive maintenance system designed to anticipate CNC machine failures using real sensor analytics and machine learning.

The system analyzes multi-sensor telemetry (temperature, rotational speed, torque, tool wear) to detect degradation patterns and predict failures **before catastrophic breakdown** — enabling scheduled maintenance and minimizing unplanned downtime.

---

## 🎯 Objectives

- Predict machine failure in advance using real industrial sensor data
- Handle extreme class imbalance (96.6% healthy vs 3.4% failure)
- Engineer meaningful features from raw sensor readings
- Provide explainable AI insights using SHAP
- Deploy a live monitoring dashboard for real-time decisions

---

## 🏗️ Dataset

This project uses the **AI4I 2020 Predictive Maintenance Dataset** from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset).

| Property | Value |
|---|---|
| Total Records | 10,000 |
| Features | 5 sensor features |
| Target | Machine failure (binary) |
| Failure Rate | 3.4% (339 failures) |
| Missing Values | 0 |
| Source | UCI ML Repository |

**Sensor Features:**
- `air_temperature` — Ambient air temperature (K)
- `process_temperature` — Machine process temperature (K)
- `rotational_speed` — Spindle rotational speed (RPM)
- `torque` — Applied torque (Nm)
- `tool_wear` — Cumulative tool wear time (min)

---

## 🤖 Model Performance

| Metric | Value |
|---|---|
| Algorithm | Random Forest Classifier |
| Accuracy | **98.3%** |
| Precision (Failure) | 89% |
| Recall (Failure) | 57% |
| Training Samples | 8,000 |
| Test Samples | 2,000 |

---

## 🔍 Key Insights from SHAP Analysis

- **Torque** is the strongest failure predictor (+0.61 SHAP impact)
- **Rotational Speed** is the second most important feature (+0.29)
- High torque combined with high rotational speed → highest failure risk
- Model achieves **95.5% failure probability** on highest-risk samples

---

## 🔧 Pipeline

```
Raw Sensor Data
      ↓
Data Preprocessing & Cleaning
      ↓
Feature Engineering
      ↓
Random Forest Classifier
      ↓
SHAP Explainability
      ↓
Streamlit Live Dashboard
```

---

## 📊 Results & Visualizations

### Confusion Matrix
- **1927** correct No-Failure predictions
- **39** correct Failure predictions
- Only **5** false alarms out of 2000 test samples

### SHAP Summary Plot
Shows torque and rotational speed as dominant failure drivers across all test samples.

### SHAP Waterfall Plot
Local explanation for highest-risk machine sample — failure probability of 95.5%.

---

## 🖥️ Streamlit Dashboard

Live machine-health monitoring dashboard with:
- Real-time sensor input sliders
- Instant failure risk prediction
- Live machine status indicators
- Thermal, mechanical and electrical monitoring

---

## 📁 Project Structure

```
FactoryGuard-AI/
│
├── data/
│   ├── raw/
│   └── processed/
│       └── cleaned_data.csv
│
├── src/
│   └── models/
│       └── train_model.py
│
├── reports/
│   ├── confusion_matrix.png
│   ├── shap_summary_plot.png
│   ├── shap_local_explanation.png
│   └── random_forest_model.pkl
│
├── app.py
├── requirements.txt
└── README.md
```

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Language | Python |
| ML Model | Random Forest (Scikit-learn) |
| Explainability | SHAP |
| Dashboard | Streamlit |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib |
| Version Control | Git/GitHub |

---

## 🏆 Achievements

- 98.3% accuracy on 10,000 real industrial sensor readings
- Explainable AI with SHAP — identifies torque and rotational speed as top failure drivers
- Production-ready Streamlit dashboard for live monitoring
- Handles 96.6% class imbalance effectively

---

## 👩‍💻 Author

**Josy Mol J**  
B.Tech CSE (Data Science) — Garden City University, Bengaluru  
📧 joshyjosymol@gmail.com  
🔗 [LinkedIn](https://linkedin.com/in/josymoljoshy) | [GitHub](https://github.com/josy7910)