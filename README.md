# Bank Marketing: MLOps Batch Prediction Pipeline
**Advanced Management Programme in Business Analytics (AMPBA) - Class of 2026**

## 📌 Project Overview
This repository contains an end-to-end Machine Learning Operations (MLOps) pipeline designed to predict customer term deposit subscriptions for a banking institution. It features a complete lifecycle including data versioning, experiment tracking, and a batch processing web interface.

## 🏗️ Architecture & Tooling
* **Data Version Control (DVC):** Used to track and manage the raw and validated `bank-additional.csv` datasets outside of Git.
* **Experiment Tracking (MLflow):** Implemented to log Random Forest model hyperparameters (`n_estimators`, `max_depth`), evaluation metrics (accuracy), and serialized model artifacts (`.pkl`).
* **Web Interface & Batch Processing (Flask):** A native Python web server allowing users to upload new customer data via CSV, preprocess it in memory, and instantly download a new CSV appended with model predictions.
* **Dependency Management:** Environment frozen via `requirements.txt` for exact reproducibility.

## 🚀 How to Run Locally

**1. Clone and Setup Environment**
```bash
git clone https://github.com/kushagramakin/mlops-bank-assignment
cd MLOps_Assignment
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt