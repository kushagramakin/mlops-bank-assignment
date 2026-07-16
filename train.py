import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import mlflow
import joblib

def run_training_pipeline():
    # 1. Load Data
    print("Loading data...")
    df = pd.read_csv('data/raw/bank-additional.csv')

    # 2. Data Preprocessing
    print("Preprocessing data...")
    # Machine learning models need numbers, not text. 
    # We will encode categorical columns (like 'job', 'marital', 'education') into numbers.
    label_encoders = {}
    for column in df.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        df[column] = le.fit_transform(df[column])
        label_encoders[column] = le

    # Separate our features (X) and our target (y)
    X = df.drop('y', axis=1)
    y = df['y']

    # Split the data: 80% for training, 20% for testing
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Train Model & Track with MLflow
    print("Training model and logging to MLflow...")
    mlflow.set_experiment("Bank_Marketing_Prediction")

    with mlflow.start_run():
        # Initialize and train the classifier
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        # Make predictions and evaluate
        predictions = model.predict(X_test)
        acc = accuracy_score(y_test, predictions)

        # Log our metrics to MLflow
        mlflow.log_metric("accuracy", acc)
        mlflow.log_param("n_estimators", 100)
        mlflow.sklearn.log_model(model, "random_forest_model")

        print(f"Model trained successfully! Accuracy: {acc:.4f}")

        # 4. Save the model locally for Docker/AWS deployment
        joblib.dump(model, 'model.pkl')
        print("Model saved as 'model.pkl' in your project folder.")

if __name__ == "__main__":
    run_training_pipeline()