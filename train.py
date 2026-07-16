import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import joblib
import mlflow
import mlflow.sklearn

# 1. Set the MLflow Experiment Name
mlflow.set_experiment("Bank_Marketing_Model_Training")

def train_model():
    # Start the MLflow tracking run
    with mlflow.start_run():
        print("Loading validated data...")
        df = pd.read_csv("data/raw/valid/bank-additional.csv")
        
        print("Preprocessing data...")
        # Encode categorical variables to match the integer inputs your API expects
        le = LabelEncoder()
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            df[col] = le.fit_transform(df[col])
            
        # Split into features (X) and target (y)
        X = df.drop('y', axis=1)
        y = df['y']
        
        # Create the train and test sets! (This fixes the NameError)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        print("Training Random Forest...")
        # Set parameters
        n_estimators = 100
        max_depth = 10
        
        # Log parameters to MLflow
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)

        # Train model
        model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
        model.fit(X_train, y_train)

        # Evaluate model
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        
        # Log metrics and the model itself to MLflow
        mlflow.log_metric("accuracy", accuracy)
        mlflow.sklearn.log_model(model, "random_forest_model")

        # Save the local .pkl file
        joblib.dump(model, 'model.pkl')
        print(f"✅ Training Complete! Accuracy: {accuracy:.4f}")

if __name__ == "__main__":
    train_model()