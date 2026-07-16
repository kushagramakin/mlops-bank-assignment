from flask import Flask, request, render_template_string, send_file
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
import io
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

app = Flask(__name__)

# --- PROMETHEUS METRICS SETUP ---
REQUEST_COUNT = Counter('app_request_count', 'Total number of requests')
BATCH_PROCESSING_TIME = Histogram('app_batch_processing_seconds', 'Time spent processing batch requests')

# Load the trained model
model = joblib.load('model.pkl')

HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>Bank Marketing Batch Predictor</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; background-color: #f4f4f9; }
        .container { background: white; padding: 30px; border-radius: 8px; box-shadow: 0px 0px 10px rgba(0,0,0,0.1); max-width: 500px; }
        h2 { color: #333; }
        input[type="file"] { margin: 20px 0; }
        button { background-color: #007bff; color: white; border: none; padding: 10px 20px; cursor: pointer; border-radius: 4px; }
        button:hover { background-color: #0056b3; }
    </style>
</head>
<body>
    <div class="container">
        <h2>🏦 Bank Marketing: Batch Prediction</h2>
        <p>Upload a CSV file of customer data to instantly generate term deposit predictions.</p>
        <form action="/predict_batch" method="post" enctype="multipart/form-data">
            <input type="file" name="file" accept=".csv" required>
            <br>
            <button type="submit">Upload & Run Batch</button>
        </form>
    </div>
</body>
</html>
"""

# --- NEW ROUTE: Expose metrics for Prometheus to scrape ---
@app.route('/metrics')
def metrics():
    return generate_latest(), 200, {'Content-Type': CONTENT_TYPE_LATEST}

@app.route('/')
def home():
    REQUEST_COUNT.inc() # Increment the counter every time someone visits the home page
    return render_template_string(HTML_PAGE)

@app.route('/predict_batch', methods=['POST'])
@BATCH_PROCESSING_TIME.time() # Track exactly how long the processing takes
def predict_batch():
    REQUEST_COUNT.inc() # Increment the counter for processing requests
    
    file = request.files['file']
    if not file:
        return "No file uploaded", 400
    
    # Read the uploaded CSV
    df = pd.read_csv(file)
    process_df = df.copy()
    
    # Drop the target column if it exists
    if 'y' in process_df.columns:
        process_df = process_df.drop('y', axis=1)
        
    # Encode categorical variables
    le = LabelEncoder()
    categorical_cols = process_df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        process_df[col] = le.fit_transform(process_df[col].astype(str))
        
    # Generate predictions
    predictions = model.predict(process_df)
    
    # Append predictions to the original dataframe
    df['Prediction (0=No, 1=Yes)'] = predictions
    
    # Convert dataframe back to a CSV in memory
    output = io.BytesIO()
    df.to_csv(output, index=False)
    output.seek(0)
    
    # Send the file back to the user
    return send_file(
        output, 
        mimetype='text/csv', 
        as_attachment=True, 
        download_name='batch_predictions_results.csv'
    )

if __name__ == '__main__':
    app.run(debug=False, port=5001)