from flask import Flask, request, jsonify
import joblib
import pandas as pd

# Initialize the Flask application
app = Flask(__name__)

# Load our saved machine learning model
model = joblib.load('model.pkl')

# Create a basic health-check endpoint
@app.route('/', methods=['GET'])
def home():
    return "Bank Marketing Model API is running!"

# Create the prediction endpoint
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 1. Extract JSON data from the incoming request
        data = request.get_json()
        
        # 2. Convert the JSON data into a pandas DataFrame
        # We wrap it in a list so pandas knows it's a single row of data
        input_data = pd.DataFrame([data])
        
        # 3. Pass the data to the model for prediction
        prediction = model.predict(input_data)
        
        # 4. Return the prediction to the user as a JSON response
        # We convert the numpy array output to a standard Python integer
        result = int(prediction[0])
        return jsonify({'subscription_prediction': result})
    
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    # Run the app on all available network interfaces on port 5000
    app.run(host='0.0.0.0', port=5000)