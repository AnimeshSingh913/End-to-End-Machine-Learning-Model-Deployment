from flask import Flask, request, jsonify
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Load the trained model
model_path = 'model.pkl'
if os.path.exists(model_path):
    model = joblib.load(model_path)
else:
    model = None

# Expected features based on the dataset
EXPECTED_FEATURES = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
    'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
]

@app.route('/', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy'}), 200

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded on server.'}), 500

    data = request.get_json()
    if not data:
        return jsonify({'error': 'No JSON payload provided'}), 400

    # Validate missing fields
    missing_fields = [f for f in EXPECTED_FEATURES if f not in data]
    if missing_fields:
        return jsonify({'error': f'Missing fields: {", ".join(missing_fields)}'}), 400

    # Validate data types and create input dataframe
    try:
        input_dict = {f: float(data[f]) for f in EXPECTED_FEATURES}
        input_df = pd.DataFrame([input_dict])
    except ValueError:
        return jsonify({'error': 'Malformed data: all clinical parameters must be numeric.'}), 400

    # Predict
    try:
        prediction = model.predict(input_df)[0]
        result = "Heart Disease Detected" if prediction == 1 else "No Heart Disease Detected"
        return jsonify({'prediction': result}), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # No debug=True for production
    app.run(host='0.0.0.0', port=5000)
