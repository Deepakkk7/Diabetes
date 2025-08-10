from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle

app = Flask(__name__)
CORS(app) # Enable CORS for cross-origin requests

# Load models
with open('naive_bayes_model.pkl', 'rb') as file:
    naive_bayes_model = pickle.load(file)

with open('perceptron_model.pkl', 'rb') as file:
    perceptron_model = pickle.load(file)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    model_type = data.get("model_type")
    blood_sugar = float(data.get("blood_sugar_level"))
    insulin = float(data.get("insulin_level"))
    bmi = float(data.get("bmi"))
    age = float(data.get("age"))

    if model_type == "naive_bayes":
        model = naive_bayes_model
    elif model_type == "perceptron":
        model = perceptron_model
    else:
        return jsonify({"error": "Invalid model_type. Choose 'naive_bayes' or 'perceptron'"}), 400

    # Make diabetes_prediction
    try:
        # Adjusted input order: Blood_sugar, Insulin, BMI, Age
        diabetes_prediction = model.predict([[blood_sugar, insulin, bmi, age]])
        
        # Convert diabetes_prediction to a standard Python int
        predicted_type = int(diabetes_prediction[0])

        response = {
            "model_used": model_type,
            "predicted_diabetes_type": predicted_type
        }
        return jsonify(response)
    except Exception as e:
        print("Error:", e)
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
