from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
model = joblib.load("model/breast_cancer_model.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    features = [float(x) for x in request.form.values()]
    final_features = np.array(features).reshape(1, -1)
    
    prediction = model.predict(final_features)[0]
    result = "Benign" if prediction == 1 else "Malignant"
    
    return render_template('index.html', prediction_text=f'Tumor Prediction: {result}')

if __name__ == "__main__":
    app.run(debug=True)
