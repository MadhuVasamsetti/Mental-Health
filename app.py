from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model and scaler
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")


@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form values
        age = int(request.form['age'])
        gender = int(request.form['gender'])
        family_history = int(request.form['family_history'])
        work_interfere = int(request.form['work_interfere'])

        # Convert to numpy array
        input_data = np.array([[age, gender, family_history, work_interfere]])

        # Scale input
        input_data = scaler.transform(input_data)

        # Make prediction
        prediction = model.predict(input_data)
        probability = model.predict_proba(input_data)[0][1] * 100

        # Convert output to readable format
        if prediction[0] == 1:
            result = "Needs Treatment"
        else:
            result = "No Treatment Needed"

        return render_template(
            "result.html",
            prediction=result,
            probability=round(probability, 2)
        )

    except Exception as e:
        return f"Error occurred: {e}"


if __name__ == "__main__":
    app.run(debug=True)