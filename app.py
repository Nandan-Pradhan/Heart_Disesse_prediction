from flask import Flask, request, render_template
import pickle
import numpy as np

app = Flask(__name__)

# Load trained heart disease model
with open("np.pkl", "rb") as model_file:
    ml_model = pickle.load(model_file)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/process", methods=["POST"])
def process():
    try:
        features = [
            float(request.form["age"]),
            float(request.form["sex"]),
            float(request.form["cp"]),
            float(request.form["trestbps"]),
            float(request.form["chol"]),
            float(request.form["fbs"]),
            float(request.form["restecg"]),
            float(request.form["thalach"]),
            float(request.form["exang"]),
            float(request.form["oldpeak"]),
            float(request.form["slope"]),
            float(request.form["ca"]),
            float(request.form["thal"])
        ]

        input_data = np.array(features).reshape(1, -1)

        result = ml_model.predict(input_data)[0]

        if result == 1:
            prediction = "Heart Disease Detected"
        else:
            prediction = "No Heart Disease Detected"

        print("Prediction:", prediction)

        return render_template("myresult.html", prediction=prediction)

    except Exception as e:
        return f"Error occurred: {str(e)}"


if __name__ == "__main__":
    app.run(debug=True)
