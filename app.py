from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)
app.secret_key = 'anyrandomstring'

model = pickle.load(open('model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        # Debug print inside POST handler
        print("Form field names:", list(request.form.keys()))
        try:
            input_features = []
            for name in request.form.keys():
                value = request.form[name]
                try:
                    input_features.append(float(value))
                except ValueError:
                    return f"Non-numeric input found for '{name}': {value}", 400
            print("Feature array:", input_features)
            final_input = np.array(input_features).reshape(1, -1)
            prediction = model.predict(final_input)
            return render_template('predict.html', prediction=prediction[0])
        except Exception as e:
            return f"Prediction error: {str(e)}", 500
    else:
        return render_template('submit.html')

if __name__ == '__main__':
    app.run(debug=True, port=8000)
