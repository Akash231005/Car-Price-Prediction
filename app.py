"""
app.py
------
Minimal Flask web app that serves the trained Random Forest model and
predicts a used car's selling price from a simple HTML form.

Run:
    pip install -r requirements.txt
    python app.py

Then open http://127.0.0.1:5000 in your browser.
"""

import os
import sys

from flask import Flask, render_template_string, request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from predict import predict_car_price, load_artifacts  # noqa: E402

app = Flask(__name__)

# Load the model once at startup, not on every request
MODEL, FEATURE_COLUMNS = load_artifacts()

FUEL_TYPES = ["Petrol", "Diesel", "CNG", "LPG", "Electric"]
SELLER_TYPES = ["Individual", "Dealer", "Trustmark Dealer"]
TRANSMISSION_TYPES = ["Manual", "Automatic"]

PAGE_TEMPLATE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>CarDekho Used Car Price Predictor</title>
  <style>
    body { font-family: Arial, sans-serif; max-width: 640px; margin: 40px auto; padding: 0 20px; }
    h1 { font-size: 1.5rem; }
    label { display: block; margin-top: 14px; font-weight: bold; }
    input, select { width: 100%; padding: 8px; margin-top: 4px; box-sizing: border-box; }
    button { margin-top: 20px; padding: 10px 20px; background: #2563eb; color: white;
              border: none; border-radius: 4px; cursor: pointer; font-size: 1rem; }
    button:hover { background: #1d4ed8; }
    .result { margin-top: 24px; padding: 16px; background: #f0fdf4; border: 1px solid #16a34a;
               border-radius: 6px; font-size: 1.2rem; }
  </style>
</head>
<body>
  <h1>🚗 CarDekho Used Car Price Predictor</h1>
  <form method="post">
    <label>Vehicle Age (years)</label>
    <input type="number" name="vehicle_age" value="{{ form.vehicle_age }}" required>

    <label>KM Driven</label>
    <input type="number" name="km_driven" value="{{ form.km_driven }}" required>

    <label>Seller Type</label>
    <select name="seller_type">
      {% for s in seller_types %}
        <option value="{{ s }}" {{ 'selected' if s == form.seller_type else '' }}>{{ s }}</option>
      {% endfor %}
    </select>

    <label>Fuel Type</label>
    <select name="fuel_type">
      {% for f in fuel_types %}
        <option value="{{ f }}" {{ 'selected' if f == form.fuel_type else '' }}>{{ f }}</option>
      {% endfor %}
    </select>

    <label>Transmission Type</label>
    <select name="transmission_type">
      {% for t in transmission_types %}
        <option value="{{ t }}" {{ 'selected' if t == form.transmission_type else '' }}>{{ t }}</option>
      {% endfor %}
    </select>

    <label>Mileage (kmpl)</label>
    <input type="number" step="0.1" name="mileage" value="{{ form.mileage }}" required>

    <label>Engine (cc)</label>
    <input type="number" name="engine" value="{{ form.engine }}" required>

    <label>Max Power (bhp)</label>
    <input type="number" step="0.1" name="max_power" value="{{ form.max_power }}" required>

    <label>Seats</label>
    <input type="number" name="seats" value="{{ form.seats }}" required>

    <button type="submit">Predict Price</button>
  </form>

  {% if prediction is not none %}
  <div class="result">
    Predicted Selling Price: <strong>Rs.{{ "{:,.0f}".format(prediction) }}</strong>
  </div>
  {% endif %}
</body>
</html>
"""

DEFAULT_FORM = {
    "vehicle_age": 5, "km_driven": 50000, "seller_type": "Individual",
    "fuel_type": "Petrol", "transmission_type": "Manual",
    "mileage": 18.0, "engine": 1200, "max_power": 85.0, "seats": 5,
}


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    form = DEFAULT_FORM.copy()

    if request.method == "POST":
        form["vehicle_age"] = int(request.form["vehicle_age"])
        form["km_driven"] = int(request.form["km_driven"])
        form["seller_type"] = request.form["seller_type"]
        form["fuel_type"] = request.form["fuel_type"]
        form["transmission_type"] = request.form["transmission_type"]
        form["mileage"] = float(request.form["mileage"])
        form["engine"] = float(request.form["engine"])
        form["max_power"] = float(request.form["max_power"])
        form["seats"] = int(request.form["seats"])

        prediction = predict_car_price(
            vehicle_age=form["vehicle_age"],
            km_driven=form["km_driven"],
            seller_type=form["seller_type"],
            fuel_type=form["fuel_type"],
            transmission_type=form["transmission_type"],
            mileage=form["mileage"],
            engine=form["engine"],
            max_power=form["max_power"],
            seats=form["seats"],
            model=MODEL,
            feature_columns=FEATURE_COLUMNS,
        )

    return render_template_string(
        PAGE_TEMPLATE,
        form=form,
        prediction=prediction,
        fuel_types=FUEL_TYPES,
        seller_types=SELLER_TYPES,
        transmission_types=TRANSMISSION_TYPES,
    )


if __name__ == "__main__":
    app.run(debug=True)
