from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

app = Flask(__name__)

data = pd.read_csv("gld_price_data.csv", sep='\t')

print("Columns in dataset:", data.columns)

FEATURE_COLUMNS = ["SPX", "USO", "SLV", "EUR/USD"] 
TARGET_COLUMN = "GLD"

X = data[FEATURE_COLUMNS]
y = data[TARGET_COLUMN]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST":
        try:
            spx = float(request.form["spx"])
            uso = float(request.form["uso"])
            slv = float(request.form["slv"])
            eurusd = float(request.form["eurusd"])

            input_data = pd.DataFrame(
                [[spx, uso, slv, eurusd]],
                columns=FEATURE_COLUMNS
            )
            prediction = round(model.predict(input_data)[0], 2)
        except Exception as e:
            prediction = f"Error: {str(e)}"

    return render_template("index.html", prediction=prediction)


if __name__ == "__main__":
    app.run(debug=True)