from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load trained model, encoder, and dataset
model = joblib.load("color_model.pkl")
le = joblib.load("label_encoder.pkl")
df = pd.read_csv("color_names.csv")

@app.route("/", methods=["GET", "POST"])
def index():
    color_name = None
    rgb_preview = None
    matched_data = None

    if request.method == "POST":
        try:
            R = int(request.form["R"])
            G = int(request.form["G"])
            B = int(request.form["B"])

            # Ensure valid range
            R, G, B = max(0, min(R, 255)), max(0, min(G, 255)), max(0, min(B, 255))

            # Prediction
            input_data = np.array([[R, G, B]])
            prediction = model.predict(input_data)
            color_name = le.inverse_transform(prediction)[0]
            rgb_preview = f"rgb({R},{G},{B})"

            # Find exact row(s) from dataset
            matched_data = df[(df['R'] == R) & (df['G'] == G) & (df['B'] == B)]

            # If no exact match, find closest match (Euclidean distance)
            if matched_data.empty:
                df['distance'] = ((df['R'] - R) ** 2 + (df['G'] - G) ** 2 + (df['B'] - B) ** 2) ** 0.5
                matched_data = df.nsmallest(1, 'distance').drop(columns=['distance'])

            matched_data_html = matched_data.to_html(classes="data-table", index=False)

        except Exception as e:
            color_name = f"Error: {e}"
            matched_data_html = None
    else:
        matched_data_html = None

    return render_template(
        "index.html",
        color_name=color_name,
        rgb=rgb_preview,
        matched_table=matched_data_html
    )

if __name__ == "__main__":
    app.run(debug=True)
