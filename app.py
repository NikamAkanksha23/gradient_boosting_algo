import os
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

with open(Path(__file__).with_name("gradientboosting.pkl"), "rb") as f:
    model = pickle.load(f)

# Category codes are ASSUMED (alphabetical LabelEncoder order).
# Change them if your training notebook encoded these differently.
YES_NO = [("No", 0), ("Yes", 1)]
SELECTS = {
    "Gender": [("Female", 0), ("Male", 1)],
    "ParentalSupport": [("High", 0), ("Low", 1), ("Medium", 2)],
    "Online Classes Taken": YES_NO,
}

# column: (label, min, max, default)
NUMBERS = {
    "Name": ("Name code (encoded number)", 0, 1000, 1),
    "AttendanceRate": ("Attendance rate", 0, 100, 85),
    "StudyHoursPerWeek": ("Study hours per week", 0, 60, 15),
    "PreviousGrade": ("Previous grade", 0, 100, 75),
    "ExtracurricularActivities": ("Extracurricular activities", 0, 3, 1),
    "Study Hours": ("Study hours", 0, 24, 3),
    "Attendance (%)": ("Attendance (%)", 0, 100, 85),
}

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Student grade predictor</title>
<style>
 *{box-sizing:border-box}
 body{margin:0;padding:24px;background:#1f4d3a;color:#17241e;font:16px/1.5 Verdana,sans-serif}
 main{max-width:720px;margin:auto;background:#fff;border-radius:6px;padding:28px;
      border-top:14px solid #e8b931}
 h1{margin:0 0 4px;font:700 2rem Georgia,serif}
 form{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:16px;margin-top:20px}
 label{display:block;font-size:.85rem}
 input,select{display:block;width:100%;margin-top:4px;padding:10px;font:inherit;
      border:1px solid #9aaca2;border-radius:4px;background:#fff}
 input:focus,select:focus,button:focus{outline:3px solid #e8b931}
 button{grid-column:1/-1;padding:14px;border:0;border-radius:4px;background:#1f4d3a;
      color:#fff;font:700 1rem Verdana,sans-serif;cursor:pointer}
 .result{margin-top:20px;padding:16px;background:#fdf3d0;border-radius:4px}
 .result strong{display:block;font:700 3rem Georgia,serif}
 .error{margin-top:20px;color:#a3231f}
</style>
</head>
<body>
<main>
  <h1>Student grade predictor</h1>
  <p>Enter a student's details to predict their grade.</p>
  <form method="post">
    {% for col in columns %}
      {% if col in selects %}
        <label>{{ col }}
          <select name="{{ col }}">
            {% for text, code in selects[col] %}
              <option value="{{ code }}" {% if values.get(col) == code|string %}selected{% endif %}>{{ text }}</option>
            {% endfor %}
          </select>
        </label>
      {% else %}
        {% set label, low, high, default = numbers[col] %}
        <label>{{ label }}
          <input type="number" step="any" name="{{ col }}" min="{{ low }}" max="{{ high }}"
                 value="{{ values.get(col, default) }}" required>
        </label>
      {% endif %}
    {% endfor %}
    <button>Predict grade</button>
  </form>
  {% if result is not none %}
    <div class="result">Predicted grade<strong>{{ result }}</strong>
      Model probability: {{ confidence }}%</div>
  {% endif %}
  {% if error %}<p class="error">{{ error }}</p>{% endif %}
</main>
</body>
</html>"""


@app.route("/", methods=["GET", "POST"])
def home():
    result = confidence = error = None
    columns = list(model.feature_names_in_)
    if request.method == "POST":
        try:
            row = pd.DataFrame(
                [[float(request.form[c]) for c in columns]], columns=columns
            )
            probabilities = model.predict_proba(row)[0]
            best = probabilities.argmax()
            result = int(model.classes_[best])
            confidence = round(float(probabilities[best]) * 100, 1)
        except (KeyError, ValueError):
            error = "Please fill in every field with a valid number."
    return render_template_string(
        PAGE, columns=columns, selects=SELECTS, numbers=NUMBERS,
        values=request.form, result=result, confidence=confidence, error=error,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
