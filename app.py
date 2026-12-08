
import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

# Load trained model files
model = joblib.load("housing_model.pkl")
scaler = joblib.load("housing_scaler.pkl")
columns = joblib.load("housing_columns.pkl")

app = FastAPI()


# Input data
class HouseData(BaseModel):
    area: float
    bedrooms: int
    bathrooms: int
    stories: int
    mainroad: str
    guestroom: str
    basement: str
    hotwaterheating: str
    airconditioning: str
    parking: int
    prefarea: str
    furnishingstatus: str


# Website design
html = """
<!DOCTYPE html>
<html>
<head>
<title>House Price Prediction</title>

<meta name="viewport" content="width=device-width, initial-scale=1.0">

<style>
* {
    box-sizing: border-box;
}

body {
    margin: 0;
    padding: 25px 15px;
    font-family: Arial, sans-serif;
    background: #edf1f7;
    color: #222;
}

.container {
    max-width: 850px;
    margin: 20px auto;
    background: white;
    padding: 30px;
    border-radius: 15px;
    box-shadow: 0 5px 20px rgba(0,0,0,0.12);
}

h1 {
    text-align: center;
    color: #263746;
    margin-bottom: 30px;
}

.form-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 17px;
}

.field {
    display: flex;
    flex-direction: column;
}

label {
    margin-bottom: 7px;
    font-size: 14px;
    font-weight: 600;
}

input, select {
    width: 100%;
    padding: 12px;
    border: 1px solid #bbb;
    border-radius: 5px;
    font-size: 15px;
    background: white;
}

button {
    width: 100%;
    padding: 15px;
    margin-top: 25px;
    border: none;
    border-radius: 6px;
    background: #2167a5;
    color: white;
    font-size: 17px;
    font-weight: bold;
    cursor: pointer;
}

button:hover {
    background: #174e83;
}

#result {
    display: none;
    margin-top: 25px;
    padding: 22px;
    background: #e5f8ee;
    border-radius: 10px;
    text-align: center;
    color: #126b3a;
}

#price {
    font-size: 28px;
    font-weight: bold;
    margin-top: 10px;
}

#error {
    color: red;
    text-align: center;
    margin-top: 15px;
}

@media(max-width: 600px) {
    .form-grid {
        grid-template-columns: 1fr;
    }

    .container {
        padding: 20px;
    }

    h1 {
        font-size: 24px;
    }
}
</style>
</head>

<body>

<div class="container">

<h1>House Price Prediction</h1>

<form id="houseForm">

<div class="form-grid">

<div class="field">
<label>Area (square feet)</label>
<input type="number" name="area" required min="1">
</div>

<div class="field">
<label>Bedrooms</label>
<input type="number" name="bedrooms" required min="1">
</div>

<div class="field">
<label>Bathrooms</label>
<input type="number" name="bathrooms" required min="1">
</div>

<div class="field">
<label>Stories</label>
<input type="number" name="stories" required min="1">
</div>

<div class="field">
<label>Main Road</label>
<select name="mainroad">
<option value="yes">Yes</option>
<option value="no">No</option>
</select>
</div>

<div class="field">
<label>Guest Room</label>
<select name="guestroom">
<option value="yes">Yes</option>
<option value="no">No</option>
</select>
</div>

<div class="field">
<label>Basement</label>
<select name="basement">
<option value="yes">Yes</option>
<option value="no">No</option>
</select>
</div>

<div class="field">
<label>Hot Water Heating</label>
<select name="hotwaterheating">
<option value="yes">Yes</option>
<option value="no">No</option>
</select>
</div>

<div class="field">
<label>Air Conditioning</label>
<select name="airconditioning">
<option value="yes">Yes</option>
<option value="no">No</option>
</select>
</div>

<div class="field">
<label>Parking Spaces</label>
<input type="number" name="parking" required min="0">
</div>

<div class="field">
<label>Preferred Area</label>
<select name="prefarea">
<option value="yes">Yes</option>
<option value="no">No</option>
</select>
</div>

<div class="field">
<label>Furnishing Status</label>
<select name="furnishingstatus">
<option value="furnished">Furnished</option>
<option value="semi-furnished">Semi-Furnished</option>
<option value="unfurnished">Unfurnished</option>
</select>
</div>

</div>

<button type="submit" id="predictBtn">
Predict House Price
</button>

</form>

<div id="result">
<h2>Prediction Result</h2>
<p>Estimated House Price</p>
<div id="price"></div>
</div>

<div id="error"></div>

</div>

<script>

document.getElementById("houseForm").addEventListener("submit",
async function(event) {

    event.preventDefault();

    const form = event.target;
    const data = Object.fromEntries(new FormData(form).entries());

    data.area = Number(data.area);
    data.bedrooms = Number(data.bedrooms);
    data.bathrooms = Number(data.bathrooms);
    data.stories = Number(data.stories);
    data.parking = Number(data.parking);

    const button = document.getElementById("predictBtn");
    button.innerText = "Predicting...";
    button.disabled = true;

    document.getElementById("error").innerText = "";
    document.getElementById("result").style.display = "none";

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(data)
        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.detail || "Prediction failed");
        }

        document.getElementById("price").innerText =
            result.predicted_price.toLocaleString("en-IN");

        document.getElementById("result").style.display = "block";

    } catch(error) {
        document.getElementById("error").innerText = error.message;
    }

    button.innerText = "Predict House Price";
    button.disabled = false;

});

</script>

</body>
</html>
"""


# Display website
@app.get("/", response_class=HTMLResponse)
def home():
    return html


# Prediction API
@app.post("/predict")
def predict_price(data: HouseData):

    try:
        input_data = pd.DataFrame([data.model_dump()])

        # Convert categorical data into numerical columns
        input_data = pd.get_dummies(input_data)

        # Match training columns
        input_data = input_data.reindex(
            columns=columns,
            fill_value=0
        )

        # Scale input data
        input_scaled = scaler.transform(input_data)

        # Predict house price
        prediction = model.predict(input_scaled)[0]

        return {
            "predicted_price": round(float(prediction), 2)
        }

    except Exception as e:
        return {
            "detail": str(e)
        }
