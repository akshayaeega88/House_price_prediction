
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
house = pd.read_csv("Housing.csv")

# Clean column names
house.columns = house.columns.str.strip().str.lower()

# Remove duplicates
house = house.drop_duplicates()

# Remove missing values
house = house.dropna()

# Separate input and output
X = house.drop("price", axis=1)
y = house["price"]

# One-hot encoding
X = pd.get_dummies(X, drop_first=True)

# Save column names
columns = X.columns.tolist()

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2 Score:", r2_score(y_test, y_pred))

# Save model
joblib.dump(model, "housing_model.pkl")

# Save scaler
joblib.dump(scaler, "housing_scaler.pkl")

# Save columns
joblib.dump(columns, "housing_columns.pkl")

print("Model, scaler and columns saved successfully!")
