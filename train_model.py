import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# Start MLflow Experiment
mlflow.set_experiment("Weather-Prediction")

# Sample data (or use your dataset)
data = pd.DataFrame({
    "humidity": [70, 65, 80, 75],
    "wind": [10, 12, 8, 9],
    "pressure": [1012, 1010, 1015, 1013],
    "temp": [30, 32, 28, 29]
})

X = data[['humidity', 'wind', 'pressure']]
y = data['temp']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

with mlflow.start_run():

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)

    # Log details
    mlflow.log_param("model", "LinearRegression")
    mlflow.log_metric("mse", mse)

    # Save model
    mlflow.sklearn.log_model(model, "weather_model")

    print("MSE:", mse)