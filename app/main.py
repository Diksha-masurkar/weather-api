from fastapi import FastAPI
from pydantic import BaseModel
from app.model import weather_model

app = FastAPI(title="Weather Prediction API")

class WeatherInput(BaseModel):
    temperature: float
    humidity: float
    wind_speed: float

@app.on_event("startup")
def load_model():
    weather_model.load()

@app.get("/")
def home():
    return {"message": "Weather Prediction API is running"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
def predict(data: WeatherInput):
    features = [data.temperature, data.humidity, data.wind_speed]
    result = weather_model.predict(features)

    return {
        "temperature": data.temperature,
        "humidity": data.humidity,
        "wind_speed": data.wind_speed,
        "prediction": result
    }