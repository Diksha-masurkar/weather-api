from pydantic import BaseModel

class WeatherInput(BaseModel):
    temperature: float
    humidity: float
    wind_speed: float
    pressure: float