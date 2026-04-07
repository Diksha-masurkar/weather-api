import numpy as np
from sklearn.tree import DecisionTreeClassifier

class WeatherModel:
    def __init__(self):
        self.model = None

    def load(self):
        # Training data: [temperature, humidity, wind_speed]
        X = [
            [30, 40, 10],
            [25, 80, 5],
            [20, 90, 15],
            [35, 30, 5],
            [28, 70, 7],
            [22, 85, 12],
            [32, 35, 8],
            [27, 60, 9]
        ]

        # Labels
        y = [
            "Sunny",
            "Rainy",
            "Rainy",
            "Sunny",
            "Cloudy",
            "Rainy",
            "Sunny",
            "Cloudy"
        ]

        self.model = DecisionTreeClassifier()
        self.model.fit(X, y)

    def predict(self, features):
        X = np.array(features).reshape(1, -1)
        prediction = self.model.predict(X)[0]
        return prediction

weather_model = WeatherModel()