from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title = "Seoul Bike Demand Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


model = joblib.load("model.pkl")

class BikeInput(BaseModel):
    Hour: int
    Temperature: float
    Humidity: float
    Wind_speed: float
    Visibility: int
    Dew_point_temperature: float
    Solar_Radiation: float
    Rainfall: int
    Seasons: str
    Holiday: str
    Functioning_Day: str


@app.post("/predict")
def predict(data: BikeInput):

    input_df = pd.DataFrame([{
        "Hour" : data.Hour, 
        "Temperature": data.Temperature,
        "Humidity": data.Humidity,
        "Wind speed": data.Wind_speed,
        "Visibility": data.Visibility,
        "Dew point temperature": data.Dew_point_temperature,
        "Solar Radiation": data.Solar_Radiation,
        "Rainfall": data.Rainfall,
        "Seasons": data.Seasons,
        "Holiday": data.Holiday,
        "Functioning Day": data.Functioning_Day
    }])

    prediction = model.predict(input_df)[0]

    return {
        "Predicted_Rented_bike_Count" : int(prediction)
    }

@app.get("/health")
def health_check():
    return {"status": "API is running"}
