from fastapi import FastAPI
from app.schemas import Passenger
from app.model import predict

app = FastAPI()

@app.post("/predict")
def get_prediction(passenger: Passenger):
    result = predict(passenger)
    return {"prediction": result}