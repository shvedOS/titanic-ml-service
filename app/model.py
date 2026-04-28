import joblib
import pandas as pd

model = joblib.load("model/model.pkl")

def predict(passenger):
    df = pd.DataFrame([passenger.dict()])
    prediction = model.predict(df)[0]
    return int(prediction)