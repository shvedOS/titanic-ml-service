import joblib
import pandas as pd


def load_model():
    model = joblib.load("../model/model.pkl")
    return model


def predict(model, data: dict):
    df = pd.DataFrame([data])
    prediction = model.predict(df)
    return prediction[0]


if __name__ == "__main__":
    model = load_model()

    sample = \
        {
            "Age": 90,
            "Fare": 120,
            "SibSp": 1,
            "Parch": 0,
            "Sex": "female",
            "Embarked": "C",
            "Pclass": 3
        }

    result = predict(model, sample)
    print("Prediction:", result)
