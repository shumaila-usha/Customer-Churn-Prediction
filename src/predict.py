import joblib
import numpy as np


def load_model():
    """
    Load the trained model and scaler.
    """

    model = joblib.load("model/model.pkl")
    scaler = joblib.load("model/scaler.pkl")

    return model, scaler


def predict_churn(input_data):
    """
    Predict customer churn.

    Parameters:
        input_data (list): Customer feature values.

    Returns:
        Prediction (0 = No Churn, 1 = Churn)
    """

    model, scaler = load_model()

    input_array = np.array(input_data).reshape(1, -1)

    input_scaled = scaler.transform(input_array)

    prediction = model.predict(input_scaled)

    return prediction[0]