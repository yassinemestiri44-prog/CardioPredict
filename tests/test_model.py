
import joblib
import pandas as pd
from pathlib import Path


def test_model_prediction():

    # Load the trained model
    model_path = Path("models/cardio_model.pkl")
    model = joblib.load(model_path)

    # Create a sample patient
    patient = pd.DataFrame([{
        "age": 50,
        "sex": 1,
        "cp": 2,
        "trestbps": 130,
        "chol": 230,
        "fbs": 0,
        "restecg": 1,
        "thalach": 150,
        "exang": 0,
        "oldpeak": 1.0,
        "slope": 2,
        "ca": 1,
        "thal": 3
    }])

    # Make a prediction
    prediction = model.predict(patient)

    # Check the result
    assert len(prediction) == 1
    assert prediction[0] in [0, 1]

def test_model_probabilities():

    # Load the trained model
    model_path = Path("models/cardio_model.pkl")
    model = joblib.load(model_path)

    # Create a sample patient
    patient = pd.DataFrame([{
        "age": 50,
        "sex": 1,
        "cp": 2,
        "trestbps": 130,
        "chol": 230,
        "fbs": 0,
        "restecg": 1,
        "thalach": 150,
        "exang": 0,
        "oldpeak": 1.0,
        "slope": 2,
        "ca": 1,
        "thal": 3
    }])

    # Get prediction probabilities
    probabilities = model.predict_proba(patient)

    # Check probabilities
    assert probabilities.shape == (1, 2)
    assert abs(probabilities.sum() - 1.0) < 1e-6
    assert all(0 <= p <= 1 for p in probabilities[0])

def test_model_invalid_input():

    model_path = Path("models/cardio_model.pkl")
    model = joblib.load(model_path)

    # Patient with a missing feature
    patient = pd.DataFrame([{
        "age": 50,
        "sex": 1,
        "cp": 2,
        "trestbps": 130,
        "chol": 230,
        "fbs": 0,
        "restecg": 1,
        "thalach": 150,
        "exang": 0,
        "oldpeak": 1.0,
        "slope": 2,
        "ca": 1
    }])

    # The model should reject incomplete data
    try:
        model.predict(patient)
        assert False, "The model should reject missing features"
    except ValueError:
        pass

