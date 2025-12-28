import joblib
import numpy as np
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
model = joblib.load("model/fraud_model.pkl")
scaler = joblib.load("model/scaler.pkl")

def predict(transaction):
    transaction = np.array(transaction).reshape(1, -1)
    transaction[0, -2] = scaler.transform([[transaction[0, -2]]])[0][0]
    prob = model.predict_proba(transaction)[0][1]
    return prob

# Example
print(predict([0]*30))