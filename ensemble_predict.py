
import pickle
from tensorflow.keras.models import load_model
import numpy as np

def ensemble_predict(xgb_model, lstm_model, last_sequence):
    xgb_pred = xgb_model.predict([last_sequence[-1][:6]])[0]

    lstm_pred = lstm_model.predict(np.array([last_sequence]))[0][0]

    return 0.6 * xgb_pred + 0.4 * lstm_pred
