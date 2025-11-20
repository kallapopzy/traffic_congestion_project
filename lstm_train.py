
import numpy as np
import pickle
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

def make_sequences(df):
    df = df.dropna()
    feat = df[['vehicle_count','avg_speed','occupancy','hour_sin','hour_cos','dayofweek']].values
    y = df['target'].values

    X, Y = [], []
    seq_len = 12

    for i in range(len(feat) - seq_len - 1):
        X.append(feat[i:i+seq_len])
        Y.append(y[i+seq_len])

    return np.array(X), np.array(Y)

def train(df, out='models/lstm_model.h5'):
    X, Y = make_sequences(df)

    model = Sequential()
    model.add(LSTM(64, input_shape=(12,6)))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1))

    model.compile(optimizer='adam', loss='mse')
    model.fit(X,Y, epochs=10, batch_size=64, verbose=1)

    model.save(out)
    print(f"✔ LSTM model saved → {out}")

    return model
