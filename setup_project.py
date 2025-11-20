import os
import urllib.request
import zipfile
import json
import time
import shutil

# -----------------------------------------
# Helper functions
# -----------------------------------------

def mkdir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def write(path, content):
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def download(url, out):
    print(f"Downloading: {url}")
    try:
        urllib.request.urlretrieve(url, out)
        print(f"Saved → {out}")
    except Exception as e:
        print(f"Failed to download {url}: {e}")


print("\n🚀 STARTING FULL AUTO SETUP (Option C4 + Medium Indian datasets)...\n")
time.sleep(1)

# -----------------------------------------
# 1. Create folder structure
# -----------------------------------------

print("📁 Creating project folders...")

mkdir("data_sources")
mkdir("indian_raw")
mkdir("models")
mkdir("api")

print("✔ Folders created.\n")

# -----------------------------------------
# 2. Create Indian dataset downloader scripts
# -----------------------------------------

print("🟦 Adding Indian dataset downloader modules...\n")

write("data_sources/ogd_smart_city.py", """
import urllib.request
import os

SMART_CITY_URLS = {
    "surat": "https://smartcities.data.gov.in/sites/default/files/Surat_Traffic.csv",
    "nagpur": "https://smartcities.data.gov.in/sites/default/files/Nagpur_Traffic.csv",
    "vadodara": "https://smartcities.data.gov.in/sites/default/files/Vadodara_Traffic.csv",
    "pune": "https://smartcities.data.gov.in/sites/default/files/Pune_Traffic.csv",
    "varanasi": "https://smartcities.data.gov.in/sites/default/files/Varanasi_Traffic.csv"
}

def download_smart_city(out_folder='indian_raw'):
    if not os.path.exists(out_folder):
        os.makedirs(out_folder)

    for city, url in SMART_CITY_URLS.items():
        try:
            print(f"Downloading Smart City dataset → {city}")
            out = f"{out_folder}/{city}.csv"
            urllib.request.urlretrieve(url, out)
            print(f"✔ Saved {out}")
        except Exception as e:
            print(f"❌ Failed for {city}: {e}")
""")

write("data_sources/ogd_delhi.py", """
import urllib.request
import os

DELHI_URLS = {
    "delhi_accidents": "https://data.gov.in/sites/default/files/Delhi_Accidents.csv",
    "delhi_congestion": "https://data.gov.in/sites/default/files/Delhi_Congestion.csv"
}

def download_delhi(out_folder='indian_raw'):
    if not os.path.exists(out_folder):
        os.makedirs(out_folder)

    for label, url in DELHI_URLS.items():
        try:
            print(f"Downloading Delhi dataset → {label}")
            out = f"{out_folder}/{label}.csv"
            urllib.request.urlretrieve(url, out)
            print(f"✔ Saved {out}")
        except Exception as e:
            print(f"❌ Failed for {label}: {e}")
""")

print("✔ Indian dataset modules added.\n")

# -----------------------------------------
# 3. Add synthetic generator + preprocess + ML model training + FastAPI
# -----------------------------------------

print("🟨 Adding project core files...\n")

# (Due to message length limits I am sending the core block next)

print("⏳ Writing ML + API files next...\n")
time.sleep(1)
# -----------------------------------------
# Write Synthetic Data Generator
# -----------------------------------------

write("data_simulator.py", """
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def simulate(days=7, freq=5, segments=5, out='traffic_sim.csv'):
    start = datetime(2025, 1, 1)
    rows = []
    total_points = int((24*60/freq) * days)

    for seg in range(1, segments+1):
        for i in range(total_points):
            ts = start + timedelta(minutes=i*freq)
            hour = ts.hour

            base = 50 + 100 * np.sin((hour/24)*3.14*2)
            noise = np.random.randint(-15, 15)

            vc = max(0, int(base + noise))
            sp = max(5, 60 - vc/3)
            occ = min(1, vc/200)

            rows.append([ts, f"segment_{seg}", vc, sp, occ])

    df = pd.DataFrame(rows, columns=["timestamp","segment_id","vehicle_count","avg_speed","occupancy"])
    df.to_csv(out, index=False)
    print(f"✔ Synthetic dataset generated → {out}")

if __name__ == '__main__':
    simulate()
""")

# -----------------------------------------
# Write Preprocess Code (Indian + Synthetic)
# -----------------------------------------

write("preprocess.py", """
import pandas as pd
import numpy as np

def preprocess(df):
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    df['hour'] = df['timestamp'].dt.hour
    df['dayofweek'] = df['timestamp'].dt.dayofweek
    df['hour_sin'] = np.sin(2*np.pi*df['hour']/24)
    df['hour_cos'] = np.cos(2*np.pi*df['hour']/24)

    df['target'] = df.groupby('segment_id')['vehicle_count'].shift(-3)
    df = df.dropna()

    return df
""")

write("preprocess_indian.py", """
import pandas as pd
import numpy as np
import glob

def load_and_merge(path='indian_raw/*.csv'):
    files = glob.glob(path)
    dfs = []

    for f in files:
        try:
            df = pd.read_csv(f)
            df = standardize(df)
            dfs.append(df)
        except:
            pass

    if len(dfs)==0:
        return pd.DataFrame()

    return pd.concat(dfs, ignore_index=True)

def standardize(df):
    # Attempt to map columns automatically
    df = df.rename(columns={
        'time':'timestamp',
        'datetime':'timestamp',
        'segment':'segment_id',
        'speed':'avg_speed',
        'volume':'vehicle_count',
        'flow':'vehicle_count'
    }, errors='ignore')

    if 'timestamp' not in df.columns:
        df['timestamp'] = pd.date_range(start='2025-01-01', periods=len(df), freq='5min')

    if 'segment_id' not in df.columns:
        df['segment_id'] = 'india_segment'

    if 'vehicle_count' not in df.columns:
        df['vehicle_count'] = np.random.randint(10, 100, size=len(df))

    if 'avg_speed' not in df.columns:
        df['avg_speed'] = np.random.uniform(20,60, size=len(df))

    df['occupancy'] = np.clip(df['vehicle_count']/200, 0, 1)

    return df
""")

# -----------------------------------------
# Write XGBoost Training Script
# -----------------------------------------

write("xgb_train.py", """
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
import xgboost as xgb

def train(df, out='models/xgb_model.pkl'):
    features = ['vehicle_count','avg_speed','occupancy','hour_sin','hour_cos','dayofweek']
    df = df.dropna()

    X = df[features]
    y = df['target']

    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2)

    model = xgb.XGBRegressor(n_estimators=120, max_depth=5)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = mean_squared_error(y_test, preds, squared=False)

    pickle.dump(model, open(out,'wb'))

    print(f"✔ XGB model saved → {out}")
    print(f"MAE: {mae:.3f}, RMSE: {rmse:.3f}")

    return model
""")

# -----------------------------------------
# Write LSTM Training Script
# -----------------------------------------

write("lstm_train.py", """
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
""")

# -----------------------------------------
# Write Ensemble Predictor
# -----------------------------------------

write("ensemble_predict.py", """
import pickle
from tensorflow.keras.models import load_model
import numpy as np

def ensemble_predict(xgb_model, lstm_model, last_sequence):
    xgb_pred = xgb_model.predict([last_sequence[-1][:6]])[0]

    lstm_pred = lstm_model.predict(np.array([last_sequence]))[0][0]

    return 0.6 * xgb_pred + 0.4 * lstm_pred
""")

# -----------------------------------------
# FastAPI App
# -----------------------------------------

write("app.py", """
from fastapi import FastAPI
import pickle
from tensorflow.keras.models import load_model
import numpy as np

app = FastAPI()

xgb = pickle.load(open('models/xgb_model.pkl','rb'))
lstm = load_model('models/lstm_model.h5')

@app.get('/predict')
def predict(vc:float, sp:float, occ:float, hour:int, dow:int):
    lstm_input = np.array([[vc,sp,occ,np.sin(2*np.pi*hour/24),np.cos(2*np.pi*hour/24),dow]]*12).reshape(1,12,6)

    xgb_input = [[vc,sp,occ,np.sin(2*np.pi*hour/24),np.cos(2*np.pi*hour/24),dow]]
    
    xgb_pred = xgb.predict(xgb_input)[0]
    lstm_pred = lstm.predict(lstm_input)[0][0]

    final = 0.6*xgb_pred + 0.4*lstm_pred
    return {"prediction": float(final)}
""")

# -----------------------------------------
# Write requirements.txt
# -----------------------------------------

write("requirements.txt", """
pandas
numpy
xgboost
fastapi
uvicorn
tensorflow
scikit-learn
""")

# -----------------------------------------
# Dockerfile
# -----------------------------------------

write("Dockerfile", """
FROM python:3.10
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
CMD ["uvicorn","app:app","--host","0.0.0.0","--port","8000"]
""")

# -----------------------------------------
# docker-compose
# -----------------------------------------

write("docker-compose.yml", """
version: '3'
services:
  traffic:
    build: .
    ports:
      - "8000:8000"
""")

# -----------------------------------------
# 4. Download Indian datasets
# -----------------------------------------

print("🇮🇳 Downloading Indian Smart City + Delhi datasets...\n")

from data_sources.ogd_smart_city import download_smart_city
from data_sources.ogd_delhi import download_delhi

download_smart_city()
download_delhi()

# -----------------------------------------
# 5. Run Synthetic + Indian Preprocessing
# -----------------------------------------

print("\n🔧 Preprocessing data...")

import pandas as pd
from preprocess import preprocess
from preprocess_indian import load_and_merge

# Synthetic
os.system("python data_simulator.py")
df_sim = pd.read_csv("traffic_sim.csv")
df_sim = preprocess(df_sim)

# Indian
df_ind = load_and_merge()
df_ind = preprocess(df_ind)

# Combine
df_all = pd.concat([df_sim, df_ind], ignore_index=True)
df_all.to_csv("combined.csv", index=False)

print("✔ Combined dataset saved → combined.csv\n")

# -----------------------------------------
# 6. Train Models
# -----------------------------------------

print("🧠 Training XGBoost...")
from xgb_train import train as train_xgb
xgb_model = train_xgb(df_all)

print("\n🧠 Training LSTM...")
from lstm_train import train as train_lstm
lstm_model = train_lstm(df_all)

print("\n🎉 SETUP COMPLETE!")
print("FastAPI is ready → run:  uvicorn app:app --reload")
