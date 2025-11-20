#!/usr/bin/env python3
"""
setup_quick.py
Creates a tiny traffic project (5 files), sets up a venv, installs requirements,
generates synthetic data, preprocesses it, trains a quick model, and saves outputs.

Usage:
    python setup_quick.py

This will create:
 - data_simulator.py
 - preprocess.py
 - train_model.py
 - app.py
 - requirements.txt
 - venv/ (virtual environment)
Then it will install dependencies into venv and run the pipeline.
"""
import os
import sys
import subprocess
import textwrap
import venv
import shutil
from pathlib import Path

ROOT = Path.cwd()

FILES = {
"data_simulator.py": textwrap.dedent("""\
    # data_simulator.py
    import numpy as np
    import pandas as pd
    from datetime import datetime, timedelta

    def simulate(days=2, freq_minutes=5, segments=3, out='traffic_sim.csv'):
        start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        rows = []
        points = int((24*60/freq_minutes) * days)
        rng = np.random.default_rng(42)
        for seg in range(1, segments+1):
            base_shift = rng.integers(-10,10)
            for i in range(points):
                ts = start + timedelta(minutes=i*freq_minutes)
                minutes = ts.hour*60 + ts.minute
                daily = 50 + 80 * (np.exp(-((minutes-8*60)/200)**2) + np.exp(-((minutes-18*60)/200)**2))
                noise = rng.normal(0, 8)
                vehicle_count = max(0, int(daily + base_shift + noise))
                avg_speed = max(5, 60 - vehicle_count/3 + rng.normal(0,2))
                occupancy = min(1.0, vehicle_count/200 + rng.normal(0,0.01))
                rows.append([ts.isoformat(), f"segment_{seg}", vehicle_count, round(avg_speed,2), round(occupancy,3)])
        df = pd.DataFrame(rows, columns=['timestamp','segment_id','vehicle_count','avg_speed','occupancy'])
        df.to_csv(out, index=False)
        print("Saved synthetic data to", out)

    if __name__ == "__main__":
        simulate()
"""),
"preprocess.py": textwrap.dedent("""\
    # preprocess.py
    import pandas as pd
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    import joblib

    def create_features(df, horizon_steps=3):
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values(['segment_id','timestamp']).reset_index(drop=True)
        df['hour'] = df['timestamp'].dt.hour
        df['minute'] = df['timestamp'].dt.minute
        df['dow'] = df['timestamp'].dt.dayofweek
        df['hour_sin'] = np.sin(2*np.pi*df['hour']/24)
        df['hour_cos'] = np.cos(2*np.pi*df['hour']/24)

        df['vc_lag_1'] = df.groupby('segment_id')['vehicle_count'].shift(1)
        df['vc_lag_2'] = df.groupby('segment_id')['vehicle_count'].shift(2)
        df['vc_roll_3'] = df.groupby('segment_id')['vehicle_count'].transform(lambda x: x.rolling(3, min_periods=1).mean())

        df['target'] = df.groupby('segment_id')['vehicle_count'].shift(-horizon_steps)
        df = df.dropna().reset_index(drop=True)
        return df

    def prepare_for_training(in_csv='traffic_sim.csv', out_features='features.csv', scaler_out='scaler.joblib'):
        df = pd.read_csv(in_csv)
        df = create_features(df)
        feature_cols = ['vehicle_count','avg_speed','occupancy','hour_sin','hour_cos','dow','vc_lag_1','vc_lag_2','vc_roll_3']
        df = df.dropna(subset=feature_cols + ['target'])
        X = df[feature_cols].values
        y = df['target'].values
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        pd.DataFrame(Xs, columns=feature_cols).assign(target=y).to_csv(out_features, index=False)
        joblib.dump({'scaler':scaler, 'features':feature_cols}, scaler_out)
        print(f"Saved features -> {out_features} and scaler -> {scaler_out}")
        return Xs, y, feature_cols

    if __name__ == "__main__":
        prepare_for_training()
"""),
"train_model.py": textwrap.dedent("""\
    # train_model.py
    import joblib
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    import pandas as pd

    def train(in_features='features.csv', scaler_file='scaler.joblib', out_model='model.joblib'):
        df = pd.read_csv(in_features)
        X = df.drop(columns=['target']).values
        y = df['target'].values
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        rmse = mean_squared_error(y_test, preds, squared=False)
        joblib.dump(model, out_model)
        print(f"Model saved to {out_model}")
        print(f"MAE: {mae:.3f}, RMSE: {rmse:.3f}")
        return model

    if __name__ == "__main__":
        train()
"""),
"app.py": textwrap.dedent("""\
    # app.py
    from fastapi import FastAPI
    import joblib
    import numpy as np
    from pydantic import BaseModel

    app = FastAPI(title="Traffic Congestion Quick")

    sc = joblib.load('scaler.joblib')
    model = joblib.load('model.joblib')

    class Input(BaseModel):
        vehicle_count: float
        avg_speed: float
        occupancy: float
        hour: int
        dow: int
        vc_lag_1: float
        vc_lag_2: float
        vc_roll_3: float

    @app.post("/predict")
    def predict(inp: Input):
        feat = [
            inp.vehicle_count, inp.avg_speed, inp.occupancy,
            np.sin(2*np.pi*inp.hour/24), np.cos(2*np.pi*inp.hour/24),
            inp.dow, inp.vc_lag_1, inp.vc_lag_2, inp.vc_roll_3
        ]
        Xs = sc['scaler'].transform([feat])
        pred = model.predict(Xs)[0]
        return {"prediction_15min": float(pred)}
"""),
"requirements.txt": textwrap.dedent("""\
    pandas
    numpy
    scikit-learn
    fastapi
    uvicorn
    joblib
""")
}

def write_files():
    for name, content in FILES.items():
        p = ROOT / name
        with open(p, "w", encoding="utf-8") as f:
            f.write(content)
        print("Created", name)

def make_venv(path="venv"):
    venv_dir = ROOT / path
    if venv_dir.exists():
        print("venv already exists at", venv_dir)
        return venv_dir
    print("Creating virtual environment at", venv_dir)
    venv.EnvBuilder(with_pip=True).create(str(venv_dir))
    return venv_dir

def venv_python(venv_dir):
    if os.name == "nt":
        return str(venv_dir / "Scripts" / "python.exe")
    else:
        return str(venv_dir / "bin" / "python")

def run(cmd, check=True, shell=False):
    print("RUN ➜", " ".join(cmd) if isinstance(cmd, list) else cmd)
    res = subprocess.run(cmd, check=check, shell=shell)
    return res

def main():
    print("=== Setup Quick: creating files ===")
    write_files()

    print("\\n=== Creating venv and installing requirements ===")
    venv_dir = make_venv("venv")
    py = venv_python(venv_dir)
    # install requirements
    try:
        run([py, "-m", "pip", "install", "--upgrade", "pip"])
        run([py, "-m", "pip", "install", "-r", "requirements.txt"])
    except subprocess.CalledProcessError as e:
        print("ERROR during pip install. You can try running the install manually with your interpreter.")
        print(e)
        return

    print("\\n=== Running pipeline (simulate -> preprocess -> train) ===")
    try:
        run([py, "data_simulator.py"])
        run([py, "preprocess.py"])
        run([py, "train_model.py"])
    except subprocess.CalledProcessError as e:
        print("ERROR during pipeline execution:", e)
        return

    print("\\n🎉 Setup and pipeline complete.")
    print("Files created: data_simulator.py, preprocess.py, train_model.py, app.py, requirements.txt")
    print("Models/scaler saved as model.joblib and scaler.joblib in the project folder.")
    print("To run the API (use the venv):")
    if os.name == "nt":
        print("  .\\\\venv\\\\Scripts\\\\Activate.ps1  # in PowerShell (or venv\\\\Scripts\\\\activate.bat in CMD)")
    else:
        print("  source venv/bin/activate")
    print("Then run:")
    print("  uvicorn app:app --reload")
    print("\\nIf anything fails, copy the terminal output and paste it here and I'll help fix it.")

if __name__ == "__main__":
    main()
