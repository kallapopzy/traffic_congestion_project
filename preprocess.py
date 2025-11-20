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
