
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
