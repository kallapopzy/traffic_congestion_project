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
