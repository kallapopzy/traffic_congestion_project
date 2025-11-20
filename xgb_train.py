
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
