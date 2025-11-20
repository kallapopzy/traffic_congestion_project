# train_model.py
import joblib
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
import pandas as pd
from math import sqrt



def train(in_features='features.csv', scaler_file='scaler.joblib', out_model='model.joblib'):
    df = pd.read_csv(in_features)
    X = df.drop(columns=['target']).values
    y = df['target'].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = sqrt(mean_squared_error(y_test, preds))
    joblib.dump(model, out_model)
    print(f"Model saved to {out_model}")
    print(f"MAE: {mae:.3f}, RMSE: {rmse:.3f}")
    return model

if __name__ == "__main__":
    train()
