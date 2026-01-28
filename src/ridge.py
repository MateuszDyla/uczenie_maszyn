from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
import pandas as pd
import numpy as np

# ---------- load ----------
df = pd.read_csv("../data/traffic_interpolated_5min.csv", usecols=["date", "in_traffic_AVERAGE"])
df["date"] = pd.to_datetime(df["date"])
df = df.set_index("date").sort_index()

days_of_train = 48

# ---------- split ----------
def split_train_test(df, days):
    start = df.index.min().normalize()
    cut = start + pd.Timedelta(days=days)
    train = df.loc[df.index < cut].copy()
    test  = df.loc[df.index >= cut].copy()
    return train, test

# ---------- features (NO LEAKAGE) ----------
def create_features(df, target="in_traffic_AVERAGE"):
    df = df.copy().sort_index()
    y = df[target]

    df["hour"] = df.index.hour
    df["dayofweek"] = df.index.dayofweek
    df["is_weekend"] = (df["dayofweek"] >= 5).astype("int8")
    df["minute_of_day"] = df.index.hour * 60 + df.index.minute

    # lags
    df["lag_1"] = y.shift(1)
    df["lag_2"] = y.shift(2)
    df["lag_3"] = y.shift(3)
    df["lag_6"] = y.shift(6)
    df["lag_12"] = y.shift(12)
    df["lag_36"] = y.shift(36)
    df["lag_72"] = y.shift(72)
    df["lag_288"] = y.shift(288)
    df["lag_2016"] = y.shift(2016)

    # rolling only from past (shift first!)
    y_past = y.shift(1)
    df["roll_30m_mean"] = y_past.rolling(6).mean()
    df["roll_1h_mean"]  = y_past.rolling(12).mean()
    df["roll_2h_mean"]  = y_past.rolling(24).mean()
    df["roll_3h_mean"]  = y_past.rolling(36).mean()
    df["roll_6h_mean"]  = y_past.rolling(72).mean()
    df["roll_12h_mean"] = y_past.rolling(144).mean()
    df["roll_24h_mean"] = y_past.rolling(288).mean()
    df["roll_7d_mean"]  = y_past.rolling(2016).mean()

    return df

df_feat = create_features(df)

features = [
    "hour","dayofweek","is_weekend","minute_of_day",
    "lag_1","lag_2","lag_3","lag_6","lag_12","lag_36","lag_72","lag_288","lag_2016",
    "roll_30m_mean","roll_1h_mean","roll_2h_mean","roll_3h_mean","roll_6h_mean",
    "roll_12h_mean","roll_24h_mean","roll_7d_mean"
]
target = "in_traffic_AVERAGE"

train, test = split_train_test(df_feat, days_of_train)

x_train = train[features]
y_train = train[target]
x_test  = test[features]
y_test  = test[target]

# drop rows with NaNs (same indexes)
X_train2 = x_train.dropna()
y_train2 = y_train.loc[X_train2.index]

X_test2  = x_test.dropna()
y_test2  = y_test.loc[X_test2.index]

# ---------- model ----------
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("ridge", Ridge())
])

alphas = np.logspace(-6, 6, 25)
tscv = TimeSeriesSplit(n_splits=5)

gs = GridSearchCV(
    pipe,
    param_grid={"ridge__alpha": alphas},
    cv=tscv,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
    verbose=1
)

gs.fit(X_train2, y_train2)

best = gs.best_estimator_
pred = best.predict(X_test2)


test.loc[X_test2.index, "ridge"] = pred
rmse = np.sqrt(mean_squared_error(y_test2, pred))

print("Best alpha:", gs.best_params_["ridge__alpha"])
print("CV RMSE:", -gs.best_score_)
print("TEST RMSE:", rmse)

# ---------- save test + prediction ----------
out = test.loc[X_test2.index, [target, "ridge"]].copy()
out.to_csv("../data/test_with_ridge_predictions.csv", index=True)
