# Generated with AI assistance (Claude, Anthropic)
"""Shared data + modelling pipeline for the Sri Lanka dengue ensemble dashboard."""
import os
import urllib.request
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import (AdaBoostRegressor, BaggingRegressor, ExtraTreesRegressor,
                              GradientBoostingRegressor, RandomForestRegressor, StackingRegressor)
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeRegressor
from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

SEED = 42
TEST_WEEKS = 104
DATA_URL = "https://raw.githubusercontent.com/thiyangt/denguedatahub/main/data/srilanka_weekly_data.rda"
NEIGHBOURS = {"Colombo": "Gampaha", "Gampaha": "Colombo", "Kalutara": "Colombo",
              "Kandy": "Matale", "Kurunegala": "Puttalam", "Jaffna": "Kilinochchi",
              "Galle": "Matara", "Ratnapura": "Kegalle"}
FAMILY_COLORS = {"Baseline": "#9e9e9e", "Bagging": "#2e7d32", "Boosting": "#1565c0",
                 "Stacking": "#6a1b9a", "Neural network": "#00838f", "Time series": "#ef6c00", "Hybrid": "#c62828"}


# ---------------------------------------------------------------- data
def load_wide(path="data/sl.rda"):
    """District x week matrix of dengue cases (Epidemiology Unit, Ministry of Health)."""
    import pyreadr
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, path)
    raw = list(pyreadr.read_r(path).values())[0]
    raw["date"] = pd.to_datetime(raw["start.date"], format="mixed")
    return raw.pivot_table(index="date", columns="district", values="cases", aggfunc="sum").sort_index()


def clean_series(x):
    """Weeks < 20% of the median of 4 neighbouring weeks are reporting errors -> interpolate."""
    x = x.astype(float)
    nbr = pd.concat([x.shift(i) for i in [-2, -1, 1, 2]], axis=1).median(axis=1)
    bad = (x < 0.2 * nbr) & (nbr > 20)
    return x.mask(bad).interpolate(limit_area="inside").dropna(), bad


# ---------------------------------------------------------------- features
def make_features(s, nbr):
    df = pd.DataFrame({"y": np.log1p(s)})
    for l in [1, 2, 3, 4, 52]:
        df[f"lag{l}"] = df["y"].shift(l)
    df["roll4"] = df["y"].shift(1).rolling(4).mean()
    df["roll12"] = df["y"].shift(1).rolling(12).mean()
    df["diff1"] = df["lag1"] - df["lag2"]
    wk = s.index.isocalendar().week.values.astype(float)
    df["wk_sin"], df["wk_cos"] = np.sin(2 * np.pi * wk / 52), np.cos(2 * np.pi * wk / 52)
    df["nbr_lag1"] = np.log1p(nbr.reindex(s.index).ffill()).shift(1)
    return df.dropna()


def next_week_features(s, nbr):
    """Feature row for the week after the last observed week (for live forecasting)."""
    nxt = s.index[-1] + pd.Timedelta(days=7)
    s_ext = pd.concat([s, pd.Series([np.nan], index=[nxt])])
    nbr_ext = nbr.reindex(s_ext.index).ffill()
    y = np.log1p(s_ext)
    row = {f"lag{l}": y.iloc[-1 - l] for l in [1, 2, 3, 4, 52]}
    row["roll4"] = y.iloc[-5:-1].mean()
    row["roll12"] = y.iloc[-13:-1].mean()
    row["diff1"] = row["lag1"] - row["lag2"]
    wk = float(nxt.isocalendar().week)
    row["wk_sin"], row["wk_cos"] = np.sin(2 * np.pi * wk / 52), np.cos(2 * np.pi * wk / 52)
    row["nbr_lag1"] = np.log1p(nbr_ext.iloc[-2])
    return nxt, pd.DataFrame([row])


def fourier(n, K=3, period=52.18, start=0):
    t = np.arange(start, start + n)
    return np.column_stack([f(2 * np.pi * k * t / period) for k in range(1, K + 1) for f in (np.sin, np.cos)])


# ---------------------------------------------------------------- models
def ensemble_models():
    return {
        "Bagging (Decision Trees)": ("Bagging", BaggingRegressor(DecisionTreeRegressor(min_samples_leaf=2), n_estimators=150, random_state=SEED)),
        "Random Forest": ("Bagging", RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=SEED, n_jobs=-1)),
        "Extra Trees": ("Bagging", ExtraTreesRegressor(n_estimators=200, min_samples_leaf=2, random_state=SEED, n_jobs=-1)),
        "AdaBoost": ("Boosting", AdaBoostRegressor(DecisionTreeRegressor(max_depth=4), n_estimators=300, learning_rate=0.05, random_state=SEED)),
        "Gradient Boosting": ("Boosting", GradientBoostingRegressor(n_estimators=400, learning_rate=0.03, max_depth=3, subsample=0.8, random_state=SEED)),
        "XGBoost": ("Boosting", XGBRegressor(n_estimators=500, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8, random_state=SEED)),
        "LightGBM": ("Boosting", LGBMRegressor(n_estimators=500, learning_rate=0.03, num_leaves=15, subsample=0.8, subsample_freq=1, random_state=SEED, verbose=-1)),
        "CatBoost": ("Boosting", CatBoostRegressor(iterations=600, learning_rate=0.03, depth=5, random_seed=SEED, verbose=0, allow_writing_files=False)),
        "Neural Network (MLP)": ("Neural network", make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(64, 32), alpha=1e-3, learning_rate_init=1e-3, max_iter=2000,
            early_stopping=True, validation_fraction=0.15, n_iter_no_change=30, random_state=SEED))),
        "Stacking (RF+XGB+LGBM+Ridge)": ("Stacking", StackingRegressor(
            estimators=[("rf", RandomForestRegressor(n_estimators=150, min_samples_leaf=2, random_state=SEED, n_jobs=-1)),
                        ("xgb", XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8, random_state=SEED)),
                        ("lgbm", LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, random_state=SEED, verbose=-1)),
                        ("ridge", RidgeCV())],
            final_estimator=RidgeCV(), cv=KFold(5, shuffle=False))),
    }


def metrics(y_true, y_pred):
    y_pred = np.clip(np.asarray(y_pred, float), 0, None)
    return dict(RMSE=float(np.sqrt(mean_squared_error(y_true, y_pred))),
                MAE=float(mean_absolute_error(y_true, y_pred)),
                MAPE=float(np.mean(np.abs(y_true - y_pred) / np.maximum(y_true, 1)) * 100))


def train_district(wide, district, test_weeks=TEST_WEEKS, verbose=True):
    """Train every model for one district. Returns a dict ready to pickle."""
    s, bad = clean_series(wide[district])
    nbr_name = NEIGHBOURS.get(district, "Colombo" if district != "Colombo" else "Gampaha")
    nbr = clean_series(wide[nbr_name])[0]
    df = make_features(s, nbr)
    feats = [c for c in df.columns if c != "y"]
    tr, te = df.iloc[:-test_weeks], df.iloc[-test_weeks:]
    y_true = np.expm1(te["y"]).values

    preds, results, fitted = {}, {}, {}

    def add(name, family, p):
        p = np.clip(np.asarray(p, float), 0, None)
        preds[name] = p
        results[name] = dict(family=family, **metrics(y_true, p))
        if verbose:
            print(f"  {name:<34} RMSE={results[name]['RMSE']:7.1f}")

    add("Naive (last week)", "Baseline", np.expm1(te["lag1"]))
    add("Seasonal naive (52w)", "Baseline", np.expm1(te["lag52"]))

    for name, (fam, m) in ensemble_models().items():
        fitted[name] = m.fit(tr[feats], tr["y"])
        add(name, fam, np.expm1(m.predict(te[feats])))

    # time-series models (log scale, one-step-ahead through test with fixed params)
    y_log = df["y"].values
    n = len(y_log)
    F = fourier(n)

    def roll(res, exog=None):
        full = res.append(y_log[-test_weeks:], exog=exog, refit=False)
        return np.asarray(full.fittedvalues)

    arima = SARIMAX(y_log[:-test_weeks], order=(2, 1, 1)).fit(disp=False)
    add("ARIMA(2,1,1)", "Time series", np.expm1(roll(arima)[-test_weeks:]))
    arima_f = SARIMAX(y_log[:-test_weeks], exog=F[:-test_weeks], order=(2, 1, 1)).fit(disp=False)
    arima_f_all = roll(arima_f, F[-test_weeks:])
    add("ARIMA + Fourier", "Time series", np.expm1(arima_f_all[-test_weeks:]))
    ets = ExponentialSmoothing(y_log[:-test_weeks], trend=True, damped_trend=True).fit(disp=False)
    add("Exp. Smoothing (damped)", "Time series", np.expm1(roll(ets)[-test_weeks:]))

    # Hybrid 1: ARIMA + Fourier, Random Forest / XGBoost learn its residuals
    resid = y_log - arima_f_all
    Xh = df[feats].copy()
    Xh["arima_pred"] = arima_f_all
    skip = 5
    for hname, model in [("Hybrid: ARIMA + Random Forest", RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=SEED, n_jobs=-1)),
                         ("Hybrid: ARIMA + XGBoost", XGBRegressor(n_estimators=300, learning_rate=0.03, max_depth=3, subsample=0.8, random_state=SEED))]:
        model.fit(Xh.iloc[skip:-test_weeks], resid[skip:-test_weeks])
        fitted[hname] = model
        add(hname, "Hybrid", np.expm1(arima_f_all[-test_weeks:] + model.predict(Xh.iloc[-test_weeks:])))

    # Hybrid 2: Random Forest + ANN (average of a bagging ensemble and a neural network)
    add("Hybrid: Random Forest + ANN (avg)", "Hybrid", (preds["Random Forest"] + preds["Neural Network (MLP)"]) / 2)

    # Hybrid 3: average of best ensemble + best time-series model
    r = pd.DataFrame(results).T
    best_ens = r[r.family.isin(["Bagging", "Boosting", "Stacking", "Neural network"])].RMSE.astype(float).idxmin()
    best_ts = r[r.family == "Time series"].RMSE.astype(float).idxmin()
    add("Hybrid: average (best ensemble + best TS)", "Hybrid", (preds[best_ens] + preds[best_ts]) / 2)

    # importances
    importances = {k: dict(zip(feats, fitted[k].feature_importances_.astype(float)))
                   for k in ["Random Forest", "Extra Trees", "Gradient Boosting", "XGBoost", "LightGBM", "CatBoost"]}
    meta = dict(zip(["rf", "xgb", "lgbm", "ridge"], fitted["Stacking (RF+XGB+LGBM+Ridge)"].final_estimator_.coef_.astype(float)))

    # next-week forecast from the ensembles (models trained on data up to the test start)
    nxt_date, nxt_X = next_week_features(s, nbr)
    next_week = {k: float(np.expm1(m.predict(nxt_X[feats])[0])) for k, m in fitted.items() if not k.startswith("Hybrid")}

    return dict(district=district, neighbour=nbr_name, nbr_series=nbr, features=feats,
                series=s, raw=wide[district].astype(float), flagged=bad,
                test_dates=te.index, y_true=y_true, preds=preds,
                results=pd.DataFrame(results).T, best_ens=best_ens, best_ts=best_ts,
                importances=importances, stack_weights=meta,
                models={k: v for k, v in fitted.items() if not k.startswith("Hybrid")},
                next_week_date=nxt_date, next_week=next_week)
