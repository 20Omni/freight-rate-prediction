
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

EQUIPMENT = {"Dry Van": 0, "Flatbed": 1, "Reefer": 2}
OUTLIER_LOG_THRESHOLD = 0.30   # |log residual| above this => corrupt label


def haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


class FreightRateModel:
    def __init__(self, n_iter: int = 500, seed: int = 0):
        self.n_iter = n_iter
        self.seed = seed

    # ---------- features ----------
    def _static(self, df: pd.DataFrame) -> pd.DataFrame:
        f = pd.DataFrame(index=df.index)
        f["log_dist"] = np.log(df["distance"])
        f["dist"] = df["distance"]
        f["haversine"] = haversine_miles(df.pickup_lat, df.pickup_lon, df.delivery_lat, df.delivery_lon)
        f["equipment"] = df["equipment"].map(EQUIPMENT)
        w = df["weight"].abs()                       # negative weights are sign errors
        f["weight_missing"] = w.isna().astype(int)
        f["weight"] = w.fillna(df["equipment"].map(self.weight_median_))  # median by equipment
        for c in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
            f[c] = df[c]
        return f

    @staticmethod
    def _dow(df: pd.DataFrame) -> pd.DataFrame:
        dow = pd.to_datetime(df["date"]).dt.dayofweek
        return pd.DataFrame({f"dow{k}": (dow == k).astype(float) for k in range(1, 7)}, index=df.index)

    def _gbm(self, loss="squared_error", n_iter=None):
        return HistGradientBoostingRegressor(
            loss=loss, max_iter=n_iter or self.n_iter, learning_rate=0.05,
            min_samples_leaf=30, l2_regularization=1.0, random_state=self.seed)

    def _backfit(self, S, L, y, loss, n_iter, rounds=3):
        lin = np.zeros(len(y))
        for _ in range(rounds):
            tree = self._gbm(loss, n_iter).fit(S, y - lin)
            base = tree.predict(S)
            ridge = Ridge(alpha=1e-3).fit(L, np.clip(y - base, -0.3, 0.3) if loss == "absolute_error" else y - base)
            lin = ridge.predict(L)
        return tree, ridge, y - base - lin

    # ---------- public API ----------
    def fit(self, df: pd.DataFrame):
        d = df.reset_index(drop=True)
        self.weight_median_ = d.assign(w=d.weight.abs()).groupby("equipment").w.median()
        y = np.log(d["posted_rate"].values)
        S, L = self._static(d), self._dow(d)
        # 1) robust pass (absolute loss) to find corrupt labels
        _, _, resid = self._backfit(S, L, y, "absolute_error", 250, rounds=2)
        self.keep_ = np.abs(resid) < OUTLIER_LOG_THRESHOLD
        self.n_dropped_ = int((~self.keep_).sum())
        # 2) final fit on clean rows
        self.tree_, self.ridge_, _ = self._backfit(S[self.keep_], L[self.keep_], y[self.keep_], "squared_error", self.n_iter)
        return self

    def predict_log(self, df: pd.DataFrame) -> np.ndarray:
        d = df.reset_index(drop=True)
        return self.tree_.predict(self._static(d)) + self.ridge_.predict(self._dow(d))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log(df))


def metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    ape = np.abs(err) / y_true
    clean = ape < 0.30   # exclude corrupt labels to show model quality on normal loads
    return {
        "MAE": float(np.abs(err).mean()), "RMSE": float(np.sqrt((err ** 2).mean())),
        "R2": float(1 - (err ** 2).sum() / ((y_true - y_true.mean()) ** 2).sum()),
        "WAPE": float(np.abs(err).sum() / y_true.sum()),
        "R2_clean": float(1 - (err[clean] ** 2).sum() / ((y_true[clean] - y_true[clean].mean()) ** 2).sum()),
        "MAPE": float(ape.mean()), "MedAPE": float(np.median(ape)),
        "MAE_clean": float(np.abs(err)[clean].mean()), "MAPE_clean": float(ape[clean].mean()),
        "share_ape_over_30pct": float((~clean).mean()),
    }
