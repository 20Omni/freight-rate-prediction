
import json, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as H
from freight_model import FreightRateModel, metrics, EQUIPMENT

warnings.filterwarnings("ignore")
train = pd.read_csv("data/train_test.csv", parse_dates=["date"])
valid = pd.read_csv("data/validation.csv", parse_dates=["date"])
FOLDS = [("2025-07-01", "2025-09-01"), ("2025-08-01", "2025-10-01"), ("2025-09-01", "2025-11-01")]
daily = pd.concat([train, valid]).groupby("date").agg(mi_day=("market_index", "mean"), sig_day=("quote_signal", "mean"))

def baseline(tr, ho):  # median $/mile by equipment x distance
    tr = tr.assign(rpm=tr.posted_rate / tr.distance, band=pd.cut(tr.distance, [0, 150, 300, 600, 1000, 2000, 4000]))
    ho = ho.assign(band=pd.cut(ho.distance, [0, 150, 300, 600, 1000, 2000, 4000]))
    t = tr.groupby(["equipment", "band"], observed=True).rpm.median()
    return ho.apply(lambda r: t[(r.equipment, r.band)], axis=1).values * ho.distance.values

def with_market(tr, ho):  # static model + date + market features, same cleaning recipe
    base = FreightRateModel()
    def feats(x):
        s = base._static(x.reset_index(drop=True)); x2 = x.reset_index(drop=True).join(daily, on="date")
        s["doy"], s["dow"] = x2.date.dt.dayofyear, x2.date.dt.dayofweek
        s["mi_row"], s["mi_day"], s["sig_row"], s["sig_day"] = x2.market_index, x2.mi_day, x2.quote_signal, x2.sig_day
        return s
    tr = tr.reset_index(drop=True); base.weight_median_ = tr.assign(w=tr.weight.abs()).groupby("equipment").w.median()
    y = np.log(tr.posted_rate.values); X = feats(tr)
    r = y - H(loss="absolute_error", max_iter=250, learning_rate=.05, min_samples_leaf=30).fit(X, y).predict(X)
    keep = np.abs(r) < .3
    m = H(max_iter=500, learning_rate=.05, min_samples_leaf=30, l2_regularization=1., random_state=0).fit(X[keep], y[keep])
    return np.exp(m.predict(feats(ho)))

def final(tr, ho): return FreightRateModel().fit(tr).predict(ho)

rows = {}
for name, fn in [("Baseline: median $/mile by equipment x distance band", baseline),
                 ("GBM + date/seasonality + market_index + quote_signal", with_market),
                 ("FINAL: GBM on static load features + day-of-week", final)]:
    res = []
    for a, b in FOLDS:
        tr, ho = train[train.date < a], train[(train.date >= a) & (train.date < b)]
        res.append(metrics(ho.posted_rate, fn(tr, ho)))
    rows[name] = {k: float(np.mean([r[k] for r in res])) for k in res[0]}
df = pd.DataFrame(rows).T[["MAE", "RMSE", "MAPE", "MedAPE", "MAE_clean", "MAPE_clean"]]
print(df.round(4).to_markdown() if hasattr(df, "to_markdown") else df.round(4))
json.dump(rows, open("experiments.json", "w"), indent=2)
