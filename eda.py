
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from freight_model import FreightRateModel

OUT = Path("report/figures"); OUT.mkdir(parents=True, exist_ok=True)
C = {"Dry Van": "#064A56", "Flatbed": "#E08E0B", "Reefer": "#3A86C8"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
d = pd.read_csv("data/train_test.csv", parse_dates=["date"]); v = pd.read_csv("data/validation.csv", parse_dates=["date"])

# ---- data-quality counts ----
dq = {"rows": len(d), "duplicate_ids": int(d.load_id.duplicated().sum()), "negative_weight": int((d.weight < 0).sum()),
      "missing_weight": int(d.weight.isna().sum()), "missing_market_index": int(d.market_index.isna().sum()),
      "val_negative_weight": int((v.weight < 0).sum()), "val_missing_weight": int(v.weight.isna().sum()),
      "val_missing_market_index": int(v.market_index.isna().sum()),
      "val_rows_on_unseen_lanes": int((~(v.pickup + ">" + v.delivery).isin(d.pickup + ">" + d.delivery)).sum())}
print(dq); pd.Series(dq).to_json("report/data_quality.json")

# 1. rate vs distance
fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=170)
s = d.sample(6000, random_state=0)
for e, g in s.groupby("equipment"): ax.scatter(g.distance, g.posted_rate, s=4, alpha=.45, color=C[e], label=e)
ax.set(xlabel="Distance (miles)", ylabel="Posted rate ($)", title="Rate is driven by distance and equipment"); ax.legend(markerscale=3, frameon=False)
fig.tight_layout(); fig.savefig(OUT / "rate_vs_distance.png"); plt.close(fig)

# 2. corrupt labels: residual histogram of a robust fit
m = FreightRateModel().fit(d); full = d.assign(res=np.log(d.posted_rate) - m.predict_log(d))
fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=170)
ax.hist(full.res, bins=160, color="#064A56"); ax.set_yscale("log")
ax.axvline(.3, color="crimson", ls="--"); ax.axvline(-.3, color="crimson", ls="--", label="±0.30 filter")
ax.set(xlabel="log(actual rate) − log(model rate)", ylabel="Loads (log scale)", title=f"~{m.n_dropped_/len(d):.1%} of labels are corrupt (rate off by ×2 to ×6)"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(OUT / "label_outliers.png"); plt.close(fig)

# 3. market drift: why market_index was not used
mm = d.assign(rpm=d.posted_rate / d.distance).groupby(d.date.dt.to_period("M")).agg(rpm=("rpm", "median"), mi=("market_index", "mean"))
fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=170); x = mm.index.astype(str)
ax.plot(x, mm.rpm, marker="o", color="#064A56", label="Median $/mile"); ax.set_ylabel("Median $/mile")
ax2 = ax.twinx(); ax2.plot(x, mm.mi, marker="s", color="#E08E0B", label="Mean market_index"); ax2.set_ylabel("market_index"); ax2.spines["right"].set_visible(True)
ax.set_title("market_index falls Aug–Oct but rates do not: unstable signal"); ax.tick_params(axis="x", rotation=45)
fig.tight_layout(); fig.savefig(OUT / "market_drift.png"); plt.close(fig)

# 4. actual vs predicted on October hold-out (if pipeline has run)
f = Path("report/october_holdout_predictions.csv")
if f.exists():
    h = pd.read_csv(f); cl = (h.pred - h.posted_rate).abs() / h.posted_rate < .3
    fig, ax = plt.subplots(figsize=(4.6, 4.2), dpi=170)
    ax.scatter(h.posted_rate[cl], h.pred[cl], s=3, alpha=.35, color="#064A56", label="normal loads")
    ax.scatter(h.posted_rate[~cl], h.pred[~cl], s=10, color="crimson", label="corrupt labels")
    lim = [0, h.posted_rate.max()]; ax.plot(lim, lim, color="gray", lw=1)
    ax.set(xlabel="Actual rate ($)", ylabel="Predicted rate ($)", title="October hold-out: predicted vs actual"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "actual_vs_predicted.png"); plt.close(fig)
print("figures written to", OUT)
