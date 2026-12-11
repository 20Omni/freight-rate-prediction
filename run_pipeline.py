
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from freight_model import FreightRateModel, metrics

DATA = Path("data")
FOLDS = [("2025-07-01", "2025-09-01"), ("2025-08-01", "2025-10-01"), ("2025-09-01", "2025-11-01")]
OCT = ("2025-10-01", "2025-11-01")   # headline hold-out: train Jan-Sep, test October


def main():
    train = pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])
    valid = pd.read_csv(DATA / "validation.csv", parse_dates=["date"])
    out = {}

    # ---- 1. Time-ordered validation (the real test set is the *future*: Nov-Dec 2025) ----
    # Primary split: train Jan-Aug, hold out Sep-Oct. Plus two more expanding-window folds.
    folds = []
    for start, end in FOLDS:
        tr, ho = train[train.date < start], train[(train.date >= start) & (train.date < end)]
        m = FreightRateModel().fit(tr)
        r = metrics(ho.posted_rate, m.predict(ho))
        r.update(fold=f"train<{start} | test {start}..{end}", n_train=len(tr), n_test=len(ho),
                 corrupt_labels_dropped=m.n_dropped_)
        folds.append(r)
        print(r)
    out["time_folds"] = folds

    # Headline hold-out (October only) + saved predictions for the report plots
    tr, ho = train[train.date < OCT[0]], train[(train.date >= OCT[0]) & (train.date < OCT[1])]
    m = FreightRateModel().fit(tr)
    ho = ho.assign(pred=m.predict(ho))
    out["october_holdout"] = {**metrics(ho.posted_rate, ho.pred), "n_train": len(tr), "n_test": len(ho)}
    print("October holdout:", out["october_holdout"])
    Path("report").mkdir(exist_ok=True)
    ho[["load_id", "equipment", "distance", "date", "posted_rate", "pred"]].to_csv("report/october_holdout_predictions.csv", index=False)

    # ---- 2. Final model on ALL labelled data ----
    model = FreightRateModel().fit(train)
    out["final_corrupt_labels_dropped"] = model.n_dropped_
    print("corrupt labels dropped in final fit:", model.n_dropped_)

    # ---- 3. Validation predictions ----
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    pred = pd.Series(model.predict(valid), index=valid.load_id)
    template["predicted_rate"] = template.load_id.map(pred).round(2)
    assert template.predicted_rate.notna().all() and (template.predicted_rate > 0).all()
    template.to_csv("validation_predictions.csv", index=False)

    # ---- 4. December chart inputs: add coordinates from the city table, then predict ----
    coords = pd.concat([
        train[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1),
        train[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1),
    ]).drop_duplicates("city").set_index("city")
    dec = pd.read_csv(DATA / "december_chart_inputs.csv", parse_dates=["date"])
    feat = dec.assign(
        pickup_lat=dec.pickup.map(coords.lat), pickup_lon=dec.pickup.map(coords.lon),
        delivery_lat=dec.delivery.map(coords.lat), delivery_lon=dec.delivery.map(coords.lon))
    assert feat[["pickup_lat", "delivery_lat"]].notna().all().all(), "unknown city in December inputs"
    dec["predicted_rate"] = model.predict(feat).round(2)
    dec["date"] = dec["date"].dt.strftime("%Y-%m-%d")
    dec.to_csv(DATA / "december_chart_inputs_filled.csv", index=False)

    Path("metrics.json").write_text(json.dumps(out, indent=2))
    print("Wrote validation_predictions.csv, data/december_chart_inputs_filled.csv, metrics.json")


if __name__ == "__main__":
    main()
