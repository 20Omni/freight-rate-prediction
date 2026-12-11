# Freight Rate Prediction Challenge – Solution

Predicts `posted_rate` for 12,000 future loads (Nov–Dec 2025) from 48,000 labeled loads (Jan–Oct 2025).

## Run it

```bash
python -m pip install -r requirements.txt
python run_pipeline.py          # validates (time-ordered folds), trains, writes predictions
python score.py --predictions validation_predictions.csv \
                --december-predictions data/december_chart_inputs_filled.csv
python eda.py                   # figures + data-quality counts for the report
python experiments.py           # ablation: baseline vs market-feature model vs final
```

Place the provided CSVs in `data/` as `train_test.csv`, `validation.csv`,
`validation_predictions_template.csv`, `december_chart_inputs.csv`.

Outputs: `validation_predictions.csv`, `data/december_chart_inputs_filled.csv`,
`metrics.json`, `scorer_results/candidate_december.png`.

## Files

| File | Purpose |
|---|---|
| `freight_model.py` | cleaning, features, model (`FreightRateModel`), metrics |
| `run_pipeline.py` | time-ordered validation, final fit, prediction files |
| `eda.py` | EDA figures and data-quality counts |
| `experiments.py` | baseline vs market-feature model vs final model |
| `score.py` | provided scorer |
| `report/` | Word report + generator script |

## Results (hold-out, trained Jan-Sep, tested on October, 4,853 loads)

MAE $101.79 · WAPE 4.28% · R² 0.821 · RMSE $647 · MAPE on valid-label loads 1.82% (median error 1.53%).
RMSE/R² are limited by ~1.4% corrupt labels that no model can predict.

## Approach (short)

* **Split:** time-ordered (expanding window, 3 folds, 2-month test windows) because the real test is the future (Nov–Dec). No random splits.
* **Cleaning:** negative weights → absolute value; missing weight → equipment median + flag; ~1.4% random corrupt labels (≈×3.5 / ÷3.5) detected with a robust fit and dropped from training only.
* **Model:** gradient-boosted trees on log(rate) using distance, equipment, weight, coordinates, plus a ridge day-of-week effect.
* **Not used:** `market_index`, `quote_signal`, seasonality – better in-sample, worse out-of-time (see report / `experiments.py`).
* **December chart:** the chart inputs have no market columns; coordinates are looked up from the city table in the training data.
