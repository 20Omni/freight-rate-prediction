# Loom talking points (aim for 2–3 min, camera on)

**0:00 Intro (10s)** – Freight rate prediction: 48k labeled loads Jan–Oct, predict 12k loads Nov–Dec.

**0:10 Key findings (30s)** – Distance explains most of the rate (corr 0.91); equipment matters (Reefer > Flatbed > Dry Van per mile). The validation set is the *future* (Nov–Dec), and 12% of its lanes never appear in training.

**0:40 Data quality (40s)**
- ~1.4% of labels are corrupt: rate is ×3.5 or ÷3.5 off, symmetric, random across lanes/months -> dropped from training only.
- 292 negative weights (sign errors) -> abs; 300 missing weights -> equipment median + flag.
- 374 missing market_index – not needed by the final model.

**1:20 Model reasoning (30s)** – Gradient boosting on log(rate) with distance, equipment, weight, geography + day-of-week. I tested market_index / quote_signal / seasonality: looked good in-sample but were worse out-of-time (clean MAPE 2.18% vs 2.00%), because the market index drifts away from rates in Aug–Oct. So I left them out.

**1:50 Validation (25s)** – Expanding-window time folds (train <Jul/Aug/Sep, test next 2 months). Clean-row MAPE ~1.9–2.2%, median error ~1.6–1.9%. Overall RMSE ~$620 is dominated by the corrupt labels, which stay in the test folds.

**2:15 Code walkthrough (30s)** – Show `freight_model.py` (_static features, fit: robust pass -> drop outliers -> final fit) and `run_pipeline.py` (folds -> final fit -> predictions -> December inputs), then `score.py` passing.
