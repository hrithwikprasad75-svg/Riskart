# Model card (numbers taken from `Untitled16.ipynb` outputs)

| # | Model | Task | Reported result | Honest note |
|---|---|---|---|---|
| 1 | Product return-risk classifier | Low/Medium/High product risk | Accuracy ≈ 0.86–0.91, macro-F1 ≈ 0.41–0.47 (baseline 0.39) | Class imbalance: say *macro-F1* not accuracy when presenting |
| 2 | Customer return-risk (logistic regression, XGBoost compared) | High-risk customer | ROC-AUC ≈ 0.65 (XGBoost 0.58) | Modest signal; present as a screening aid, threshold tuned (0.3) |
| 3 | Prophet sales forecast | daily revenue | MAE ≈ 20,260, RMSE ≈ 35,163 | The printed MAPE (≈194,627 %) is meaningless because of near-zero days — report MAE/RMSE or WAPE instead |
| 4 | Prophet cancellation forecast (log scale) | daily cancellations | MAE ≈ 15.9, RMSE ≈ 24.0 | Predictions are back-transformed with `expm1` |
| 6 | Isolation Forest + StandardScaler | unusual transactions | unsupervised (no label) | Evaluate by inspecting flagged rows; contamination sets the flag rate |

Models were pickled with **scikit-learn 1.7.2** — `requirements.txt` pins that version.
Be ready to explain: train/test split, features used, why the threshold was chosen, and limitations above.
