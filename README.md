# Operating cash flow forecast

Synthetic, invoice-level 13-week forecast of customer collections, operating supplier payments, and net operating cash flow. The Streamlit dashboard is styled for a Proliant Data presentation.

## Run locally

From the repository root in PowerShell:

```powershell
python -m pip install -r requirements.txt
python src/invoice_ml.py --save-models
python -m streamlit run app.py
```

After the models have been saved, only the last command is needed. The model files in `models/` are local and are intentionally not committed. Retrain if the generated data, features, or LightGBM version changes.

## Dashboard

- **Forecast:** actual and forecast OCF, a range calibrated from rolling backtest errors, and the collections/payments split.
- **Working capital:** historical DSO, DPO, and cash conversion cycle.
- **Ageing:** switch between customer receivables and operating supplier payables. The AP view shows total unpaid, bills due in the next seven days, and past due balances.
- **What-if:** delay one major customer's collections or supplier payments and see the weekly cash impact. These controls shift predicted cash dates; they do not retrain the models.

The data is fictional. INR values and the 2025-03-31 forecast origin are a historical demonstration. Supplier operating payments include TDS remittances; investing payments are excluded. See `MODEL.md` for feature design, model assumptions, and evaluation.
