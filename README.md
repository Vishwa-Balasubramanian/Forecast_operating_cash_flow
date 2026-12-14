# Forecasting 13 weeks of operating cash flow

**Vishwa Balasubramanian** · [Three-page submission PDF](Forecasting%20Operating%20Cash%20Flow.pdf) · [Model details](MODEL.md)

How much cash will customers pay each week, and will it cover the supplier payment run? I forecast these flows separately for a fictional company that sells on credit. The dashboard covers **31 March to 29 June 2025**. Its opening receivables and payables reflect the ledger at **30 March 2025**. All amounts are in Indian rupees.

## Run the dashboard locally

From the repository root in Windows PowerShell, run the following once. The repository includes the synthetic ledger and backtest results. This setup installs the dependencies and trains the two models used by the app. I used Python 3.14 on Windows.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/invoice_ml.py --save-models
```

Launch the app with one command, then open the local address printed by Streamlit.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS or Linux, create the environment with `python3 -m venv .venv` and use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`. The app reuses the checkpoints in `models/` on later launches. Repeat the training command if the ledger or model features change.

## Walk through the forecast

| Tab | What to look for |
| --- | --- |
| Forecast | Compare historical and projected weekly net cash, inspect the range based on backtest errors, and see collections and payments side by side. Enter an opening bank balance to project closing cash from these flows. |
| Working capital | Track collection days (DSO), supplier payment days (DPO), and the cash conversion cycle using completed months. |
| Ageing | Switch between receivables and payables. Review overdue customer invoices, outstanding disputes, supplier bills due soon, and holds affecting the next payment run. |
| What-if scenarios | Select customer **C003**, delay collections by **four weeks**, and leave the supplier delay at zero. About **₹4.2 million** of collections moves beyond week 13, reducing net cash in the window by the same amount. |

## Method and results

The baseline shifts projected billings by average collection and payment delays. I fitted separate LightGBM models for customer and supplier invoices so that expected weekly settlements can vary with the open balance, due date, payment history, disputes and holds. The forecast includes operating supplier payments and remittances of tax withheld from suppliers. Equipment purchases are investing cash flows.

I compared the models at **23 historical forecast dates**, four weeks apart, with 13 weekly predictions per date. Weighted absolute percentage error (WAPE) is total absolute error divided by total absolute actual cash. Lower is better.

| WAPE across all horizons | Baseline | Invoice model |
| --- | ---: | ---: |
| Customer collections | 29.6% | 24.2% |
| Operating payments | 45.9% | 32.0% |
| Net operating cash flow | 98.4% | 78.3% |

The invoice model improved overall, but weekly net cash remained uncertain. For **3–9 July 2023**, it forecast a **₹3.43 million net inflow**. The ledger recorded a **₹3.09 million net outflow** after 15 supplier bills worth ₹5.95 million moved from the June quarter end into the July payment run. The [results by horizon](outputs/backtest_metrics.csv) include signed bias as well as WAPE.

## Reproduce the analysis

The [data generator](src/generate_data.py) builds three years of daily transactions from April 2022 through March 2025, plus six earlier months for opening balances. The [monthly reconciliation](data/ocf_reconciliation.csv) compares operating cash calculated from receipts and payments with operating cash calculated from adjusted profit. The two methods agree to the paise across all 42 months.

Run these commands from the repository root after installing the dependencies. The first three rebuild the ledger, forecast and evaluation tables in that order. They overwrite the corresponding generated files.

```powershell
.\.venv\Scripts\python.exe src/generate_data.py --seed 42
.\.venv\Scripts\python.exe src/invoice_ml.py --save-models
.\.venv\Scripts\python.exe src/backtest.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The [weekly forecast](outputs/invoice_ml_forecast.csv) contains the final 13-week projection. The [backtest forecasts](outputs/backtest_forecasts.csv) pair each historical prediction with its actual outcome. The [model notes](MODEL.md) explain assumptions and limitations, including how the training data link receipts to invoices retrospectively.

## AI use

I used Claude and OpenAI Codex to help to validate my project plan, I used as a coding assitant, and build the Streamlit dashboard (frontend). Also used to check the grammer mistakes in the report.
