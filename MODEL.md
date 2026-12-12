# Invoice-level ML model

Run the comparison from the repository root with `python src/backtest.py`. Use
`python src/backtest.py --models invoice_ml` to run only the ML model. Install
packages from `requirements.txt` first. The output CSVs are in `outputs/`.
Run `python src/invoice_ml.py` to save a 13-week forecast starting on the
default final historical Monday, plus customer and supplier feature-importance
tables. Pass `--origin YYYY-MM-DD` to select another Monday.

Run `python src/invoice_ml.py --save-models` once to train and save both models
under `models/`. Then run `streamlit run app.py` to view the forecast. The app
loads these models from disk and caches them across page reruns. It refuses to
load a checkpoint trained at a different origin, with changed source data, or
with an incompatible feature list or LightGBM version. Retrain after changing
the ledger. Model files are local artifacts and are excluded from Git.

## Training example

One training row is one invoice that remains open at the start of a week. The
features describe its amount, remaining balance, age, days until due, customer
or supplier identity, historical lateness, and relevant dispute or hold status.
The label is the fraction of its open balance paid during the next seven days.
A partial payment therefore gives a fractional label. Weeks with no payment
give zero, including invoices that remain open at the historical cutoff.

`snapshot()` builds this row. `training_rows()` samples snapshots every four
weeks and uses only weeks whose full payment outcome precedes the forecast
origin. Hidden `true_*` simulation parameters never enter the feature list.

## Prediction

LightGBM fits a separate gradient-boosted tree regressor for customer invoices
and supplier invoices. Predictions are clipped to 0–1 and multiplied by each
invoice's expected remaining balance. The predicted cash is subtracted from
that balance before the next week's prediction. New invoice cohorts are based
on the corresponding weeks one year earlier, adjusted for observed growth.
Historical invoices created after the forecast origin are excluded.

For supplier payments, the model also respects known invoice holds and avoids
standard supplier payments more than a week before due. Expected withholding
reduces the supplier payment and is added back in the estimated remittance week.
The remittance date is approximated from the 7th of the following month, moved
to Monday when grouped into forecast weeks. Daily payment-run allocation is
not exposed by this weekly model.

## Validation and limitations

`backtest.py` retrains at 23 historical origins and compares each 13-week
forecast with actual collections, payments, and net operating cash flow. The
baseline uses average DSO and DPO. Compare WAPE and signed bias by component
and horizon in `outputs/backtest_metrics.csv`. No ML improvement is assumed in
advance.

The data is synthetic, so performance describes this simulation. Future
invoice cohorts use a prior-year pattern. Disputed balances and write-offs are
learned only indirectly from the observed payment fractions. Open invoices
with no later observed outcome contribute their observed unpaid weeks, while
their later outcome remains unknown. Unapplied cash is assigned to its invoice
retrospectively for training, and the brief delay before cash application is
not separately forecast. The supplier model approximates payment runs at
weekly granularity. These limitations should be stated in the three-page note.
