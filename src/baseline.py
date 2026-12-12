"""Baseline: forecast sales and purchases, convert to cash with constant DSO and DPO.

This is how many finance teams still forecast cash:

1. Forecast weekly invoiced sales (and operating purchases) with a seasonal
   naive method: the same week last year, scaled by recent year-on-year growth.
2. Measure DSO (and DPO) at the forecast date:
       DSO = AR balance / sales of the last 13 weeks x 91 days
3. Assume every rupee billed is collected exactly DSO days later, so collections
   in week t = sales billed DSO days before week t. Payments work the same way with DPO.
4. Scale by a 'cash ratio' measured over the past year, because not every
   rupee billed becomes cash (credit notes, discounts, write-offs).

Weaknesses, by design: one average delay for every customer, no knowledge of
which invoices are actually open, disputed or on hold, and no payment-run calendar.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ledger import WEEK, Ledger

HORIZON = 13
YEAR = pd.Timedelta(weeks=52)


def seasonal_naive(hist: pd.Series, weeks: pd.DatetimeIndex) -> pd.Series:
    """Same week last year x growth of the last 13 weeks versus a year earlier."""
    recent = hist.iloc[-13:]
    year_ago = hist.reindex(recent.index - YEAR)
    growth = recent.sum() / year_ago.sum() if year_ago.sum() > 0 else 1.0
    growth = float(np.clip(growth, 0.7, 1.5))
    return pd.Series([hist.get(w - YEAR, np.nan) * growth for w in weeks], index=weeks)


def lagged(series: pd.Series, weeks: pd.DatetimeIndex, lag_days: float) -> pd.Series:
    """Value of `series` lag_days earlier, interpolating between whole weeks."""
    lag_w = lag_days / 7
    k, f = int(np.floor(lag_w)), lag_w - np.floor(lag_w)
    a = series.reindex(weeks - k * WEEK).to_numpy()
    b = series.reindex(weeks - (k + 1) * WEEK).to_numpy()
    return pd.Series((1 - f) * a + f * b, index=weeks)


def _convert(billed_hist, cash_hist, balance, origin, horizon):
    """Shared logic for collections (AR/DSO) and payments (AP/DPO)."""
    future = pd.date_range(origin, periods=horizon, freq="W-MON")
    days_outstanding = balance / billed_hist.iloc[-13:].sum() * 91
    billed = pd.concat([billed_hist, seasonal_naive(billed_hist, future)])

    past = billed_hist.index[-52:]
    expected_past = lagged(billed, past, days_outstanding)
    ok = expected_past.notna()
    cash_ratio = cash_hist[past][ok].sum() / expected_past[ok].sum()

    return cash_ratio * lagged(billed, future, days_outstanding), days_outstanding, cash_ratio


def forecast(ledger: Ledger, origin: pd.Timestamp, horizon: int = HORIZON) -> pd.DataFrame:
    """13-week forecast made on `origin` (a Monday) using data up to origin - 1 day."""
    cutoff = origin - pd.Timedelta(days=1)
    known = ledger.weeks[ledger.weeks < origin]

    coll, dso, c_ratio = _convert(ledger.revenue_w[known], ledger.collections_w[known],
                                  ledger.ar_balance(cutoff), origin, horizon)
    pay, dpo, p_ratio = _convert(ledger.purchases_w[known], ledger.payments_w[known],
                                 ledger.ap_balance(cutoff), origin, horizon)

    out = pd.DataFrame({"collections": coll, "payments": pay})
    out["ocf"] = out["collections"] - out["payments"]
    out.attrs = {"dso": dso, "dpo": dpo, "collection_ratio": c_ratio, "payment_ratio": p_ratio}
    return out
