"""Load the generated ledger and answer 'what was known at date X' questions.

All forecasting code goes through this module so that information cut-offs are
handled in one place. Weeks start on Monday; a forecast made at origin `o` may
use only events dated on or before `o - 1 day`.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
WEEK = pd.Timedelta(weeks=1)


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in df.columns:
        if col == "date" or col.endswith("_date"):
            df[col] = pd.to_datetime(df[col])
    return df


def week_start(dates: pd.Series) -> pd.Series:
    """Monday of the week each date falls in."""
    return (dates - pd.to_timedelta(dates.dt.day_of_week, unit="D")).dt.normalize()


def weekly_sum(dates: pd.Series, values: pd.Series, weeks: pd.DatetimeIndex) -> pd.Series:
    mask = dates.notna()
    s = values[mask].groupby(week_start(dates[mask])).sum()
    return s.reindex(weeks, fill_value=0.0).astype(float)


class Ledger:
    def __init__(self, data_dir: Path = DATA_DIR) -> None:
        t = {p.stem: _read(p) for p in data_dir.glob("*.csv")
             if p.stem not in {"monthly_summary", "ocf_reconciliation", "ar_ageing_monthly"}}
        self.customers = t["customers"]
        self.suppliers = t["suppliers"]
        self.invoices = t["customer_invoices"]
        self.receipts = t["customer_receipts"]
        self.credit_notes = t["credit_notes"]
        self.write_offs = t["write_offs"]
        self.sup_invoices = t["supplier_invoices"]
        self.sup_payments = t["supplier_payments"]
        self.tds = t["tds_remittances"]

        self.op_sup_invoices = self.sup_invoices[~self.sup_invoices["is_capex"]]
        self.op_sup_payments = self.sup_payments[~self.sup_payments["is_capex"]]

        # Only complete weeks are used, so the last partial week is dropped.
        end = t["calendar"]["date"].max()
        first = week_start(pd.Series([t["calendar"]["date"].min()])).iloc[0]
        last_full = week_start(pd.Series([end - pd.Timedelta(days=6)])).iloc[0]
        self.weeks = pd.date_range(first, last_full, freq="W-MON")

        w = self.weeks
        self.revenue_w = weekly_sum(self.invoices["invoice_date"], self.invoices["amount"], w)
        self.purchases_w = weekly_sum(self.op_sup_invoices["invoice_date"],
                                      self.op_sup_invoices["amount"], w)
        self.collections_w = weekly_sum(self.receipts["receipt_date"],
                                        self.receipts["amount"], w)
        self.payments_w = (weekly_sum(self.op_sup_payments["payment_date"],
                                      self.op_sup_payments["amount"], w)
                           + weekly_sum(self.tds["remittance_date"], self.tds["amount"], w))

    # ---- actuals -----------------------------------------------------------
    def actuals(self) -> pd.DataFrame:
        """Weekly operating cash: collections, operating supplier payments (incl. TDS)."""
        return pd.DataFrame({"collections": self.collections_w, "payments": self.payments_w,
                             "ocf": self.collections_w - self.payments_w})

    # ---- balances as known at a date -----------------------------------------
    def ar_balance(self, asof: pd.Timestamp) -> float:
        """Gross trade receivables after all events dated on or before `asof`."""
        inv, r = self.invoices, self.receipts
        applied = r[r["applied_date"] <= asof]
        return float(inv.loc[inv["invoice_date"] <= asof, "amount"].sum()
                     - (applied["amount"] + applied["discount_taken"]).sum()
                     - self.credit_notes.loc[self.credit_notes["credit_note_date"] <= asof,
                                             "amount"].sum()
                     - self.write_offs.loc[self.write_offs["write_off_date"] <= asof,
                                           "amount"].sum())

    def ap_balance(self, asof: pd.Timestamp) -> float:
        """Operating trade payables (invoiced, not yet paid) at `asof`."""
        inv, pay = self.op_sup_invoices, self.op_sup_payments
        return float(inv.loc[inv["invoice_date"] <= asof, "amount"].sum()
                     - pay.loc[pay["payment_date"] <= asof, "gross_amount"].sum())
