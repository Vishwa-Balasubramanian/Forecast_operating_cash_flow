"""Pure calculations used by the finance dashboard."""
import pandas as pd

from invoice_ml import _remittance_week
from generate_data import Calendar


def ar_ageing(ledger, asof):
    invoices = ledger.invoices.loc[ledger.invoices.invoice_date <= asof].copy()
    receipts = ledger.receipts.loc[(ledger.receipts.applied_date <= asof) & ledger.receipts.invoice_id.notna()].copy()
    receipts["settled"] = receipts.amount + receipts.discount_taken
    settled = receipts.groupby("invoice_id").settled.sum()
    for frame, date in ((ledger.credit_notes, "credit_note_date"),
                        (ledger.write_offs, "write_off_date")):
        settled = settled.add(frame.loc[frame[date] <= asof].groupby("invoice_id").amount.sum(),
                              fill_value=0)
    return _age_open_invoices(invoices, settled, asof)


def ap_ageing(ledger, asof):
    """Age unpaid operating bills using gross settlements, including withheld tax."""
    bills = ledger.op_sup_invoices
    bills = bills.loc[bills.invoice_date <= asof].copy()
    payments = ledger.op_sup_payments
    settled = payments.loc[payments.payment_date <= asof].groupby("invoice_id").gross_amount.sum()
    return _age_open_invoices(bills, settled, asof)


def _age_open_invoices(invoices, settled, asof):
    invoices["open_amount"] = (invoices.amount - invoices.invoice_id.map(settled).fillna(0)).round(2)
    invoices = invoices.loc[invoices.open_amount > 0].copy()
    days = (asof - invoices.due_date).dt.days
    invoices["bucket"] = pd.cut(days, [-float("inf"), 0, 30, 60, 90, float("inf")],
                                labels=["Current", "1–30", "31–60", "61–90", ">90"])
    return invoices


def collection_follow_up(invoices, asof):
    overdue = invoices.loc[invoices.due_date < asof].copy()
    overdue["days_overdue"] = (asof - overdue.due_date).dt.days
    raised = overdue.dispute_raised_date <= asof
    overdue["dispute"] = overdue.dispute_reason.where(raised, "None recorded")
    return overdue.sort_values(["open_amount", "days_overdue"], ascending=False)


def supplier_run_review(bills, suppliers, asof):
    calendar = Calendar()
    run = calendar.next_run(asof + pd.Timedelta(days=1))
    following = calendar.next_run(run + pd.Timedelta(days=1))
    early = suppliers.loc[suppliers.small_supplier_paid_early, "supplier_id"]
    # A standard bill due before the following run belongs on this run's review list.
    review = bills.loc[(bills.due_date < following) | bills.supplier_id.isin(early)].copy()
    review["run_status"] = "Ready for review"
    review.loc[review.invoice_date + pd.Timedelta(days=3) > run, "run_status"] = "Approval period pending"
    review.loc[~(review.goods_receipt_date <= asof), "run_status"] = "Awaiting goods receipt"
    held = review.hold_flag & ~(review.hold_release_date <= asof)
    review.loc[held, "run_status"] = "On hold · " + review.loc[held, "hold_reason"].fillna("Review required")
    return run, review.sort_values(["due_date", "open_amount"], ascending=[True, False])


def scenario_forecast(details, origin, horizon, customer_id=None,
                      collection_delay=0, supplier_delay=0):
    """Shift expected cash dates, then regroup on the original 13-week horizon."""
    rows = details.copy()
    rows["week_start"] = pd.to_datetime(rows.week_start)
    if customer_id and collection_delay:
        mask = (rows.kind == "collection") & (rows.party_id == customer_id)
        dates = rows.loc[mask, "week_start"] + pd.Timedelta(days=collection_delay)
        rows.loc[mask, "week_start"] = dates - pd.to_timedelta(dates.dt.day_of_week, unit="D")
    if supplier_delay:
        mask = rows.kind == "supplier_payment"
        dates = rows.loc[mask, "week_start"] + pd.Timedelta(days=supplier_delay)
        rows.loc[mask, "week_start"] = dates - pd.to_timedelta(dates.dt.day_of_week, unit="D")
        mask = rows.kind == "future_tds"
        dates = pd.to_datetime(rows.loc[mask, "payment_week"]) + pd.Timedelta(days=supplier_delay)
        dates = dates - pd.to_timedelta(dates.dt.day_of_week, unit="D")
        rows.loc[mask, "week_start"] = dates.map(_remittance_week)
    weeks = pd.date_range(origin, periods=horizon, freq="W-MON")
    collections = rows.loc[rows.kind == "collection"].groupby("week_start").amount.sum().reindex(weeks, fill_value=0)
    payments = rows.loc[rows.kind != "collection"].groupby("week_start").amount.sum().reindex(weeks, fill_value=0)
    result = pd.DataFrame({"collections": collections, "payments": payments})
    result["ocf"] = result.collections - result.payments
    return result


def forecast_band(prediction, bands):
    result = prediction.copy()
    subset = bands.loc[bands.model == "invoice_ml"].set_index(["component", "horizon"])
    lows, highs = [], []
    for horizon, row in enumerate(result.itertuples(), start=1):
        c = subset.loc[("collections", horizon)]
        p = subset.loc[("payments", horizon)]
        lows.append(row.collections * c.p10_ratio - row.payments * p.p90_ratio)
        highs.append(row.collections * c.p90_ratio - row.payments * p.p10_ratio)
    result["low"] = lows
    result["high"] = highs
    return result
