"""Generate a synthetic invoice-level ledger for a fictional Indian B2B manufacturer.

Usage:
    python src/generate_data.py            # writes CSV files to ./data
    python src/generate_data.py --out dir  # custom output folder

Scope (agreed): operating cash flow = customer collections - operating supplier
payments (incl. TDS remitted on their behalf). Payroll, taxes on income and other
operating costs are deliberately excluded, so the simulated P&L only contains
revenue, credit notes, discounts, COGS, depreciation and bad-debt expense.

Accounting conventions: IAS 7 / Ind AS 7. Capital-goods purchases are investing
cash flows and are excluded from operating cash flow. All amounts are in INR.

The simulation starts six months before the reporting window (burn-in) so that
opening AR/AP balances look like a running business. Rows in the burn-in period
are kept, and flagged in the monthly summary.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
SEED = 42
SIM_START = pd.Timestamp("2021-10-01")   # burn-in start
START = pd.Timestamp("2022-04-01")       # reporting window start (Indian FY)
END = pd.Timestamp("2025-03-31")         # data cut-off: nothing after this is observed
CAL_END = pd.Timestamp("2027-12-31")     # calendar horizon for date rolling

N_CUSTOMERS = 240
N_SUPPLIERS = {"raw_material": 30, "services": 22, "capital_goods": 8}

BASE_DAILY_REVENUE = 1_400_000           # INR per business day in year 1
ANNUAL_GROWTH = 0.10
INVOICES_PER_DAY = 45
SEASONALITY = {1: 1.00, 2: 1.00, 3: 1.15, 4: 0.85, 5: 0.90, 6: 0.95,
               7: 0.95, 8: 1.00, 9: 1.05, 10: 1.10, 11: 1.10, 12: 1.05}
QUARTER_END_MONTHS = (3, 6, 9, 12)
QUARTER_END_PUSH_DAYS = 5                # last N business days of a quarter
QUARTER_END_PUSH_MULT = 1.9
TOP3_REVENUE_SHARE = 0.40                # customer concentration

RM_COST_RATIO = 0.55                     # raw-material cost of goods shipped
SERVICES_COST_RATIO = 0.08               # production services, expensed into COGS
TARGET_DIO_DAYS = 45
OPENING_PPE = 60_000_000
DEPRECIATION_MONTHS = 60

UNAPPLIED_RATE = 0.04                    # receipts arriving without invoice reference
INSTALMENT_RATE = 0.04
DISCOUNT_RATE = 0.02                     # 2/10 net 30
ECL_RATES = {"current": 0.005, "1-30": 0.02, "31-60": 0.06, "61-90": 0.15, "90+": 0.40}

# A large customer is acquired by a slow-paying group: payments slip from this date.
ACQ_CUSTOMER = "C002"
ACQ_DATE = pd.Timestamp("2024-07-01")
ACQ_EXTRA_DELAY = 18

URGENT_PAYMENT_RATE = 0.02
QE_HOLD_PROBABILITY = 0.6                # share of quarters where last run is held
TDS_RATE_SERVICES = 0.02

HOLIDAYS_MD = ["01-26", "03-25", "08-15", "10-02", "11-01", "12-25"]


# --------------------------------------------------------------------------
# Calendar
# --------------------------------------------------------------------------
class Calendar:
    """Business days, holidays and the Tuesday/Friday supplier payment runs."""

    def __init__(self) -> None:
        days = pd.date_range(SIM_START - pd.Timedelta(days=7), CAL_END, freq="D")
        holidays = {pd.Timestamp(f"{y}-{md}")
                    for y in range(days[0].year, CAL_END.year + 1) for md in HOLIDAYS_MD}
        f = pd.DataFrame({"date": days})
        f["weekday"] = f["date"].dt.day_name()
        f["is_holiday"] = f["date"].isin(holidays)
        f["is_business_day"] = (f["date"].dt.day_of_week < 5) & ~f["is_holiday"]
        f["is_payment_run"] = f["is_business_day"] & f["date"].dt.day_of_week.isin([1, 4])
        f["is_quarter_end_push"] = False
        bd = f[f["is_business_day"]]
        for (_, m), grp in bd.groupby([bd["date"].dt.year, bd["date"].dt.month]):
            if m in QUARTER_END_MONTHS:
                f.loc[grp.index[-QUARTER_END_PUSH_DAYS:], "is_quarter_end_push"] = True
        self.frame = f
        self.bdays = f.loc[f["is_business_day"], "date"].to_numpy()
        self.runs = f.loc[f["is_payment_run"], "date"].to_numpy()
        self.push_days = set(f.loc[f["is_quarter_end_push"], "date"])

    @staticmethod
    def _next(arr: np.ndarray, d: pd.Timestamp) -> pd.Timestamp:
        return pd.Timestamp(arr[np.searchsorted(arr, np.datetime64(d), side="left")])

    @staticmethod
    def _prev(arr: np.ndarray, d: pd.Timestamp) -> pd.Timestamp:
        i = np.searchsorted(arr, np.datetime64(d), side="right") - 1
        return pd.Timestamp(arr[max(i, 0)])

    def next_bday(self, d): return self._next(self.bdays, d)
    def next_run(self, d): return self._next(self.runs, d)
    def prev_run(self, d): return self._prev(self.runs, d)

    def business_days(self, start, end):
        return [pd.Timestamp(d) for d in self.bdays if start <= d <= end]


def next_day_of_month(d: pd.Timestamp, day: int) -> pd.Timestamp:
    """Customers who only release payments on a fixed day of the month."""
    if d.day <= day:
        return pd.Timestamp(d.year, d.month, day)
    nxt = d + pd.offsets.MonthBegin(1)
    return pd.Timestamp(nxt.year, nxt.month, day)


def days(n) -> pd.Timedelta:
    return pd.Timedelta(days=int(n))


# --------------------------------------------------------------------------
# Master data
# --------------------------------------------------------------------------
def make_customers(rng: np.random.Generator) -> pd.DataFrame:
    n = N_CUSTOMERS
    seg = rng.choice(["enterprise", "mid_market", "distributor"], n, p=[0.15, 0.45, 0.40])
    seg[:3] = "enterprise"
    mu = {"enterprise": 1.0, "mid_market": 0.0, "distributor": -0.7}
    weight = np.array([rng.lognormal(mu[s], 0.6) for s in seg])
    other = weight[3:].sum()
    top3_total = TOP3_REVENUE_SHARE / (1 - TOP3_REVENUE_SHARE) * other
    weight[:3] = top3_total * np.array([0.45, 0.33, 0.22])
    share = weight / weight.sum()

    rows = []
    annual_revenue = BASE_DAILY_REVENUE * 250
    for i in range(n):
        s = seg[i]
        if s == "enterprise":
            terms = int(rng.choice([45, 60, 90], p=[0.3, 0.5, 0.2]))
            delay_mean, delay_sd = max(0.0, rng.normal(18, 6)), 3.0       # late but reliable
            pay_day = int(rng.choice([10, 15, 25])) if rng.random() < 0.4 else 0
            default_rate, dispute_rate, discount_taker = 0.001, 0.05, False
            size = 3.0
        elif s == "mid_market":
            terms = int(rng.choice([30, 45]))
            delay_mean, delay_sd = max(0.0, rng.normal(6, 5)), 10.0
            pay_day, default_rate, dispute_rate, discount_taker = 0, 0.004, 0.07, False
            size = 1.0
        else:
            terms = 30
            delay_mean, delay_sd = max(0.0, rng.normal(10, 6)), 14.0       # erratic
            pay_day, default_rate, dispute_rate = 0, 0.012, 0.05
            discount_taker = bool(rng.random() < 0.35)
            size = 0.5
        credit_limit = round(share[i] * annual_revenue * (terms + 30) / 365 * 1.5, -5)
        rows.append(dict(
            customer_id=f"C{i + 1:03d}", segment=s, credit_limit=credit_limit,
            payment_terms_days=terms,
            terms_label="2/10 net 30" if discount_taker else f"net {terms}",
            discount_taker=discount_taker, pays_on_day_of_month=pay_day,
            # hidden behaviour parameters (ground truth, not for model features)
            true_delay_mean_days=round(delay_mean, 1), true_delay_sd_days=delay_sd,
            true_default_rate=default_rate, true_dispute_rate=dispute_rate,
            revenue_weight=share[i], invoice_size_factor=size,
        ))
    return pd.DataFrame(rows)


def make_suppliers(rng: np.random.Generator) -> pd.DataFrame:
    rows, k = [], 1
    for cat, n in N_SUPPLIERS.items():
        for j in range(n):
            strategic = cat == "raw_material" and j < 8
            if cat == "raw_material":
                terms = 30 if strategic else int(rng.choice([45, 60]))
                hold_rate = 0.10
            elif cat == "services":
                terms = int(rng.choice([30, 45]))
                hold_rate = 0.05
            else:
                terms, hold_rate = 60, 0.08
            small_paid_early = cat == "services" and rng.random() < 0.3
            rows.append(dict(
                supplier_id=f"S{k:03d}", category=cat, payment_terms_days=terms,
                strategic=strategic, small_supplier_paid_early=small_paid_early,
                tds_rate=TDS_RATE_SERVICES if cat == "services" else 0.0,
                true_hold_rate=hold_rate, weight=rng.lognormal(0, 0.7),
            ))
            k += 1
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Order-to-Cash
# --------------------------------------------------------------------------
def make_customer_invoices(rng, cal: Calendar, customers: pd.DataFrame) -> pd.DataFrame:
    ids = customers["customer_id"].to_numpy()
    size = customers["invoice_size_factor"].to_numpy()
    p = customers["revenue_weight"].to_numpy() / size
    p = p / p.sum()          # frequency so that expected revenue share = revenue_weight
    terms = dict(zip(ids, customers["payment_terms_days"]))

    rows, k = [], 1
    for d in cal.business_days(SIM_START, END):
        years = (d - START).days / 365.25
        f = SEASONALITY[d.month] * (1 + ANNUAL_GROWTH) ** years
        if d in cal.push_days:
            f *= QUARTER_END_PUSH_MULT
        revenue = BASE_DAILY_REVENUE * f * rng.lognormal(0, 0.15)
        n = max(1, rng.poisson(INVOICES_PER_DAY * np.sqrt(f)))
        idx = rng.choice(len(ids), n, p=p)
        raw = rng.gamma(2.0, 1.0, n) * size[idx]
        amounts = np.round(revenue * raw / raw.sum(), 2)
        for i, amt in zip(idx, amounts):
            cid = ids[i]
            rows.append(dict(invoice_id=f"INV{k:06d}", customer_id=cid, invoice_date=d,
                             due_date=d + days(terms[cid]), amount=amt, currency="INR"))
            k += 1
    return pd.DataFrame(rows)


def simulate_collections(rng, cal: Calendar, customers: pd.DataFrame, invoices: pd.DataFrame):
    """Decide how and when each invoice is settled. Events after END are not observed."""
    cust = customers.set_index("customer_id").to_dict("index")
    receipts, credit_notes, write_offs = [], [], []
    disputes = {}   # invoice_id -> (raised_date, reason, amount)
    counters = {"R": 1, "CN": 1, "WO": 1}

    def add_receipt(inv, date, amount, discount, kind):
        if date > END:
            return
        has_ref = rng.random() > UNAPPLIED_RATE
        applied = date if has_ref else cal.next_bday(date + days(rng.integers(2, 13)))
        if applied > END:
            applied = pd.NaT
        receipts.append(dict(
            receipt_id=f"R{counters['R']:07d}", customer_id=inv.customer_id,
            invoice_id=inv.invoice_id if pd.notna(applied) else None,
            receipt_date=date, amount=round(amount, 2), discount_taken=round(discount, 2),
            invoice_ref_on_remittance=has_ref, applied_date=applied, receipt_type=kind))
        counters["R"] += 1

    def add_cn(inv, date, amount, reason):
        if date <= END:
            credit_notes.append(dict(credit_note_id=f"CN{counters['CN']:06d}",
                                     invoice_id=inv.invoice_id, customer_id=inv.customer_id,
                                     credit_note_date=date, amount=round(amount, 2), reason=reason))
            counters["CN"] += 1

    def add_wo(inv, date, amount, reason):
        if date <= END:
            write_offs.append(dict(write_off_id=f"WO{counters['WO']:06d}",
                                   invoice_id=inv.invoice_id, customer_id=inv.customer_id,
                                   write_off_date=date, amount=round(amount, 2), reason=reason))
            counters["WO"] += 1

    for inv in invoices.itertuples(index=False):
        c = cust[inv.customer_id]
        delay = c["true_delay_mean_days"]
        if inv.customer_id == ACQ_CUSTOMER and inv.due_date >= ACQ_DATE:
            delay += ACQ_EXTRA_DELAY
        pay = inv.due_date + days(round(rng.normal(delay, c["true_delay_sd_days"])))
        pay = max(pay, inv.invoice_date + days(3))
        if c["pays_on_day_of_month"]:
            pay = next_day_of_month(pay, c["pays_on_day_of_month"])
        pay = cal.next_bday(pay)

        u = rng.random()
        p_default, p_dispute = c["true_default_rate"], c["true_dispute_rate"]
        if u < p_default:                                    # never paid
            add_wo(inv, cal.next_bday(inv.due_date + days(180)), inv.amount, "customer default")
        elif u < p_default + p_dispute:                      # short-pay and dispute
            disp_amt = round(inv.amount * rng.uniform(0.05, 0.30), 2)
            reason = rng.choice(["damaged goods", "pricing error", "short delivery",
                                 "late-delivery penalty", "promotional allowance"])
            raised = inv.invoice_date + days(rng.integers(5, 21))
            if raised <= END:
                disputes[inv.invoice_id] = (raised, reason, disp_amt)
            add_receipt(inv, cal.next_bday(pay + days(rng.integers(0, 11))),
                        inv.amount - disp_amt, 0.0, "short_payment")
            resolved = cal.next_bday(pay + days(rng.integers(20, 91)))
            r = rng.random()
            if r < 0.4:
                add_cn(inv, resolved, disp_amt, f"dispute: {reason}")
            elif r < 0.7:
                add_receipt(inv, resolved, disp_amt, 0.0, "dispute_recovery")
            else:
                add_wo(inv, resolved, disp_amt, f"dispute: {reason}")
        elif u < p_default + p_dispute + INSTALMENT_RATE:    # paid in two parts
            first = round(inv.amount * rng.uniform(0.4, 0.8), 2)
            add_receipt(inv, pay, first, 0.0, "partial")
            add_receipt(inv, cal.next_bday(pay + days(rng.integers(15, 46))),
                        inv.amount - first, 0.0, "partial")
        elif c["discount_taker"] and rng.random() < 0.7:      # early, 2% discount
            early = cal.next_bday(inv.invoice_date + days(rng.integers(4, 10)))
            cash = round(inv.amount * (1 - DISCOUNT_RATE), 2)
            add_receipt(inv, early, cash, inv.amount - cash, "full_with_discount")
        else:
            add_receipt(inv, pay, inv.amount, 0.0, "full")

    inv = invoices.copy()
    inv["disputed"] = inv["invoice_id"].isin(disputes)
    inv["dispute_raised_date"] = inv["invoice_id"].map(lambda i: disputes.get(i, (pd.NaT,))[0])
    inv["dispute_reason"] = inv["invoice_id"].map(lambda i: disputes.get(i, (None, None))[1])
    inv["disputed_amount"] = inv["invoice_id"].map(lambda i: disputes.get(i, (0, 0, 0.0))[2])
    return inv, pd.DataFrame(receipts), pd.DataFrame(credit_notes), pd.DataFrame(write_offs)


# --------------------------------------------------------------------------
# Procure-to-Pay
# --------------------------------------------------------------------------
def make_purchase_orders(rng, cal: Calendar, suppliers: pd.DataFrame, invoices: pd.DataFrame):
    """Raw materials follow an inventory policy; services track activity; capex is lumpy."""
    by_cat = {c: g for c, g in suppliers.groupby("category")}

    def pick(cat, n):
        g = by_cat[cat]
        w = g["weight"].to_numpy()
        return rng.choice(g["supplier_id"].to_numpy(), n, p=w / w.sum())

    rev_daily = invoices.groupby("invoice_date")["amount"].sum()
    rev_weekly = rev_daily.resample("W-MON", label="left", closed="left").sum()
    cons_weekly = rev_weekly * RM_COST_RATIO

    expected_weekly_cons = BASE_DAILY_REVENUE * RM_COST_RATIO * 5
    opening_inventory = TARGET_DIO_DAYS / 7 * expected_weekly_cons
    position = opening_inventory
    cons_hist = [expected_weekly_cons] * 4
    rev_hist = [BASE_DAILY_REVENUE * 5] * 4

    rows, k = [], 1

    def add_po(supplier_id, cat, po_date, gr_date, amount):
        nonlocal k
        rows.append(dict(po_id=f"PO{k:06d}", supplier_id=supplier_id, category=cat,
                         po_date=po_date, goods_receipt_date=gr_date, amount=round(amount, 2)))
        k += 1

    for week, cons in cons_weekly.items():
        avg_cons = float(np.mean(cons_hist[-4:]))
        target = TARGET_DIO_DAYS / 7 * avg_cons
        order = max(0.0, avg_cons + 0.3 * (target - position)) * rng.lognormal(0, 0.05)
        position += order - cons
        cons_hist.append(cons)
        n = rng.poisson(6) + 1
        split = rng.dirichlet(np.ones(n)) * order
        for sid, amt in zip(pick("raw_material", n), split):
            po = cal.next_bday(week + days(rng.integers(0, 5)))
            add_po(sid, "raw_material", po, cal.next_bday(po + days(rng.integers(3, 15))), amt)

        svc = SERVICES_COST_RATIO * float(np.mean(rev_hist[-4:])) * rng.lognormal(0, 0.1)
        rev_hist.append(rev_weekly[week])
        n = rng.poisson(4) + 1
        split = rng.dirichlet(np.ones(n)) * svc
        for sid, amt in zip(pick("services", n), split):
            po = cal.next_bday(week + days(rng.integers(0, 5)))
            add_po(sid, "services", po, po + days(rng.integers(0, 10)), amt)

    for q in pd.date_range(SIM_START, END, freq="QS"):
        for sid in pick("capital_goods", int(rng.integers(1, 4))):
            po = cal.next_bday(q + days(rng.integers(0, 80)))
            add_po(sid, "capital_goods", po, po + days(rng.integers(20, 61)),
                   rng.uniform(2e6, 15e6))

    pos = pd.DataFrame(rows)
    pos = pos[pos["goods_receipt_date"] <= END].reset_index(drop=True)
    return pos, opening_inventory


def simulate_payables(rng, cal: Calendar, suppliers: pd.DataFrame, pos: pd.DataFrame):
    sup = suppliers.set_index("supplier_id").to_dict("index")
    quarters = pd.period_range(SIM_START, CAL_END, freq="Q")
    held_quarters = {q for q in quarters if rng.random() < QE_HOLD_PROBABILITY}

    invoices, payments = [], []
    for k, po in enumerate(pos.itertuples(index=False), start=1):
        s = sup[po.supplier_id]
        gr = po.goods_receipt_date
        if po.category == "raw_material" and rng.random() < 0.15:
            inv_date = gr - days(rng.integers(1, 8))                 # invoice before goods
        elif po.category == "services":
            inv_date = gr + days(rng.integers(5, 26))                # accrual period
        else:
            inv_date = gr + days(max(0, round(rng.normal(4, 6))))
        if inv_date > END:
            continue                                                 # sits in GR/IR at cut-off
        due = inv_date + days(s["payment_terms_days"])

        on_hold = rng.random() < s["true_hold_rate"]
        hold_reason = rng.choice(["price mismatch", "quantity mismatch"]) if on_hold else None
        release = max(gr, inv_date) + days(rng.integers(5, 41)) if on_hold else pd.NaT
        earliest = max(inv_date + days(3), gr)                      # approval + 3-way match
        if on_hold:
            earliest = max(earliest, release)

        inv_id = f"SI{k:06d}"
        invoices.append(dict(
            invoice_id=inv_id, supplier_id=po.supplier_id, po_id=po.po_id,
            category=po.category, is_capex=po.category == "capital_goods",
            goods_receipt_date=gr, invoice_date=inv_date, due_date=due,
            amount=po.amount, hold_flag=on_hold, hold_reason=hold_reason,
            hold_release_date=release if on_hold and release <= END else pd.NaT))

        qe_deferred = False
        if rng.random() < URGENT_PAYMENT_RATE:
            pay_date, run_type = cal.next_bday(max(earliest, due - days(2))), "urgent_manual"
        else:
            run_type = "scheduled"
            if s["small_supplier_paid_early"]:
                pay_date = cal.next_run(earliest)
            else:
                pay_date = cal.prev_run(due)
                if pay_date < earliest:
                    pay_date = cal.next_run(earliest)
            if (pay_date.month in QUARTER_END_MONTHS and pay_date.day >= 25
                    and pay_date.to_period("Q") in held_quarters):
                pay_date = cal.next_run(pay_date + pd.offsets.MonthBegin(1))
                qe_deferred = True
        if pay_date > END:
            continue
        tds = round(po.amount * s["tds_rate"], 2)
        payments.append(dict(
            payment_id=f"P{k:06d}", invoice_id=inv_id, supplier_id=po.supplier_id,
            payment_date=pay_date, gross_amount=po.amount, tds_withheld=tds,
            amount=round(po.amount - tds, 2), run_type=run_type,
            quarter_end_deferred=qe_deferred, is_capex=po.category == "capital_goods"))

    payments = pd.DataFrame(payments)
    tds = (payments[payments["tds_withheld"] > 0]
           .groupby(payments["payment_date"].dt.to_period("M"))["tds_withheld"].sum())
    remits = []
    for period, amt in tds.items():
        d = cal.next_bday(pd.Timestamp(period.year, period.month, 1) + pd.offsets.MonthBegin(1)
                          + days(6))                                 # 7th of next month
        if d <= END:
            remits.append(dict(tds_period=str(period), remittance_date=d, amount=round(amt, 2)))

    held = pd.DataFrame({"quarter": sorted(str(q) for q in held_quarters
                                           if q.start_time <= END)})
    return pd.DataFrame(invoices), payments, pd.DataFrame(remits), held


# --------------------------------------------------------------------------
# Monthly summary and reconciliation
# --------------------------------------------------------------------------
def _by_month(dates: pd.Series, values: pd.Series, months: pd.PeriodIndex) -> pd.Series:
    mask = dates.notna()
    s = values[mask].groupby(dates[mask].dt.to_period("M")).sum()
    return s.reindex(months, fill_value=0.0)


def ageing_bucket(days_past_due: pd.Series) -> pd.Series:
    return pd.cut(days_past_due, [-np.inf, 0, 30, 60, 90, np.inf],
                  labels=list(ECL_RATES)).astype(str)


def ar_ledger_events(invoices, receipts, credit_notes, write_offs) -> pd.DataFrame:
    applied = receipts[receipts["applied_date"].notna()]
    parts = [
        pd.DataFrame({"invoice_id": invoices["invoice_id"], "date": invoices["invoice_date"],
                      "delta": invoices["amount"]}),
        pd.DataFrame({"invoice_id": applied["invoice_id"], "date": applied["applied_date"],
                      "delta": -(applied["amount"] + applied["discount_taken"])}),
    ]
    if len(credit_notes):
        parts.append(pd.DataFrame({"invoice_id": credit_notes["invoice_id"],
                                   "date": credit_notes["credit_note_date"],
                                   "delta": -credit_notes["amount"]}))
    if len(write_offs):
        parts.append(pd.DataFrame({"invoice_id": write_offs["invoice_id"],
                                   "date": write_offs["write_off_date"],
                                   "delta": -write_offs["amount"]}))
    return pd.concat(parts, ignore_index=True)


def ar_ageing_by_month(invoices, events, months) -> pd.DataFrame:
    due = invoices.set_index("invoice_id")["due_date"]
    out = []
    for m in months:
        me = m.to_timestamp(how="end").normalize()
        open_amt = events[events["date"] <= me].groupby("invoice_id")["delta"].sum()
        open_amt = open_amt[open_amt > 0.005]
        bucket = ageing_bucket((me - due.reindex(open_amt.index)).dt.days)
        row = open_amt.groupby(bucket).sum().reindex(list(ECL_RATES), fill_value=0.0)
        out.append({"month": m, **row.to_dict()})
    return pd.DataFrame(out).set_index("month")


def build_monthly(invoices, receipts, credit_notes, write_offs, pos, sup_inv, payments,
                  remits, opening_inventory):
    months = pd.period_range(SIM_START, END, freq="M")
    bm = lambda d, v: _by_month(d, v, months)

    # --- Order-to-Cash -----------------------------------------------------
    revenue = bm(invoices["invoice_date"], invoices["amount"])
    cn = bm(credit_notes["credit_note_date"], credit_notes["amount"])
    wo = bm(write_offs["write_off_date"], write_offs["amount"])
    discounts = bm(receipts["applied_date"], receipts["discount_taken"])
    cash_applied = bm(receipts["applied_date"], receipts["amount"])
    cash_received = bm(receipts["receipt_date"], receipts["amount"])

    ar = (revenue - cn - cash_applied - discounts - wo).cumsum()
    unapplied = (cash_received - cash_applied).cumsum()
    events = ar_ledger_events(invoices, receipts, credit_notes, write_offs)
    ageing = ar_ageing_by_month(invoices, events, months)
    provision = sum(ageing[b] * r for b, r in ECL_RATES.items())
    d_provision = provision.diff().fillna(provision)
    bad_debt_expense = wo + d_provision

    # --- Procure-to-Pay ----------------------------------------------------
    op_po = pos[pos["category"] != "capital_goods"]
    rm_po = pos[pos["category"] == "raw_material"]
    svc_po = pos[pos["category"] == "services"]
    capex_po = pos[pos["category"] == "capital_goods"]
    op_inv = sup_inv[~sup_inv["is_capex"]]
    op_pay = payments[~payments["is_capex"]]
    capex_pay = payments[payments["is_capex"]]

    gr_operating = bm(op_po["goods_receipt_date"], op_po["amount"])
    rm_receipts = bm(rm_po["goods_receipt_date"], rm_po["amount"])
    services_expense = bm(svc_po["goods_receipt_date"], svc_po["amount"])
    consumption = revenue * RM_COST_RATIO
    cogs = consumption + services_expense
    inventory = opening_inventory + (rm_receipts - consumption).cumsum()

    invoiced_op = bm(op_inv["invoice_date"], op_inv["amount"])
    settled_op = bm(op_pay["payment_date"], op_pay["gross_amount"])
    paid_op_cash = bm(op_pay["payment_date"], op_pay["amount"])
    tds_withheld = bm(op_pay["payment_date"], op_pay["tds_withheld"])
    tds_remitted = bm(remits["remittance_date"], remits["amount"]) if len(remits) else 0 * revenue
    ap = (invoiced_op - settled_op).cumsum()
    grir = (gr_operating - invoiced_op).cumsum()
    tds_payable = (tds_withheld - tds_remitted).cumsum()

    capex_gr = bm(capex_po["goods_receipt_date"], capex_po["amount"])
    capex_paid = bm(capex_pay["payment_date"], capex_pay["amount"])
    ppe_gross = OPENING_PPE + capex_gr.cumsum()
    depreciation = (OPENING_PPE + capex_gr.cumsum().shift(1, fill_value=0.0)) / DEPRECIATION_MONTHS

    # --- Profit and the two cash-flow views ----------------------------------
    net_profit = revenue - cn - discounts - cogs - depreciation - bad_debt_expense
    delta = lambda s, opening=0.0: s.diff().fillna(s.iloc[0] - opening)

    recon = pd.DataFrame({
        "net_profit": net_profit,
        "add_depreciation": depreciation,
        "add_increase_in_provision": d_provision,
        "less_increase_in_ar": -delta(ar),
        "add_increase_in_unapplied_cash": delta(unapplied),
        "less_increase_in_inventory": -delta(inventory, opening_inventory),
        "add_increase_in_ap": delta(ap),
        "add_increase_in_grir_accrual": delta(grir),
        "add_increase_in_tds_payable": delta(tds_payable),
    })
    recon["ocf_indirect"] = recon.sum(axis=1)
    recon["cash_from_customers"] = cash_received
    recon["cash_paid_to_suppliers"] = -paid_op_cash
    recon["tds_remitted"] = -tds_remitted
    recon["ocf_direct"] = cash_received - paid_op_cash - tds_remitted
    recon["difference"] = (recon["ocf_indirect"] - recon["ocf_direct"]).round(2)

    days_in = pd.Series(months.days_in_month, index=months)
    summary = pd.DataFrame({
        "burn_in": months < START.to_period("M"),
        "revenue": revenue, "credit_notes": cn, "discounts": discounts, "cogs": cogs,
        "depreciation": depreciation, "write_offs": wo, "bad_debt_expense": bad_debt_expense,
        "net_profit": net_profit,
        "ar_gross": ar, "bad_debt_provision": provision, "unapplied_cash": unapplied,
        "inventory": inventory, "ap_operating": ap, "grir_accrual": grir,
        "tds_payable": tds_payable, "ppe_gross": ppe_gross,
        "ocf_direct": recon["ocf_direct"], "ocf_indirect": recon["ocf_indirect"],
        "capex_paid_investing": -capex_paid,
        "dso_days": ar / revenue * days_in,
        "dpo_days": ap / cogs * days_in,
        "dio_days": inventory / cogs * days_in,
    })
    summary["ccc_days"] = summary["dso_days"] + summary["dio_days"] - summary["dpo_days"]
    for frame in (summary, recon, ageing):
        frame.index = frame.index.astype(str)
        frame.index.name = "month"
    return summary.round(2), recon.round(2), ageing.round(2)


def build_weekly_cash(receipts, payments, remits) -> pd.DataFrame:
    """Weekly actuals (Monday-start weeks): the target series for the 13-week forecast."""
    col = receipts.set_index("receipt_date")["amount"].resample("W-MON", label="left",
                                                                closed="left").sum()
    op = payments[~payments["is_capex"]]
    pay = op.set_index("payment_date")["amount"].resample("W-MON", label="left",
                                                          closed="left").sum()
    tds = (remits.set_index("remittance_date")["amount"]
           .resample("W-MON", label="left", closed="left").sum()) if len(remits) else None
    w = pd.DataFrame({"collections": col, "supplier_payments": pay}).fillna(0.0)
    w["tds_remitted"] = tds.reindex(w.index, fill_value=0.0) if tds is not None else 0.0
    w["operating_cash_flow"] = w["collections"] - w["supplier_payments"] - w["tds_remitted"]
    w.index.name = "week_start"
    return w.round(2)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main(out_dir: Path, seed: int = SEED) -> None:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    cal = Calendar()

    customers = make_customers(rng)
    suppliers = make_suppliers(rng)
    invoices = make_customer_invoices(rng, cal, customers)
    invoices, receipts, credit_notes, write_offs = simulate_collections(rng, cal, customers,
                                                                        invoices)
    pos, opening_inventory = make_purchase_orders(rng, cal, suppliers, invoices)
    sup_inv, payments, remits, held = simulate_payables(rng, cal, suppliers, pos)
    summary, recon, ageing = build_monthly(invoices, receipts, credit_notes, write_offs, pos,
                                           sup_inv, payments, remits, opening_inventory)
    weekly = build_weekly_cash(receipts, payments, remits)

    scenario = pd.DataFrame([
        dict(event="customer acquired by slow payer", detail=ACQ_CUSTOMER,
             effective=ACQ_DATE.date(), effect=f"+{ACQ_EXTRA_DELAY} days payment delay"),
        *[dict(event="quarter-end payment run held", detail=q, effective=None,
               effect="last run of quarter moved to first run of next quarter")
          for q in held["quarter"]],
    ])

    cal_frame = cal.frame[(cal.frame["date"] >= SIM_START) & (cal.frame["date"] <= END)]
    tables = {
        "calendar": cal_frame, "customers": customers, "suppliers": suppliers,
        "customer_invoices": invoices, "customer_receipts": receipts,
        "credit_notes": credit_notes, "write_offs": write_offs,
        "purchase_orders": pos, "supplier_invoices": sup_inv, "supplier_payments": payments,
        "tds_remittances": remits, "scenario_events": scenario,
    }
    for name, df in tables.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)
    summary.to_csv(out_dir / "monthly_summary.csv")
    recon.to_csv(out_dir / "ocf_reconciliation.csv")
    ageing.to_csv(out_dir / "ar_ageing_monthly.csv")
    weekly.to_csv(out_dir / "weekly_cash.csv")

    print(f"Wrote data to {out_dir.resolve()}")
    for name, df in tables.items():
        print(f"  {name:<20} {len(df):>8,} rows")
    print(f"  Max |indirect - direct| OCF difference: {recon['difference'].abs().max():,.2f} INR")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    main(args.out, args.seed)
