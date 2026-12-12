"""Invoice-level weekly cash forecasts using gradient-boosted payment hazards.

Each training example is an invoice still open at the start of a week. Its label
is the fraction of that open balance settled in the following seven days. The
same feature construction is used for training and forward prediction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from baseline import YEAR
from ledger import WEEK, Ledger

FEATURES = [
    "party_id", "segment", "amount", "open_amount", "age_days",
    "days_to_due", "terms_days", "month", "quarter_end", "prior_delay",
    "prior_receipts", "disputed", "hold_active", "strategic",
]
CAT_FEATURES = ["party_id", "segment"]
TRAIN_EVERY_WEEKS = 4
MAX_TRAIN_WEEKS = 104
ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
MODEL_SIDES = ("customer", "supplier")
DATA_FILES = (
    "customers.csv", "customer_invoices.csv", "customer_receipts.csv",
    "credit_notes.csv", "write_offs.csv", "suppliers.csv",
    "supplier_invoices.csv", "supplier_payments.csv", "tds_remittances.csv",
)


def _events(ledger: Ledger, side: str) -> pd.DataFrame:
    if side == "customer":
        paid = ledger.receipts[ledger.receipts["invoice_id"].notna()]
        parts = [
            paid[["invoice_id", "receipt_date", "amount"]].rename(columns={"receipt_date": "date"})
            .assign(cash=lambda d: d["amount"], settled=lambda d: d["amount"]),
        ]
        parts[0]["settled"] += paid["discount_taken"].to_numpy()
        for frame, date in ((ledger.credit_notes, "credit_note_date"),
                            (ledger.write_offs, "write_off_date")):
            parts.append(frame[["invoice_id", date, "amount"]]
                         .rename(columns={date: "date"})
                         .assign(cash=0.0, settled=lambda d: d["amount"]))
        return pd.concat([p[["invoice_id", "date", "cash", "settled"]] for p in parts],
                         ignore_index=True)
    paid = ledger.op_sup_payments
    return paid[["invoice_id", "payment_date", "gross_amount"]].rename(
        columns={"payment_date": "date", "gross_amount": "settled"}).assign(
            cash=lambda d: d["settled"])


def _base(ledger: Ledger, side: str) -> pd.DataFrame:
    if side == "customer":
        invoices = ledger.invoices.merge(
            ledger.customers[["customer_id", "segment", "payment_terms_days"]],
            on="customer_id", how="left")
        invoices = invoices.rename(columns={"customer_id": "party_id"})
        invoices["strategic"] = 0
    else:
        invoices = ledger.op_sup_invoices.merge(
            ledger.suppliers[["supplier_id", "strategic"]],
            on="supplier_id", how="left")
        invoices = invoices.rename(columns={"supplier_id": "party_id"})
        invoices["segment"] = invoices["category"]
        invoices["payment_terms_days"] = (invoices["due_date"] - invoices["invoice_date"]).dt.days
    return invoices


def snapshot(ledger: Ledger, side: str, asof: pd.Timestamp,
             base: pd.DataFrame | None = None, events: pd.DataFrame | None = None,
             with_label: bool = False) -> pd.DataFrame:
    """One row per open invoice at `asof`, with an optional next-week cash label."""
    base = _base(ledger, side) if base is None else base
    events = _events(ledger, side) if events is None else events
    rows = base.loc[base["invoice_date"] < asof].copy()
    past = events.loc[events["date"] < asof]
    totals = past.groupby("invoice_id")["settled"].sum()
    rows["open_amount"] = (rows["amount"] - rows["invoice_id"].map(totals).fillna(0).astype(float)).clip(lower=0)
    rows = rows.loc[rows["open_amount"] > 0.01].copy()
    rows["age_days"] = (asof - rows["invoice_date"]).dt.days
    rows["days_to_due"] = (rows["due_date"] - asof).dt.days
    rows["terms_days"] = rows["payment_terms_days"]
    rows["month"] = asof.month
    rows["quarter_end"] = int(asof.month in (3, 6, 9, 12) and asof.day >= 20)

    # Historical timing is measured from receipts known by this date. Hidden
    # simulation parameters (true_*) and future settlement dates are excluded.
    history = past.merge(base[["invoice_id", "party_id", "due_date"]], on="invoice_id")
    history["lateness"] = (history["date"] - history["due_date"]).dt.days
    history = history.loc[history["cash"] > 0]
    by_party = history.groupby("party_id")["lateness"].agg(["mean", "count"])
    rows["prior_delay"] = rows["party_id"].map(by_party["mean"]).fillna(0).astype(float)
    rows["prior_receipts"] = rows["party_id"].map(by_party["count"]).fillna(0).astype(float)

    if side == "customer":
        rows["disputed"] = (rows["dispute_raised_date"].notna()
                            & (rows["dispute_raised_date"] < asof)).astype(int)
        rows["hold_active"] = 0
    else:
        rows["disputed"] = 0
        rows["hold_active"] = (rows["hold_flag"].astype(bool)
                               & (rows["hold_release_date"].isna()
                                  | (rows["hold_release_date"] >= asof))).astype(int)
        # An invoice cannot pass the three-way match before goods arrive.
        rows["hold_active"] |= (rows["goods_receipt_date"] >= asof).astype(int)
    rows["strategic"] = rows["strategic"].astype(int)

    if with_label:
        next_week = events.loc[(events["date"] >= asof) & (events["date"] < asof + WEEK)]
        cash = next_week.groupby("invoice_id")["cash"].sum()
        rows["cash_label"] = rows["invoice_id"].map(cash).fillna(0).astype(float)
        rows["fraction_label"] = (rows["cash_label"] / rows["open_amount"]).clip(0, 1)
    return rows


def training_rows(ledger: Ledger, side: str, origin: pd.Timestamp) -> pd.DataFrame:
    """Build historic snapshots whose full seven-day label predates origin."""
    base, events = _base(ledger, side), _events(ledger, side)
    earliest = max(ledger.weeks[0] + WEEK, origin - MAX_TRAIN_WEEKS * WEEK)
    dates = pd.date_range(earliest, origin - WEEK, freq=f"{TRAIN_EVERY_WEEKS}W-MON")
    parts = [snapshot(ledger, side, date, base, events, with_label=True) for date in dates]
    return pd.concat(parts, ignore_index=True)


def _fit(rows: pd.DataFrame) -> lgb.LGBMRegressor:
    x = rows[FEATURES].copy()
    for col in CAT_FEATURES:
        x[col] = x[col].astype("category")
    model = lgb.LGBMRegressor(
        n_estimators=130, max_depth=5, num_leaves=18, learning_rate=0.05,
        min_child_samples=80, reg_lambda=5.0, verbosity=-1, n_jobs=4,
    )
    model.fit(x, rows["fraction_label"], sample_weight=rows["open_amount"],
              categorical_feature=CAT_FEATURES)
    return model


def _predict(model: lgb.LGBMRegressor, rows: pd.DataFrame) -> np.ndarray:
    x = rows[FEATURES].copy()
    for col in CAT_FEATURES:
        x[col] = x[col].astype("category")
    return np.clip(model.predict(x), 0, 1)


def _future_invoices(ledger: Ledger, side: str, origin: pd.Timestamp,
                     horizon: int) -> pd.DataFrame:
    """Prior-year invoice cohorts shifted by 364 days and scaled for growth."""
    base = _base(ledger, side)
    hist = ledger.revenue_w if side == "customer" else ledger.purchases_w
    cutoff = hist.index[hist.index < origin]
    growth = hist[cutoff].iloc[-13:].sum() / hist.reindex(cutoff[-13:] - YEAR).sum()
    growth = float(np.clip(growth, 0.7, 1.5))
    dates = base["invoice_date"] + YEAR
    future = base.loc[(dates >= origin) & (dates < origin + horizon * WEEK)].copy()
    for col in ("invoice_date", "due_date", "goods_receipt_date", "dispute_raised_date", "hold_release_date"):
        if col in future:
            future[col] = future[col] + YEAR
    future["amount"] *= growth
    # Future disputes and holds are unknown at the origin.
    if side == "customer":
        future["dispute_raised_date"] = pd.NaT
    else:
        future["hold_flag"] = False
        future["hold_release_date"] = pd.NaT
    future["invoice_id"] = "F-" + future["invoice_id"]
    return future


def _remittance_week(payment_week: pd.Timestamp) -> pd.Timestamp:
    """Approximate the remittance week from the next month's 7th calendar day."""
    next_month = payment_week + pd.offsets.MonthBegin(1)
    seventh = next_month + pd.Timedelta(days=6)
    while seventh.day_of_week >= 5:
        seventh += pd.Timedelta(days=1)
    return seventh - pd.Timedelta(days=seventh.day_of_week)


def _forecast_side(ledger: Ledger, side: str, origin: pd.Timestamp,
                   horizon: int, model: lgb.LGBMRegressor | None = None,
                   detail_rows: list[dict] | None = None) -> pd.Series:
    if model is None:
        model = _fit(training_rows(ledger, side, origin))
    known_invoices = _base(ledger, side)
    known_invoices = known_invoices.loc[known_invoices["invoice_date"] < origin]
    base = pd.concat([known_invoices, _future_invoices(ledger, side, origin, horizon)],
                     ignore_index=True)
    past_events = _events(ledger, side)
    past_events = past_events.loc[past_events["date"] < origin]
    cash = pd.Series(0.0, index=pd.date_range(origin, periods=horizon, freq="W-MON"))
    withholding = pd.Series(0.0, index=cash.index)
    if side == "supplier":
        # Withholding from past payments remains a known future cash obligation.
        prior = ledger.op_sup_payments.loc[ledger.op_sup_payments["payment_date"] < origin]
        for payment in prior.itertuples(index=False):
            remittance_week = _remittance_week(payment.payment_date)
            if remittance_week in withholding.index and payment.tds_withheld:
                withholding.at[remittance_week] += payment.tds_withheld
                if detail_rows is not None:
                    detail_rows.append(dict(week_start=remittance_week, party_id=payment.supplier_id,
                                            invoice_id=payment.invoice_id, amount=payment.tds_withheld,
                                            kind="prior_tds"))
        supplier_tds = ledger.suppliers.set_index("supplier_id")["tds_rate"]
    remaining = pd.Series(dtype=float)
    for week in cash.index:
        open_rows = snapshot(ledger, side, week, base, past_events)
        # Retain zero balances too. Dropping a settled invoice from this state
        # would resurrect its original ledger balance in a later week.
        open_rows["open_amount"] = open_rows["invoice_id"].map(remaining).fillna(
            open_rows["open_amount"])
        open_rows = open_rows.loc[open_rows["open_amount"] > 0.01].copy()
        if open_rows.empty:
            continue
        expected = open_rows["open_amount"].to_numpy() * _predict(model, open_rows)
        if side == "supplier":
            # Standard suppliers are paid on the last run before their due date.
            # A blocked bill or unreceived delivery cannot be paid yet.
            early = open_rows["party_id"].map(
                ledger.suppliers.set_index("supplier_id")["small_supplier_paid_early"]
            ).fillna(False).to_numpy(dtype=bool)
            eligible = (open_rows["days_to_due"].to_numpy() <= 7) | early
            expected *= eligible * (1 - open_rows["hold_active"].to_numpy())
            withheld = expected * open_rows["party_id"].map(supplier_tds).to_numpy()
            remit_week = _remittance_week(week)
            if remit_week in withholding.index:
                withholding.at[remit_week] += withheld.sum()
                if detail_rows is not None:
                    for row, amount in zip(open_rows.itertuples(index=False), withheld):
                        if amount > 0:
                            detail_rows.append(dict(week_start=remit_week, party_id=row.party_id,
                                                    invoice_id=row.invoice_id, amount=amount, kind="future_tds",
                                                    payment_week=week))
            cash.at[week] = (expected - withheld).sum()
            if detail_rows is not None:
                for row, amount in zip(open_rows.itertuples(index=False), expected - withheld):
                    if amount > 0:
                        detail_rows.append(dict(week_start=week, party_id=row.party_id,
                                                invoice_id=row.invoice_id, amount=amount,
                                                kind="supplier_payment"))
        else:
            cash.at[week] = expected.sum()
            if detail_rows is not None:
                for row, amount in zip(open_rows.itertuples(index=False), expected):
                    if amount > 0:
                        detail_rows.append(dict(week_start=week, party_id=row.party_id,
                                                invoice_id=row.invoice_id, amount=amount, kind="collection"))
        updated = pd.Series(open_rows["open_amount"].to_numpy() - expected,
                            index=open_rows["invoice_id"])
        remaining = pd.concat([remaining.loc[~remaining.index.isin(updated.index)], updated])
    if side == "supplier":
        cash += withholding
    return cash


def forecast(ledger: Ledger, origin: pd.Timestamp, horizon: int = 13,
             models: dict[str, lgb.LGBMRegressor] | None = None) -> pd.DataFrame:
    """Return the same three weekly components as the ratio baseline."""
    collections = _forecast_side(ledger, "customer", origin, horizon,
                                 None if models is None else models["customer"])
    payments = _forecast_side(ledger, "supplier", origin, horizon,
                              None if models is None else models["supplier"])
    result = pd.DataFrame({"collections": collections, "payments": payments})
    result["ocf"] = result["collections"] - result["payments"]
    return result


def forecast_details(ledger: Ledger, origin: pd.Timestamp, horizon: int = 13,
                     models: dict[str, lgb.LGBMRegressor] | None = None) -> pd.DataFrame:
    """Invoice-level expected cash, including supplier tax remittances."""
    rows: list[dict] = []
    for side in MODEL_SIDES:
        _forecast_side(ledger, side, origin, horizon,
                       None if models is None else models[side], rows)
    return pd.DataFrame(rows)


def feature_importance(ledger: Ledger, side: str, origin: pd.Timestamp) -> pd.DataFrame:
    """Show which features the fitted trees split on most often."""
    model = _fit(training_rows(ledger, side, origin))
    return (pd.DataFrame({"feature": FEATURES, "split_count": model.feature_importances_})
            .sort_values("split_count", ascending=False).reset_index(drop=True))


def data_fingerprint(data_dir: Path) -> str:
    """Detect when the source ledger changes after model training."""
    digest = hashlib.sha256()
    for name in DATA_FILES:
        path = data_dir / name
        digest.update(name.encode("utf-8"))
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def save_models(ledger: Ledger, origin: pd.Timestamp,
                model_dir: Path = MODEL_DIR) -> dict[str, lgb.LGBMRegressor]:
    """Train each side once and persist models with their data and origin."""
    models = {side: _fit(training_rows(ledger, side, origin)) for side in MODEL_SIDES}
    model_dir.mkdir(parents=True, exist_ok=True)
    for side, model in models.items():
        staged = model_dir / f"{side}.joblib.tmp"
        joblib.dump(model, staged)
        staged.replace(model_dir / f"{side}.joblib")
    metadata = {
        "origin": origin.strftime("%Y-%m-%d"),
        "data_fingerprint": data_fingerprint(ROOT / "data"),
        "features": FEATURES,
        "lightgbm_version": lgb.__version__,
    }
    staged_metadata = model_dir / "metadata.json.tmp"
    staged_metadata.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    staged_metadata.replace(model_dir / "metadata.json")
    return models


def load_models(origin: pd.Timestamp, model_dir: Path = MODEL_DIR,
                data_dir: Path = ROOT / "data") -> dict[str, lgb.LGBMRegressor]:
    """Load only models trained for this origin and unchanged ledger."""
    metadata_path = model_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError("Saved models missing. Run: python src/invoice_ml.py --save-models")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata["origin"] != origin.strftime("%Y-%m-%d"):
        raise ValueError(f"Saved models use {metadata['origin']}; requested {origin:%Y-%m-%d}. Retrain for this origin.")
    if metadata["features"] != FEATURES or metadata["lightgbm_version"] != lgb.__version__:
        raise ValueError("Model features or LightGBM version changed. Retrain the saved models.")
    if metadata["data_fingerprint"] != data_fingerprint(data_dir):
        raise ValueError("The ledger changed since model training. Retrain the saved models.")
    return {side: joblib.load(model_dir / f"{side}.joblib") for side in MODEL_SIDES}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Forecast invoice cash and inspect model drivers")
    parser.add_argument("--origin", default="2025-03-31", help="Monday forecast date")
    parser.add_argument("--save-models", action="store_true", help="Save trained models for the app")
    args = parser.parse_args()
    origin = pd.Timestamp(args.origin)
    if origin.day_of_week != 0:
        parser.error("--origin must be a Monday")
    ledger = Ledger()
    models = save_models(ledger, origin) if args.save_models else None
    out = Path(__file__).resolve().parents[1] / "outputs"
    out.mkdir(exist_ok=True)
    prediction = forecast(ledger, origin, models=models)
    prediction.rename_axis("week_start").to_csv(out / "invoice_ml_forecast.csv")
    for side in ("customer", "supplier"):
        model = models[side] if models is not None else _fit(training_rows(ledger, side, origin))
        (pd.DataFrame({"feature": FEATURES, "split_count": model.feature_importances_})
         .sort_values("split_count", ascending=False)).to_csv(
            out / f"{side}_feature_importance.csv", index=False)
    print(prediction.round(2).to_string())
    print(f"\nSaved forecast and feature-importance tables in {out}")
