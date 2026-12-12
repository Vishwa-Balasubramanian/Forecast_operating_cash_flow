"""Rolling-origin backtest of 13-week cash forecasts.

Usage:
    python src/backtest.py                  # all registered models
    python src/backtest.py --models baseline

At each origin (every STEP weeks) a model forecasts the next 13 weeks using only
data dated before the origin. Errors are compared with actual weekly cash.

Metrics, per model x component x horizon (weeks ahead):
    WAPE = sum|forecast - actual| / sum|actual|      (scale-free accuracy)
    bias = sum(forecast - actual) / sum|actual|      (+ means over-forecast)
Bands: 10th/90th percentile of actual / forecast by horizon, used as the
pessimistic / optimistic range around a central forecast.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

import baseline
import invoice_ml
from ledger import Ledger

MODELS = {"baseline": baseline.forecast, "invoice_ml": invoice_ml.forecast}
FIRST_ORIGIN = pd.Timestamp("2023-04-03")   # needs >1 year of history for seasonality
STEP = 4
HORIZON = 13
COMPONENTS = ["collections", "payments", "ocf"]
OUT_DIR = Path(__file__).resolve().parents[1] / "outputs"


def origins(ledger: Ledger) -> pd.DatetimeIndex:
    last = ledger.weeks[-HORIZON]               # last origin with 13 weeks of actuals
    return pd.date_range(FIRST_ORIGIN, last, freq=f"{STEP}W-MON")


def run(ledger: Ledger, model_names: list[str]) -> pd.DataFrame:
    actual = ledger.actuals()
    rows = []
    for name in model_names:
        for o in origins(ledger):
            fc = MODELS[name](ledger, o, HORIZON)
            for h, week in enumerate(fc.index, start=1):
                for comp in COMPONENTS:
                    rows.append(dict(model=name, origin=o, week_start=week, horizon=h,
                                     component=comp, forecast=fc.at[week, comp],
                                     actual=actual.at[week, comp], **fc.attrs))
    return pd.DataFrame(rows)


def metrics(df: pd.DataFrame) -> pd.DataFrame:
    d = df.assign(err=df["forecast"] - df["actual"], abs_err=(df["forecast"] - df["actual"]).abs(),
                  abs_act=df["actual"].abs())

    def score(g):
        s = g.groupby(["model", "component", "horizon"])[["err", "abs_err", "abs_act"]].sum()
        return pd.DataFrame({"wape": s["abs_err"] / s["abs_act"], "bias": s["err"] / s["abs_act"]})

    overall = score(d.assign(horizon="all"))
    return pd.concat([score(d), overall]).sort_index()


def bands(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["component"] != "ocf"].assign(ratio=df["actual"] / df["forecast"])
    q = d.groupby(["model", "component", "horizon"])["ratio"].quantile([0.1, 0.9]).unstack()
    return q.rename(columns={0.1: "p10_ratio", 0.9: "p90_ratio"})


def report(m: pd.DataFrame) -> None:
    show = [1, 2, 4, 8, 13, "all"]
    for metric in ["wape", "bias"]:
        t = m[metric].unstack("horizon")[show]
        print(f"\n{metric.upper()} by weeks ahead")
        print((t * 100).round(1).astype(str).add("%").to_string())


def main(model_names: list[str]) -> None:
    t0 = time.time()
    ledger = Ledger()
    df = run(ledger, model_names)
    m, b = metrics(df), bands(df)
    OUT_DIR.mkdir(exist_ok=True)
    df.to_csv(OUT_DIR / "backtest_forecasts.csv", index=False)
    m.to_csv(OUT_DIR / "backtest_metrics.csv")
    b.to_csv(OUT_DIR / "backtest_bands.csv")
    print(f"{df['origin'].nunique()} origins x {HORIZON} weeks, models: {', '.join(model_names)}")
    report(m)
    print(f"\nSaved to {OUT_DIR}  ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    main(p.parse_args().models)
