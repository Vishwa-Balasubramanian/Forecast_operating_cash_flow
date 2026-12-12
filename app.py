"""Finance dashboard for the synthetic 13-week operating cash forecast."""
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from dashboard import (ap_ageing, ar_ageing, collection_follow_up, forecast_band,
                       scenario_forecast, supplier_run_review)
from invoice_ml import MODEL_DIR, data_fingerprint, forecast_details, load_models
from ledger import Ledger

INK, RED, TEAL = "#1E1E1E", "#BC3034", "#196E69"
MILLION = 1_000_000
CASH_LABELS = {"collections": "Collections", "payments": "Payments", "ocf": "Net cash flow"}
DAY_LABELS = {"dso_days": "DSO", "dpo_days": "DPO", "ccc_days": "CCC"}


@st.cache_resource(show_spinner="Opening the ledger")
def get_ledger(fingerprint):
    return Ledger()


@st.cache_data(show_spinner="Calculating the 13-week forecast")
def get_details(origin, manifest_version, fingerprint):
    models = load_models(origin)
    return forecast_details(get_ledger(fingerprint), origin, models=models)


def money(amount):
    millions = round(amount / MILLION, 1)
    return f"{'−' if millions < 0 else ''}₹{abs(millions):,.1f}m"


def guide(text):
    st.caption(f"**How to read this page** · {text}")


def render(chart, height=280):
    styled = (
        chart.properties(height=height)
        .configure_view(stroke=None)
        .configure_axis(gridColor="#E7E7E5", domain=False, tickSize=0, labelPadding=7, titlePadding=10)
        .configure_legend(orient="top", title=None)
    )
    st.altair_chart(styled, width="stretch")


def week_axis():
    return alt.X("Week:T", title=None, axis=alt.Axis(format="%d %b", tickCount=7, grid=False))


def palette(field, labels, colors):
    return alt.Color(field, title=None, scale=alt.Scale(domain=labels, range=colors))


def plot_lines(frame, colors, unit, height=280):
    labels = frame.columns.tolist()
    dates = frame.rename_axis("Date").reset_index()
    data = dates.melt("Date", var_name="Series", value_name="Value")
    chart = alt.Chart(data).mark_line(strokeWidth=2.6, point=True).encode(
        x=alt.X("Date:T", title=None, axis=alt.Axis(format="%b %y" if unit == "Days" else "%d %b", tickCount=7)),
        y=alt.Y("Value:Q", title=unit),
        color=palette("Series:N", labels, colors),
        strokeDash=alt.StrokeDash("Series:N", legend=None),
        tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"), "Series:N",
                 alt.Tooltip("Value:Q", title=unit, format=",.1f")],
    )
    render(chart, height)


def cash_table(frame):
    values = frame.div(MILLION).rename_axis("Week starting").reset_index()
    config = {col: st.column_config.NumberColumn(format="%.2f") for col in frame.columns}
    config["Week starting"] = st.column_config.DateColumn(format="DD MMM YYYY")
    st.caption("Amounts in ₹ million")
    st.dataframe(values, column_config=config, hide_index=True, width="stretch")


def forecast_view(pred, ledger, origin):
    columns = st.columns(3)
    for col, field in zip(columns, ["ocf", "collections", "payments"]):
        col.metric(CASH_LABELS[field], money(pred[field].sum()), border=True)
    guide("The cards total all 13 weeks. A week below zero means payments exceed collections.")
    st.subheader("Weekly net cash flow")
    bounds = forecast_band(pred, pd.read_csv(ROOT / "outputs" / "backtest_bands.csv"))
    data = bounds.div(MILLION).rename_axis("Week").reset_index()
    actual = ledger.actuals().loc[lambda d: d.index < origin].tail(8)
    combined = pd.concat([
        actual.ocf.rename("Actual"), pred.ocf.rename("Forecast")
    ], axis=1).div(MILLION).rename_axis("Week").reset_index()
    lines = combined.melt("Week", var_name="Series", value_name="Cash").dropna()
    band = alt.Chart(data).mark_area(color="#EB3E3F", opacity=.13).encode(
        x=week_axis(), y=alt.Y("low:Q", title="₹ million"), y2="high:Q",
        tooltip=[alt.Tooltip("Week:T"), alt.Tooltip("low:Q", title="Lower (₹m)", format=".1f"),
                 alt.Tooltip("high:Q", title="Upper (₹m)", format=".1f")],
    )
    trend = alt.Chart(lines).mark_line(point=True, strokeWidth=2.7).encode(
        x=week_axis(), y=alt.Y("Cash:Q", title="₹ million"),
        color=palette("Series:N", ["Actual", "Forecast"], [INK, RED]),
        tooltip=["Week:T", "Series:N", alt.Tooltip("Cash:Q", title="₹ million", format=".1f")],
    )
    render(band + trend)
    st.caption("The shaded range combines historical collection and payment errors at each forecast horizon.")
    st.subheader("Cash coming in and going out")
    components = pred[["collections", "payments"]].rename(columns=CASH_LABELS).div(MILLION)
    split = components.rename_axis("Week").reset_index().melt("Week", var_name="Flow", value_name="Cash")
    bars = alt.Chart(split).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
        x=alt.X("Week:O", timeUnit="yearmonthdate", title=None, axis=alt.Axis(format="%d %b", labelAngle=-35)),
        xOffset="Flow:N", y=alt.Y("Cash:Q", title="₹ million"),
        color=palette("Flow:N", ["Collections", "Payments"], [TEAL, RED]),
        tooltip=["Week:T", "Flow:N", alt.Tooltip("Cash:Q", title="₹ million", format=".1f")],
    )
    render(bars, 220)
    st.subheader("Opening and closing cash balance")
    opening = st.number_input("Opening bank balance (₹)", value=None, step=1000.0,
                              placeholder="Enter the balance before week 1")
    st.caption("Each week starts with the previous week's closing balance. The projection includes customer collections and operating supplier payments.")
    if opening is not None:
        closing = opening + pred.ocf.cumsum()
        balances = pd.DataFrame({"Opening balance": closing.shift(1, fill_value=opening),
                                 "Collections": pred.collections, "Payments": pred.payments,
                                 "Closing balance": closing})
        st.metric("Projected closing balance after 13 weeks", money(closing.iloc[-1]), border=True)
        cash_table(balances)
    with st.expander("Weekly forecast figures"):
        cash_table(pred.rename(columns=CASH_LABELS))


def working_capital_view(origin):
    summary = pd.read_csv(ROOT / "data" / "monthly_summary.csv")
    summary.index = pd.PeriodIndex(summary.month, freq="M").to_timestamp("M")
    history = summary.loc[(~summary.burn_in) & (summary.index < origin)].tail(24)
    if history.empty:
        st.info("Working capital figures become available after the first reporting month closes.")
        return
    days = history[list(DAY_LABELS)].rename(columns=DAY_LABELS)
    st.subheader(f"Working capital at {days.index[-1]:%d %B %Y}")
    for col, name in zip(st.columns(3), days.columns):
        col.metric(name, f"{days[name].iloc[-1]:.1f} days", border=True)
    guide("DSO measures how long customers take to pay. DPO measures how long we take to pay suppliers. The cash conversion cycle (CCC) adds inventory days to DSO and subtracts DPO.")
    plot_lines(days, [RED, INK, TEAL], "Days")


def ageing_view(ageing, asof, *, payables=False):
    totals = ageing.groupby("bucket", observed=False).open_amount.sum()
    overdue = totals.drop("Current").sum()
    if payables:
        st.subheader(f"Operating payables at {asof:%d %B %Y}")
        last_day = asof + pd.Timedelta(days=7)
        due_soon = ageing.due_date.between(asof, last_day, inclusive="right")
        cards = [("Total unpaid", totals.sum()),
                 ("Due in the next 7 days", ageing.loc[due_soon, "open_amount"].sum()),
                 ("Past due", overdue)]
        guidance = (f"The cards show unpaid operating supplier bills. The upcoming amount covers "
                    f"{asof + pd.Timedelta(days=1):%d %b} through {last_day:%d %b}. "
                    "Bills due on the reporting date count as current.")
    else:
        st.subheader(f"Receivables at {asof:%d %B %Y}")
        cards = [("Total open", totals.sum()), ("Past due", overdue), ("Over 90 days", totals.iloc[-1])]
        guidance = "Each invoice appears once, grouped by days past its due date. Current includes invoices due today or later."
    for col, (name, value) in zip(st.columns(3), cards):
        col.metric(name, money(value), border=True)
    guide(guidance)
    frame = totals.div(MILLION).rename("Balance").rename_axis("Age").reset_index()
    chart = alt.Chart(frame).mark_bar(size=24, cornerRadiusEnd=3).encode(
        y=alt.Y("Age:N", sort=totals.index.tolist(), title="Days past due"),
        x=alt.X("Balance:Q", title="Open balance (₹ million)"),
        color=alt.condition(alt.datum.Age == "Current", alt.value(TEAL), alt.value(RED)),
        tooltip=["Age:N", alt.Tooltip("Balance:Q", title="₹ million", format=".2f")],
    )
    render(chart, 210)


def scenario_view(details, pred, ageing, origin):
    st.subheader("What happens if payments move?")
    guide("Delay collections from one customer or payments to suppliers. Cash that moves past week 13 falls outside the total.")
    balances = ageing.groupby("customer_id").open_amount.sum().nlargest(10)
    with st.container(border=True):
        a, b, c = st.columns(3)
        customer = a.selectbox("Customer", balances.index,
                               format_func=lambda key: f"{key} · {money(balances[key])} open")
        collect = b.slider("Customer pays later (weeks)", 0, 4, 0)
        pay = c.slider("We pay suppliers later (weeks)", 0, 4, 0)
    scenario = scenario_forecast(details, origin, len(pred), customer, 7 * collect, 7 * pay)
    delta = (scenario - pred).sum()
    for col, (name, value) in zip(st.columns(3), [
        ("Scenario net cash flow", scenario.ocf.sum()), ("Change in collections", delta.collections),
        ("Change in payments", delta.payments)
    ]):
        col.metric(name, money(value), border=True)
    end = pred.index[-1] + pd.Timedelta(days=6)
    st.markdown("**Cash pushed beyond week 13**")
    st.write(f"After {end:%d %B %Y}, an additional {money(max(0, -delta.collections))} in customer "
             f"collections and {money(max(0, -delta.payments))} in supplier-related payments "
             "fall outside this forecast because of the selected delays.")
    comparison = pd.DataFrame({"Original forecast": pred.ocf, "Scenario": scenario.ocf})
    plot_lines(comparison / MILLION, [INK, RED], "Net cash flow (₹ million)")
    with st.expander("Compare weekly figures"):
        cash_table(pd.concat([pred.rename(columns=CASH_LABELS).add_prefix("Original · "),
                              scenario.rename(columns=CASH_LABELS).add_prefix("Scenario · ")], axis=1))


st.set_page_config(page_title="Cash forecast | Proliant Data", layout="wide")
st.markdown("""
<style>
[data-testid="stMainBlockContainer"] {max-width:1180px;padding-top:3rem;padding-bottom:3rem}
[data-testid="stMetric"] {background:#faf9f8;font-variant-numeric:tabular-nums}
[data-testid="stMetricValue"] {font-weight:650;letter-spacing:-.04em}
h1,h2,h3 {letter-spacing:-.035em}
</style>
""", unsafe_allow_html=True)
st.image(str(ROOT / "assets" / "proliant-data.png"), width=155)
st.title("Operating cash forecast")
try:
    manifest = MODEL_DIR / "metadata.json"
    if not manifest.exists():
        raise FileNotFoundError("Run `python src/invoice_ml.py --save-models` to prepare the forecast.")
    origin = pd.Timestamp(json.loads(manifest.read_text(encoding="utf-8"))["origin"])
    fingerprint = data_fingerprint(ROOT / "data")
    ledger = get_ledger(fingerprint)
    details = get_details(origin, manifest.stat().st_mtime_ns, fingerprint)
except (FileNotFoundError, ValueError, KeyError) as error:
    st.error(str(error))
    st.stop()

prediction = scenario_forecast(details, origin, 13)
cutoff = origin - pd.Timedelta(days=1)
ageing = ar_ageing(ledger, cutoff)
end = prediction.index[-1] + pd.Timedelta(days=6)
st.caption(f"13 weeks · {origin:%d %b} – {end:%d %b %Y} · Synthetic company · Indian rupees")
forecast_tab, capital_tab, ageing_tab, scenario_tab = st.tabs(
    ["Forecast", "Working capital", "Ageing", "What-if scenarios"]
)
with forecast_tab:
    forecast_view(prediction, ledger, origin)
with capital_tab:
    working_capital_view(origin)
with ageing_tab:
    account = st.radio("Account", ["Receivables (AR)", "Payables (AP)"], horizontal=True)
    if account == "Payables (AP)":
        bills = ap_ageing(ledger, cutoff)
        ageing_view(bills, cutoff, payables=True)
        run, review = supplier_run_review(bills, ledger.suppliers, cutoff)
        st.subheader(f"Upcoming supplier payment run · {run:%d %b %Y}")
        st.caption("Review overdue bills, bills due before the following run, and suppliers paid early. Status reflects the reporting date. Amounts are gross unpaid invoice balances.")
        if review.empty:
            st.info("No open bills meet the review criteria for this run.")
        else:
            st.dataframe(review[["supplier_id", "invoice_id", "due_date", "open_amount", "run_status"]],
                         column_config={"supplier_id": "Supplier", "invoice_id": "Invoice",
                                        "due_date": st.column_config.DateColumn("Due date", format="DD MMM YYYY"),
                                        "open_amount": st.column_config.NumberColumn("Unpaid (₹)", format="%.2f"),
                                        "run_status": "Run status"}, hide_index=True, width="stretch")
    else:
        ageing_view(ageing, cutoff)
        st.subheader("Customer collections to follow up")
        overdue = collection_follow_up(ageing, cutoff)
        st.caption("Overdue invoices, largest unpaid amount first. A recorded dispute gives the reason to investigate.")
        if overdue.empty:
            st.info("No overdue customer invoices at the reporting date.")
        else:
            st.dataframe(overdue[["customer_id", "invoice_id", "due_date", "days_overdue", "open_amount", "dispute"]],
                         column_config={"customer_id": "Customer", "invoice_id": "Invoice",
                                        "due_date": st.column_config.DateColumn("Due date", format="DD MMM YYYY"),
                                        "days_overdue": "Days overdue",
                                        "open_amount": st.column_config.NumberColumn("Unpaid (₹)", format="%.2f"),
                                        "dispute": "Recorded dispute"}, hide_index=True, width="stretch")
with scenario_tab:
    scenario_view(details, prediction, ageing, origin)

