import streamlit as st, pandas as pd, numpy as np, json
from datetime import datetime, timedelta, timezone

RAW_URL = "https://raw.githubusercontent.com/sanubez/btc-desk-v2/data/history.csv"
IST = timezone(timedelta(hours=5, minutes=30))

st.set_page_config(page_title="Santanu Bez Desk", layout="centered")
st.title("Santanu Bez - 0DTE Desk")
N = st.sidebar.slider("Strikes each side of ATM", 2, 10, 5)
cmp_label = st.sidebar.radio("Compare strikes with",
                             ["1 hour ago", "4 hours ago", "Cycle start"], index=1)
if st.sidebar.button("Refresh"):
    st.cache_data.clear()

@st.cache_data(ttl=60)
def load():
    d = pd.read_csv(RAW_URL)
    d["ts"] = pd.to_datetime(d["ts"], utc=True)
    return d.sort_values("ts")

def strike_map(row):
    try:
        return {float(k): v for k, v in json.loads(row["strike_oi"]).items()}
    except Exception:
        return {}

def near(row, n):
    m = strike_map(row)
    if not m:
        return np.nan, np.nan, np.nan, np.nan
    items = sorted(m.items())
    spot = row["spot"]
    i = int(np.argmin([abs(k - spot) for k, _ in items]))
    sel = items[max(0, i - n): i + n + 1]
    call = sum(v[0] for _, v in sel)
    put = sum(v[1] for _, v in sel)
    pw = [(v[1], k) for k, v in sel if k <= spot]
    cw = [(v[0], k) for k, v in sel if k >= spot]
    pwall = max(pw)[1] if pw else np.nan
    cwall = max(cw)[1] if cw else np.nan
    return call, put, pwall, cwall

def pc(a, b):
    return (a / b - 1) * 100 if b else 0.0

def desk(asset, df):
    d = df[df["asset"] == asset].copy()
    if d.empty:
        st.warning("No data recorded yet for " + asset)
        return
    d["t"] = d["ts"].dt.tz_convert(IST).dt.tz_localize(None)
    last = d.iloc[-1]
    age = (datetime.now(timezone.utc) - last["ts"]).total_seconds() / 60
    cyc = d[d["expiry"] == last["expiry"]].copy()
    vals = cyc.apply(lambda r: pd.Series(near(r, N),
                     index=["call", "put", "pwall", "cwall"]), axis=1)
    cyc = cyc.join(vals)
    cyc["pcr"] = cyc["put"] / cyc["call"].clip(lower=1)
    cyc["spread"] = cyc["atm_iv"] - cyc["rv"]
    cur = cyc.iloc[-1]
    d24 = d[d["ts"] >= last["ts"] - timedelta(hours=24)]

    st.caption(f"Expiry {last['expiry']} | last record {age:.0f} min ago | "
               f"cycle data from {cyc['t'].iloc[0]:%d %b %H:%M} IST")
    a, b, c = st.columns(3)
    a.metric(asset, f"{cur['spot']:,.0f}")
    b.metric("ATM IV %", f"{cur['atm_iv']:.1f}")
    c.metric("IV - RV", f"{cur['spread']:+.1f}")

    # ---- past rows ----
    def at(h):
        p = cyc[cyc["ts"] <= cur["ts"] - timedelta(hours=h)]
        return p.iloc[-1] if not p.empty else cyc.iloc[0]
    lags = {"1h": at(1), "4h": at(4), "start": cyc.iloc[0]}
    lag_sel = {"1 hour ago": lags["1h"], "4 hours ago": lags["4h"],
               "Cycle start": lags["start"]}[cmp_label]

    # ---- now vs past table ----
    metrics = [("Spot", "spot", True), ("Near call OI", "call", True),
               ("Near put OI", "put", True), ("PCR", "pcr", False),
               ("ATM IV", "atm_iv", False), ("IV - RV", "spread", False),
               ("Straddle $", "straddle", True), ("Futures OI $", "fut_oi", True)]
    tab = []
    for name, col, is_pct in metrics:
        row = {"Metric": name, "Now": f"{cur[col]:,.2f}"}
        for k, lab in [("1h", "vs 1h"), ("4h", "vs 4h"), ("start", "vs start")]:
            r = lags[k][col]
            if is_pct:
                row[lab] = f"{pc(cur[col], r):+.1f}%"
            else:
                row[lab] = f"{cur[col] - r:+.2f}"
        tab.append(row)
    st.subheader("Now vs past")
    st.dataframe(pd.DataFrame(tab).set_index("Metric"), use_container_width=True)

    # ---- reading of the relation ----
    r4 = lags["4h"]
    dp = pc(cur["spot"], r4["spot"])
    dcall = pc(cur["call"], r4["call"])
    dput = pc(cur["put"], r4["put"])
    hist, notes = 0, []
    if dput > 10 and dp >= 0:
        hist += 1
        notes.append(f"Put OI +{dput:.0f}% with price holding: support building (+1)")
    if dcall > 10 and dp <= 0:
        hist -= 1
        notes.append(f"Call OI +{dcall:.0f}% with price weak: resistance building (-1)")
    if dput < -10 and dp < 0:
        hist -= 1
        notes.append(f"Put OI {dput:.0f}% while price falls: support failing (-1)")
    if dcall < -10 and dp > 0:
        hist += 1
        notes.append(f"Call OI {dcall:.0f}% while price rises: resistance failing (+1)")
    smax = cyc["straddle"].max()
    melt = (1 - cur["straddle"] / smax) * 100 if smax else 0
    if melt > 30 and abs(dp) < 1:
        notes.append(f"Straddle premium down {melt:.0f}% from peak, price steady: theta working for sellers")
    ivp = (d24["atm_iv"] <= cur["atm_iv"]).mean() * 100
    notes.append(f"ATM IV is at the {ivp:.0f}th percentile of last 24h")
    for n_ in notes:
        st.write("- " + n_)

    # ---- score and decision ----
    score, why = hist, []
    if cur["fut_oi_chg"] > 0 and cur["price_chg"] > 0:
        score += 1
        why.append("Fresh longs (+1)")
    elif cur["fut_oi_chg"] > 0 and cur["price_chg"] < 0:
        score -= 1
        why.append("Fresh shorts (-1)")
    if cur["pcr"] > 1.2:
        score += 1
        why.append("PCR put heavy (+1)")
    elif cur["pcr"] < 0.8:
        score -= 1
        why.append("PCR call heavy (-1)")
    if cur["skew"] > 2:
        score -= 1
        why.append("Put skew (-1)")
    elif cur["skew"] < -2:
        score += 1
        why.append("Call skew (+1)")
    st.write("**Score:**", score, "|", ", ".join(why) or "no extra signals",
             f"| history part: {hist:+d}")
    calm = abs(cur["price_chg"]) < 1.5 and abs(score) <= 1
    if cur["spread"] < 0:
        st.error("IV below RV: premium cheap. Avoid naked selling.")
    elif score >= 2:
        st.success("Bullish: sell PUTS below the put wall.")
    elif score <= -2:
        st.success("Bearish: sell CALLS above the call wall.")
    elif calm and cur["spread"] >= 5:
        st.success("Range + rich IV: short strangle/straddle with hedge wings.")
    else:
        st.warning("Mixed signals. Small size or skip.")
    st.caption(f"ATM {cur['atm']:,.0f} | Breakevens "
               f"{cur['atm'] - cur['straddle']:,.0f} to "
               f"{cur['atm'] + cur['straddle']:,.0f} | Put wall {cur['pwall']:,.0f} | "
               f"Call wall {cur['cwall']:,.0f}")

    # ---- charts ----
    ci = cyc.set_index("t")
    st.subheader("Price and walls (cycle)")
    st.line_chart(ci[["spot", "pwall", "cwall"]])
    st.subheader("Near call vs put OI (cycle)")
    st.line_chart(ci[["call", "put"]])
    st.subheader("PCR (cycle)")
    st.line_chart(ci[["pcr"]])
    st.subheader("ATM IV vs RV (24h)")
    st.line_chart(d24.set_index("t")[["atm_iv", "rv"]])
    st.subheader("Straddle premium (cycle)")
    st.line_chart(ci[["straddle"]])
    if d24["fut_oi"].abs().sum() > 0:
        st.subheader("Futures OI $ (24h)")
        st.line_chart(d24.set_index("t")[["fut_oi"]])

    st.subheader(f"OI change per strike vs {cmp_label}")
    nm, lm = strike_map(cur), strike_map(lag_sel)
    ks = sorted(nm)
    if ks:
        i = int(np.argmin([abs(k - cur["spot"]) for k in ks]))
        sel = ks[max(0, i - N): i + N + 1]
        chg = pd.DataFrame({
            "CALL": [nm[k][0] - lm.get(k, [0, 0])[0] for k in sel],
            "PUT": [nm[k][1] - lm.get(k, [0, 0])[1] for k in sel]},
            index=[int(k) for k in sel])
        st.bar_chart(chg)
        st.caption("Bars above zero = OI added, below zero = OI unwound.")

try:
    data = load()
except Exception as e:
    st.error("History file not found yet. Finish recorder setup and wait for the first run. "
             f"Details: {e}")
    st.stop()

tabs = st.tabs(["BTC", "ETH"])
for t, asset in zip(tabs, ["BTC", "ETH"]):
    with t:
        try:
            desk(asset, data)
        except Exception as e:
            st.error(f"{asset} error: {e}")
