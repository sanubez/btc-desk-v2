import requests, pandas as pd, numpy as np, json, os
from datetime import datetime, timedelta, timezone

BASE = "https://api.india.delta.exchange/v2"
IST = timezone(timedelta(hours=5, minutes=30))
OUT = "data/history.csv"
N, W = 5, 10

def f(x, d=0.0):
    try:
        return float(x)
    except Exception:
        return d

def get(path, params):
    r = requests.get(BASE + path, params=params, timeout=15)
    return r.json()["result"]

def nearest_expiry(opts, now):
    best = None
    for o in opts:
        try:
            c = o["symbol"].split("-")[-1]
            d = datetime.strptime(c, "%d%m%y").replace(
                hour=17, minute=30, tzinfo=IST)
            if d > now and (best is None or d < best[0]):
                best = (d, c)
        except Exception:
            pass
    return best[1] if best else None

def snap(asset, now):
    fut = get("/tickers", {"contract_types": "perpetual_futures",
                           "underlying_asset_symbols": asset})[0]
    spot = f(fut.get("mark_price"))
    opts = get("/tickers", {"contract_types": "call_options,put_options",
                            "underlying_asset_symbols": asset})
    exp = nearest_expiry(opts, now)
    if exp is None:
        return None
    rows = []
    for o in opts:
        if not o["symbol"].endswith(exp):
            continue
        iv = f((o.get("quotes") or {}).get("mark_iv"))
        if 0 < iv < 3:
            iv *= 100
        rows.append({"type": "CALL" if o["contract_type"] == "call_options" else "PUT",
                     "strike": f(o.get("strike_price")),
                     "oi": f(o.get("oi")), "iv": iv,
                     "price": f(o.get("mark_price"))})
    df = pd.DataFrame(rows)
    if df.empty:
        return None

    strikes = sorted(df.strike.unique())
    i = int(np.argmin([abs(s - spot) for s in strikes]))
    atm = strikes[i]
    wide = strikes[max(0, i - W): i + W + 1]
    near = strikes[max(0, i - N): i + N + 1]

    piv = df.pivot_table(index="strike", columns="type", values="oi",
                         aggfunc="sum").reindex(columns=["CALL", "PUT"]).fillna(0)
    strike_oi = {str(k): [float(piv.loc[k, "CALL"]), float(piv.loc[k, "PUT"])]
                 for k in wide if k in piv.index}

    ar = df[df.strike == atm]
    atm_iv = ar[ar.iv > 0].iv.mean()
    straddle = ar.price.sum()
    nr = df[df.strike.isin(near)]
    pi = nr[(nr.type == "PUT") & (nr.strike < spot) & (nr.iv > 0)].iv.mean()
    ci = nr[(nr.type == "CALL") & (nr.strike > spot) & (nr.iv > 0)].iv.mean()

    rv = np.nan
    try:
        end = int(now.timestamp())
        cd = pd.DataFrame(get("/history/candles", {
            "resolution": "5m", "symbol": asset + "USD",
            "start": end - 86400, "end": end}))
        cd = cd.sort_values("time")
        ret = np.log(cd["close"].astype(float)).diff().dropna()
        rv = ret.std() * np.sqrt(288 * 365) * 100
    except Exception:
        pass

    fut_oi = f(fut.get("oi_value_usd")) or f(fut.get("oi_value")) or f(fut.get("oi_contracts"))
    return {"ts": now.isoformat(), "asset": asset, "expiry": exp,
            "spot": spot, "price_chg": f(fut.get("ltp_change_24h")),
            "fut_oi_chg": f(fut.get("oi_change_usd_6h")),
            "fut_oi": fut_oi, "funding": f(fut.get("funding_rate")),
            "atm": atm, "atm_iv": atm_iv, "skew": pi - ci,
            "straddle": straddle, "rv": rv,
            "strike_oi": json.dumps(strike_oi)}

now = datetime.now(timezone.utc)
rows = []
for a in ["BTC", "ETH"]:
    try:
        s = snap(a, now)
        if s:
            rows.append(s)
    except Exception as e:
        print(a, "error:", e)

if rows:
    new = pd.DataFrame(rows)
    if os.path.exists(OUT):
        new = pd.concat([pd.read_csv(OUT), new])
    new["ts"] = pd.to_datetime(new["ts"], utc=True)
    new = new[new["ts"] >= now - timedelta(days=3)]
    new.to_csv(OUT, index=False)
    print("saved", len(rows), "rows")
