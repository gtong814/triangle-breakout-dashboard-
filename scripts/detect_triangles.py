import json
import os
import time
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import requests

TICKERS = [
    "0700.HK",
    "01177.HK",
    "01651.HK",
    "00697.HK",
    "02318.HK",
    "01093.HK",
    "02692.HK",
    "09880.HK",
    "09660.HK",
    "02276.HK",
]
RANGE = "1y"
INTERVAL = "1d"
LENGTH = 14
K_SLOPE = 1.0
METHOD = "atr"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://finance.yahoo.com/",
}


def _hk_candidates(symbol: str) -> list[str]:
    raw = symbol.upper().replace(".HK", "").strip()
    no_zero = raw.lstrip("0") or "0"
    zfill4 = raw.zfill(4)
    out = []
    for c in (no_zero, zfill4, raw):
        s = f"{c}.HK"
        if s not in out:
            out.append(s)
    return out


def fetch_yahoo_chart(symbol: str) -> tuple[pd.DataFrame, str | None]:
    last_err = None
    for sym in _hk_candidates(symbol):
        for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
            url = f"https://{host}/v8/finance/chart/{sym}?range={RANGE}&interval={INTERVAL}&includePrePost=false"
            try:
                r = requests.get(url, headers=HEADERS, timeout=15)
                if r.status_code != 200:
                    last_err = f"{sym}@{host}:HTTP_{r.status_code}"
                    continue
                payload = r.json()
                result = (payload.get("chart") or {}).get("result") or []
                if not result:
                    last_err = f"{sym}@{host}:EMPTY_RESULT"
                    continue
                res0 = result[0]
                ts = res0.get("timestamp") or []
                quote = ((res0.get("indicators") or {}).get("quote") or [{}])[0]
                df = pd.DataFrame(
                    {
                        "Open": quote.get("open"),
                        "High": quote.get("high"),
                        "Low": quote.get("low"),
                        "Close": quote.get("close"),
                        "Volume": quote.get("volume"),
                    },
                    index=pd.to_datetime(ts, unit="s", utc=True).tz_convert("Asia/Hong_Kong").tz_localize(None),
                )
                df = df.dropna(subset=["High", "Low", "Close"]).sort_index()
                df = df[~df.index.duplicated(keep="last")]
                if len(df) >= LENGTH * 2 + 2:
                    return df.tail(200), None
                last_err = f"{sym}@{host}:ROWS_{len(df)}"
            except Exception as e:
                last_err = f"{sym}@{host}:{type(e).__name__}"
            time.sleep(0.25)
    return pd.DataFrame(), last_err or "YAHOO_NO_DATA"


def fetch_tencent_hk(symbol: str) -> tuple[pd.DataFrame, str | None]:
    code = symbol.upper().replace(".HK", "").strip().zfill(5)
    url = f"https://web.ifzq.gtimg.cn/appstock/app/hkfqkline/get?_var=kline_dayqfq&param=hk{code},day,,,200,qfq"
    try:
        r = requests.get(url, headers={"User-Agent": HEADERS["User-Agent"], "Referer": "https://gu.qq.com/"}, timeout=15)
        if r.status_code != 200:
            return pd.DataFrame(), f"tencent:HTTP_{r.status_code}"
        txt = r.text.strip()
        if "=" in txt:
            txt = txt.split("=", 1)[1].strip().rstrip(";")
        data = json.loads(txt)
        node = (
            ((data.get("data") or {}).get(f"hk{code}") or {}).get("qfqday")
            or ((data.get("data") or {}).get(f"hk{code}") or {}).get("day")
            or []
        )
        if not node:
            return pd.DataFrame(), "tencent:EMPTY"
        rows = []
        for row in node:
            if len(row) >= 5:
                rows.append({
                    "Date": row[0],
                    "Open": float(row[1]),
                    "Close": float(row[2]),
                    "High": float(row[3]),
                    "Low": float(row[4]),
                })
        df = pd.DataFrame(rows)
        if df.empty:
            return pd.DataFrame(), "tencent:EMPTY_DF"
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date", "High", "Low", "Close"]).set_index("Date").sort_index().tail(200)
        if len(df) >= LENGTH * 2 + 2:
            return df, None
        return pd.DataFrame(), f"tencent:ROWS_{len(df)}"
    except Exception as e:
        return pd.DataFrame(), f"tencent:{type(e).__name__}"


def fetch_stooq_hk(symbol: str) -> tuple[pd.DataFrame, str | None]:
    code = symbol.upper().replace(".HK", "").lstrip("0") or "0"
    url = f"https://stooq.com/q/d/l/?s={code}.hk&i=d"
    try:
        r = requests.get(url, headers={"User-Agent": HEADERS["User-Agent"]}, timeout=15)
        if r.status_code != 200 or not r.text.strip() or r.text.lstrip().startswith("<"):
            return pd.DataFrame(), f"stooq:HTTP_{r.status_code}"
        from io import StringIO
        df = pd.read_csv(StringIO(r.text))
        if df.empty or "Close" not in df.columns:
            return pd.DataFrame(), "stooq:NO_CLOSE"
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date", "High", "Low", "Close"]).set_index("Date").sort_index().tail(200)
        if len(df) >= LENGTH * 2 + 2:
            return df, None
        return pd.DataFrame(), f"stooq:ROWS_{len(df)}"
    except Exception as e:
        return pd.DataFrame(), f"stooq:{type(e).__name__}"


def fetch_history(symbol: str) -> tuple[pd.DataFrame, str, str | None]:
    errors = []

    df_tx, err_tx = fetch_tencent_hk(symbol)
    if not df_tx.empty:
        return df_tx, "tencent_hk", None
    if err_tx:
        errors.append(err_tx)

    df_yf, err_yf = fetch_yahoo_chart(symbol)
    if not df_yf.empty:
        return df_yf, "yahoo_chart", None
    if err_yf:
        errors.append(err_yf)

    df_st, err_st = fetch_stooq_hk(symbol)
    if not df_st.empty:
        return df_st, "stooq", None
    if err_st:
        errors.append(err_st)

    return pd.DataFrame(), "none", " | ".join(errors)


def compute_slope(df: pd.DataFrame, length: int, k: float, method: str) -> pd.Series:
    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)

    if method == "stdev":
        base = close.rolling(length).std() / length
    elif method == "linreg":
        idx = pd.Series(np.arange(len(df), dtype=float), index=df.index)
        cov = (close * idx).rolling(length).mean() - close.rolling(length).mean() * idx.rolling(length).mean()
        var = idx.rolling(length).var().replace(0, np.nan)
        base = (cov.abs() / var) / 2.0
    else:
        base = tr.rolling(length).mean() / length
    return (base * k).bfill().fillna(0.0)


def detect_triangle_breakout(symbol: str) -> dict:
    df, source, err = fetch_history(symbol)
    if df.empty:
        print(f"[WARN] {symbol}: {err}")
        return {
            "symbol": symbol,
            "date": None,
            "close": None,
            "upper": None,
            "lower": None,
            "signal": "NO_DATA",
            "source": source,
            "error": err,
        }

    highs = df["High"].to_numpy(dtype=float)
    lows = df["Low"].to_numpy(dtype=float)
    closes = df["Close"].to_numpy(dtype=float)
    slopes = compute_slope(df, LENGTH, K_SLOPE, METHOD).to_numpy(dtype=float)

    upper = np.full(len(df), np.nan)
    lower = np.full(len(df), np.nan)
    last_ph = np.nan
    last_pl = np.nan
    last_slope_ph = 0.0
    last_slope_pl = 0.0

    for i in range(LENGTH, len(df) - LENGTH):
        win_h = highs[i - LENGTH : i + LENGTH + 1]
        win_l = lows[i - LENGTH : i + LENGTH + 1]
        if highs[i] == np.max(win_h):
            last_ph = highs[i]
            last_slope_ph = slopes[i]
        if lows[i] == np.min(win_l):
            last_pl = lows[i]
            last_slope_pl = slopes[i]

        if not np.isnan(last_ph):
            upper[i] = last_ph if np.isnan(upper[i - 1]) else max(closes[i] * 0.5, upper[i - 1] - last_slope_ph)
        if not np.isnan(last_pl):
            lower[i] = last_pl if np.isnan(lower[i - 1]) else lower[i - 1] + last_slope_pl

    for i in range(max(1, len(df) - LENGTH), len(df)):
        if not np.isnan(upper[i - 1]):
            upper[i] = upper[i - 1] - last_slope_ph
        if not np.isnan(lower[i - 1]):
            lower[i] = lower[i - 1] + last_slope_pl

    c_now, c_prev = float(closes[-1]), float(closes[-2])
    u_now, u_prev = float(upper[-1]), float(upper[-2])
    l_now, l_prev = float(lower[-1]), float(lower[-2])

    if not np.isnan(u_now) and not np.isnan(l_now) and u_now < l_now:
        u_now = float(np.max(highs[-LENGTH * 2 :]))
        l_now = float(np.min(lows[-LENGTH * 2 :]))
        u_prev, l_prev = u_now, l_now

    signal = "NONE"
    if not np.isnan(u_now) and not np.isnan(u_prev) and c_prev <= u_prev and c_now > u_now:
        signal = "UPPER_BREAKOUT"
    elif not np.isnan(l_now) and not np.isnan(l_prev) and c_prev >= l_prev and c_now < l_now:
        signal = "LOWER_BREAKOUT"

    print(f"[OK] {symbol}: rows={len(df)} source={source} last={df.index[-1].date()} close={c_now:.4f}")
    return {
        "symbol": symbol,
        "date": str(df.index[-1].date()),
        "close": round(c_now, 4),
        "upper": None if np.isnan(u_now) else round(u_now, 4),
        "lower": None if np.isnan(l_now) else round(l_now, 4),
        "signal": signal,
        "source": source,
        "error": None,
    }


def main() -> None:
    results = []
    for ticker in TICKERS:
        results.append(detect_triangle_breakout(ticker))
        time.sleep(0.5)

    payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "params": {"length": LENGTH, "k": K_SLOPE, "method": METHOD, "interval": INTERVAL},
        "items": results,
    }
    os.makedirs("data", exist_ok=True)
    with open("data/signals.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
