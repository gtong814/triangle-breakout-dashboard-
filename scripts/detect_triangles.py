import json
import os
import time
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import yfinance as yf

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
PERIOD = "6mo"
INTERVAL = "1d"
LENGTH = 14
K_SLOPE = 1.0
METHOD = "atr"


def fetch_history(symbol: str) -> pd.DataFrame:
    for wait in (0, 1.5, 3.0):
        if wait:
            time.sleep(wait)
        df = yf.download(symbol, period=PERIOD, interval=INTERVAL, auto_adjust=True, progress=False, threads=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if not df.empty and {"High", "Low", "Close"}.issubset(df.columns):
            return df.dropna(subset=["High", "Low", "Close"])
        hist = yf.Ticker(symbol).history(period=PERIOD, interval=INTERVAL, auto_adjust=True)
        if not hist.empty and {"High", "Low", "Close"}.issubset(hist.columns):
            return hist.dropna(subset=["High", "Low", "Close"])
    return pd.DataFrame()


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
    df = fetch_history(symbol)
    if df.empty or len(df) < LENGTH * 3 + 2:
        last_date = str(df.index[-1].date()) if not df.empty else None
        return {"symbol": symbol, "date": last_date, "close": None, "upper": None, "lower": None, "signal": "INSUFFICIENT_DATA"}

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
            upper[i] = last_ph if np.isnan(upper[i - 1]) else upper[i - 1] - last_slope_ph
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

    signal = "NONE"
    if not np.isnan(u_now) and not np.isnan(u_prev) and c_prev <= u_prev and c_now > u_now:
        signal = "UPPER_BREAKOUT"
    elif not np.isnan(l_now) and not np.isnan(l_prev) and c_prev >= l_prev and c_now < l_now:
        signal = "LOWER_BREAKOUT"

    return {
        "symbol": symbol,
        "date": str(df.index[-1].date()),
        "close": round(c_now, 4),
        "upper": None if np.isnan(u_now) else round(u_now, 4),
        "lower": None if np.isnan(l_now) else round(l_now, 4),
        "signal": signal,
    }


def main() -> None:
    results = []
    for ticker in TICKERS:
        results.append(detect_triangle_breakout(ticker))
        time.sleep(1.2)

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
