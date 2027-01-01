import os
import time
from datetime import datetime, timezone

import ccxt
import numpy as np
import pandas as pd
import requests

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "").strip()

SYMBOLS = [
    "BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "DOGE/USDT",
    "BNB/USDT", "SUI/USDT", "AVAX/USDT", "LINK/USDT", "ADA/USDT",
    "LTC/USDT", "NEAR/USDT", "DOT/USDT", "ARB/USDT", "UNI/USDT",
]

EXCHANGES = ["kucoin", "okx", "gateio", "bitget", "mexc", "binance"]
DAYS_TO_FETCH = 16
MIN_RISK_PCT = 0.80
MAX_RISK_PCT = 5.50
BE_TRIGGER_R = 1.2
TRAIL_ATR_MULT = 2.3


def fmt_price(p):
    if p >= 1000:
        return f"{p:.2f}"
    if p >= 10:
        return f"{p:.3f}"
    if p >= 1:
        return f"{p:.4f}"
    return f"{p:.5f}"


def send_telegram_message(text):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("خطا: متغیرهای تلگرام در Secrets پیدا نشدند.")
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    r = requests.post(url, json=payload, timeout=15)
    if r.status_code != 200:
        print(f"خطا در ارسال به تلگرام: {r.text}")
    else:
        print("پیام سیگنال نقدینگی با موفقیت به تلگرام ارسال شد.")


def connect_exchange():
    for ex_id in EXCHANGES:
        try:
            ex = getattr(ccxt, ex_id)({"enableRateLimit": True})
            test = ex.fetch_ohlcv("BTC/USDT", timeframe="1h", limit=10)
            if test and len(test) >= 5:
                print(f"اتصال موفق به صرافی: {ex_id.upper()}")
                return ex, ex_id.upper()
        except Exception:
            continue
    raise RuntimeError("اتصال به هیچ‌یک از صرافی‌ها برقرار نشد.")


def fetch_1h_df(ex, symbol, days=DAYS_TO_FETCH):
    tf_ms = 60 * 60 * 1000
    now_ms = int(time.time() * 1000)
    since = now_ms - int(days * 86400 * 1000)
    all_rows = []
    for _ in range(8):
        try:
            rows = ex.fetch_ohlcv(symbol, timeframe="1h", since=since, limit=500)
        except Exception:
            time.sleep(0.5)
            continue
        if not rows:
            break
        all_rows.extend(rows)
        last_ts = rows[-1][0]
        if last_ts <= since or last_ts >= now_ms - tf_ms:
            break
        since = last_ts + tf_ms
        time.sleep(max(ex.rateLimit / 1000.0, 0.08))

    if not all_rows:
        return None, None

    df = pd.DataFrame(all_rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)
    df["close_ts"] = (df["ts"] + tf_ms).astype("int64")

    live_price = float(df["close"].iloc[-1])

    closed_df = df[df["close_ts"] <= now_ms].reset_index(drop=True)
    if len(closed_df) < 220:
        return None, None

    return closed_df, live_price


def get_4h_bias(df_1h_closed):
    last_closed_ts = int(df_1h_closed["close_ts"].iloc[-1])
    tmp = df_1h_closed.copy()
    tmp["dt"] = pd.to_datetime(tmp["ts"], unit="ms", utc=True)

    df_4h = tmp.set_index("dt").resample("4h", closed="left", label="right").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }).dropna().reset_index()

    df_4h["close_ts"] = (
        (df_4h["dt"] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1ms")
    ).astype("int64")

    df_4h = df_4h[df_4h["close_ts"] <= last_closed_ts].reset_index(drop=True)
    if len(df_4h) < 55:
        return "NEUTRAL"

    df_4h["ema21"] = df_4h["close"].ewm(span=21, adjust=False).mean()
    df_4h["ema50"] = df_4h["close"].ewm(span=50, adjust=False).mean()

    last = df_4h.iloc[-1]
    if last["close"] > last["ema50"] and last["ema21"] > last["ema50"]:
        return "LONG"
    if last["close"] < last["ema50"] and last["ema21"] < last["ema50"]:
        return "SHORT"
    return "NEUTRAL"


def add_1h_indicators(df):
    df = df.copy()
    hl = df["high"] - df["low"]
    hc = (df["high"] - df["close"].shift(1)).abs()
    lc = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    df["vol_ma"] = df["volume"].rolling(20).mean()
    df["prev_24_low"] = df["low"].shift(1).rolling(24).min()
    df["prev_24_high"] = df["high"].shift(1).rolling(24).max()
    df["prev_6_min_close"] = df["close"].shift(1).rolling(6).min()
    df["prev_6_max_close"] = df["close"].shift(1).rolling(6).max()
    return df


def analyze_symbol(symbol, df_1h_closed, live_price, btc_bias):
    now_ms = int(time.time() * 1000)
    last_close_ts = int(df_1h_closed["close_ts"].iloc[-1])
    age_min = (now_ms - last_close_ts) / 60000.0
    if age_min > 70:
        return None

    htf_bias = get_4h_bias(df_1h_closed)
    if htf_bias == "NEUTRAL":
        return None

    df = add_1h_indicators(df_1h_closed)
    row = df.iloc[-1]

    atr = float(row["atr"])
    entry = float(row["close"])
    vol_ma = float(row["vol_ma"])
    if pd.isna(atr) or atr <= 0 or pd.isna(vol_ma) or vol_ma <= 0:
        return None

    vol_ratio = float(row["volume"]) / vol_ma
    if vol_ratio < 1.1:
        return None

    direction = None
    sl = None
    swept_level = None

    if htf_bias == "LONG" and btc_bias != "SHORT":
        fresh = row["prev_6_min_close"] > row["prev_24_low"]
        sweep = (row["low"] < row["prev_24_low"]) and (entry > row["prev_24_low"])
        bull_close = entry > row["open"]
        if fresh and sweep and bull_close:
            direction = "LONG"
            sl = float(row["low"]) - 0.5 * atr
            swept_level = float(row["prev_24_low"])

    elif htf_bias == "SHORT" and btc_bias != "LONG":
        fresh = row["prev_6_max_close"] < row["prev_24_high"]
        sweep = (row["high"] > row["prev_24_high"]) and (entry < row["prev_24_high"])
        bear_close = entry < row["open"]
        if fresh and sweep and bear_close:
            direction = "SHORT"
            sl = float(row["high"]) + 0.5 * atr
            swept_level = float(row["prev_24_high"])

    if direction is None:
        return None

    risk = (entry - sl) if direction == "LONG" else (sl - entry)
    risk_pct = (risk / entry) * 100.0
    if risk <= 0 or not (MIN_RISK_PCT <= risk_pct <= MAX_RISK_PCT):
        return None

    if direction == "LONG":
        be_price = entry + BE_TRIGGER_R * risk
        tp1 = entry + 2.0 * risk
        tp2 = entry + 3.0 * risk
    else:
        be_price = entry - BE_TRIGGER_R * risk
        tp1 = entry - 2.0 * risk
        tp2 = entry - 3.0 * risk

    trail_dist = TRAIL_ATR_MULT * atr
    trail_pct = (trail_dist / entry) * 100.0
    candle_time = datetime.fromtimestamp(last_close_ts / 1000.0, tz=timezone.utc).strftime("%H:%M UTC")

    return {
        "symbol": symbol,
        "direction": direction,
        "htf_bias": htf_bias,
        "entry": entry,
        "live_price": live_price,
        "sl": sl,
        "risk_pct": round(risk_pct, 2),
        "be_price": be_price,
        "tp1": tp1,
        "tp2": tp2,
        "swept_level": swept_level,
        "vol_ratio": round(vol_ratio, 2),
        "trail_dist": trail_dist,
        "trail_pct": round(trail_pct, 2),
        "candle_time": candle_time,
    }


def run_scanner():
    ex, ex_name = connect_exchange()
    btc_df, btc_live = fetch_1h_df(ex, "BTC/USDT")
    if btc_df is None:
        print("داده BTC دریافت نشد.")
        return

    btc_bias = get_4h_bias(btc_df)
    print(f"جهت 4H بیت‌کوین: {btc_bias} | شروع اسکن {len(SYMBOLS)} ارز روی تایم‌فریم 1H/4H...")

    signals = []
    for sym in SYMBOLS:
        if sym == "BTC/USDT":
            df_1h, live_p = btc_df, btc_live
        else:
            df_1h, live_p = fetch_1h_df(ex, sym)
        if df_1h is None:
            print(f"  - خطا در دریافت {sym}")
            continue
        sig = analyze_symbol(sym, df_1h, live_p, btc_bias)
        if sig:
            signals.append(sig)
            print(f"  ✅ سیگنال یافت شد: {sym} ({sig['direction']})")

    if not signals:
        print("در کندل ۱ ساعته اخیر هیچ سویپ نقدینگی معتبری مطابق L4_Trend_StopHunt رخ نداد.")
        return

    now_str = datetime.now(timezone.utc).strftime("%H:%M UTC")
    lines = [
        f"🎯 <b>اسکنر نقدینگی L4 (1H / 4H)</b>",
        f"🏦 صرافی: <b>{ex_name}</b> | روند BTC 4H: <b>{btc_bias}</b>",
        f"🕒 ساعت: <code>{now_str}</code>",
        "━━━━━━━━━━━━━━━━━━━━",
    ]

    for s in signals:
        icon = "🟢 LONG" if s["direction"] == "LONG" else "🔴 SHORT"
        lines.append(
            f"<b>{s['symbol']}</b> | {icon}\n"
            f"💧 نقدینگی جمع‌شده (24H): <code>{fmt_price(s['swept_level'])}</code>\n"
            f"🎯 ورود (کلوز کندل {s['candle_time']}): <code>{fmt_price(s['entry'])}</code>\n"
            f"📍 قیمت لحظ
