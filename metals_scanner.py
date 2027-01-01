import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# خواندن امن اطلاعات تلگرام از Secrets مخزن
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "").strip()

HTF_TIMEFRAME = "1h"     # تایم‌فریم ساختار
LTF_TIMEFRAME = "15m"    # تایم‌فریم ورود
MIN_SCORE = 75           # فیلتر سخت‌گیرانه ۷۵

METALS = {
    "GOLD (XAU)": {
        "ticker": "GC=F",
        "min_risk_pct": 0.12,
        "max_risk_pct": 1.20,
        "decimals": 2,
    },
    "SILVER (XAG)": {
        "ticker": "SI=F",
        "min_risk_pct": 0.25,
        "max_risk_pct": 2.20,
        "decimals": 3,
    },
}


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
        print("پیام طلا و نقره با موفقیت به تلگرام ارسال شد.")


def get_session_info():
    hour = datetime.now(timezone.utc).hour
    if 7 <= hour < 11:
        return "London Killzone", True
    elif 12 <= hour < 17:
        return "New York Killzone", True
    elif 17 <= hour < 21:
        return "NY Afternoon", False
    return "Asian / Off-Session", False


def fetch_metal_df(ticker, interval, period):
    df = yf.Ticker(ticker).history(period=period, interval=interval)
    if df is None or df.empty or len(df) < 60:
        return None
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    df = df.rename(columns={
        "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"
    })
    return df[["open", "high", "low", "close", "volume"]].dropna()


def is_market_open(df_ltf):
    last_ts = df_ltf.index[-1].to_pydatetime()
    age_minutes = (datetime.now(timezone.utc) - last_ts).total_seconds() / 60
    return age_minutes <= 45


def add_indicators(df):
    df = df.copy()
    df["ema21"] = df["close"].ewm(span=21, adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
    hl = df["high"] - df["low"]
    hc = (df["high"] - df["close"].shift()).abs()
    lc = (df["low"] - df["close"].shift()).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    df["body"] = (df["close"] - df["open"]).abs()
    return df


def get_swings(df, window=2):
    swing_highs, swing_lows = [], []
    highs = df["high"].values
    lows = df["low"].values
    for i in range(window, len(df) - window):
        if highs[i] == np.max(highs[i - window : i + window + 1]):
            swing_highs.append((i, highs[i]))
        if lows[i] == np.min(lows[i - window : i + window + 1]):
            swing_lows.append((i, lows[i]))
    return swing_highs, swing_lows


def detect_choch(df, swing_highs, swing_lows):
    bull_choch, bear_choch = False, False
    recent = df.iloc[-3:]
    prev_close = df["close"].iloc[-4]
    if swing_highs:
        last_sh = swing_highs[-1][1]
        if prev_close <= last_sh and (recent["close"] > last_sh).any():
            bull_choch = True
    if swing_lows:
        last_sl = swing_lows[-1][1]
        if prev_close >= last_sl and (recent["close"] < last_sl).any():
            bear_choch = True
    return bull_choch, bear_choch


def find_valid_order_block(df, direction, live_price):
    sub = df.iloc[-25:].reset_index(drop=True)
    atr = sub["atr"].iloc[-1]
    for i in range(len(sub) - 2, 2, -1):
        candle = sub.iloc[i]
        candle_atr = candle["atr"]
        if pd.isna(candle_atr) or candle_atr <= 0:
            continue
        if direction == "LONG":
            if candle["close"] > candle["open"] and candle["body"] >= 1.2 * candle_atr:
                for j in range(i - 1, max(0, i - 4), -1):
                    ob = sub.iloc[j]
                    if ob["close"] < ob["open"]:
                        ob_low, ob_high = ob["low"], ob["high"]
                        after_ob = sub.iloc[i + 1 :]
                        if len(after_ob) > 0 and (after_ob["close"] < ob_low).any():
                            break
                        if ob_low - 0.3 * atr <= live_price <= ob_high + 0.7 * atr:
                            return (ob_low, ob_high)
                        break
        else:
            if candle["close"] < candle["open"] and candle["body"] >= 1.2 * candle_atr:
                for j in range(i - 1, max(0, i - 4), -1):
                    ob = sub.iloc[j]
                    if ob["close"] > ob["open"]:
                        ob_low, ob_high = ob["low"], ob["high"]
                        after_ob = sub.iloc[i + 1 :]
                        if len(after_ob) > 0 and (after_ob["close"] > ob_high).any():
                            break
                        if ob_low - 0.7 * atr <= live_price <= ob_high + 0.3 * atr:
                            return (ob_low, ob_high)
                        break
    return None


def check_fvg(df, direction, live_price):
    sub = df.iloc[-15:].reset_index(drop=True)
    atr = sub["atr"].iloc[-1]
    for i in range(len(sub) - 1, 1, -1):
        if direction == "LONG":
            if sub["low"].iloc[i] > sub["high"].iloc[i - 2]:
                z_low, z_high = sub["high"].iloc[i - 2], sub["low"].iloc[i]
                if z_low - 0.4 * atr <= live_price <= z_high + 0.4 * atr:
                    return True
        else:
            if sub["high"].iloc[i] < sub["low"].iloc[i - 2]:
                z_low, z_high = sub["high"].iloc[i], sub["low"].iloc[i - 2]
                if z_low - 0.4 * atr <= live_price <= z_high + 0.4 * atr:
                    return True
    return False


def get_htf_bias(df_htf):
    h_last = df_htf.iloc[-1]
    if h_last["close"] > h_last["ema21"] and h_last["ema21"] > h_last["ema50"]:
        return "LONG"
    if h_last["close"] < h_last["ema21"] and h_last["ema21"] < h_last["ema50"]:
        return "SHORT"
    return "NEUTRAL"


def analyze_metal(name, cfg, raw_htf, raw_ltf, peer_bias, in_killzone):
    live_price = float(raw_ltf["close"].iloc[-1])

    df_htf = add_indicators(raw_htf.iloc[:-1].reset_index(drop=True))
    df_ltf = add_indicators(raw_ltf.iloc[:-1].reset_index(drop=True))

    atr = float(df_ltf["atr"].iloc[-1])
    if pd.isna(atr) or atr <= 0:
        return None

    htf_bias = get_htf_bias(df_htf)
    swing_highs, swing_lows = get_swings(df_ltf.iloc[:-3], window=2)
    if not swing_highs or not swing_lows:
        return None

    recent = df_ltf.iloc[-3:]
    last_sh = float(swing_highs[-1][1])
    last_sl = float(swing_lows[-1][1])

    bull_sweep = any((recent["low"] < last_sl) & (recent["close"] > last_sl))
    bear_sweep = any((recent["high"] > last_sh) & (recent["close"] < last_sh))
    bull_choch, bear_choch = detect_choch(df_ltf, swing_highs, swing_lows)

    best_setup = None
    for direction in ["LONG", "SHORT"]:
        score = 0
        tags = []
        ob_zone = find_valid_order_block(df_ltf, direction, live_price)
        has_fvg = check_fvg(df_ltf, direction, live_price)

        if direction == "LONG":
            if bull_choch: score += 25; tags.append("CHoCH")
            if bull_sweep: score += 20; tags.append("Sweep")
            if ob_zone:    score += 20; tags.append("OB")
            if htf_bias == "LONG": score += 15; tags.append("1H Bull")
            if has_fvg:    score += 10; tags.append("FVG")
            if in_killzone: score += 5; tags.append("Killzone")
            if peer_bias == "LONG": score += 5; tags.append("Metals Sync")

            sl_candidates = [float(recent["low"].min()), last_sl]
            if ob_zone: sl_candidates.append(float(ob_zone[0]))
            sl = min(sl_candidates) - (0.30 * atr)
            risk = live_price - sl
            risk_pct = (risk / live_price) * 100
            if risk <= 0 or not (cfg["min_risk_pct"] <= risk_pct <= cfg["max_risk_pct"]):
                continue
            tp1, tp2, tp3 = live_price + 1.5 * risk, live_price + 2.5 * risk, live_price + 3.5 * risk
        else:
            if bear_choch: score += 25; tags.append("CHoCH")
            if bear_sweep: score += 20; tags.append("Sweep")
            if ob_zone:    score += 20; tags.append("OB")
            if htf_bias == "SHORT": score += 15; tags.append("1H Bear")
            if has_fvg:    score += 10; tags.append("FVG")
            if in_killzone: score += 5; tags.append("Killzone")
            if peer_bias == "SHORT": score += 5; tags.append("Metals Sync")

            sl_candidates = [float(recent["high"].max()), last_sh]
            if ob_zone: sl_candidates.append(float(ob_zone[1]))
            sl = max(sl_candidates) + (0.30 * atr)
            risk = sl - live_price
            risk_pct = (risk / live_price) * 100
            if risk <= 0 or not (cfg["min_risk_pct"] <= risk_pct <= cfg["max_risk_pct"]):
                continue
            tp1, tp2, tp3 = live_price - 1.5 * risk, live_price - 2.5 * risk, live_price - 3.5 * risk

        if score >= MIN_SCORE:
            if best_setup is None or score > best_setup["score"]:
                d = cfg["decimals"]
                best_setup = {
                    "name": name,
                    "ticker": cfg["ticker"],
                    "direction": direction,
                    "score": score,
                    "entry": f"{live_price:.{d}f}",
                    "sl": f"{sl:.{d}f}",
                    "risk_usd": f"{risk:.{d}f}",
                    "risk_pct": round(risk_pct, 2),
                    "tp1": f"{tp1:.{d}f}",
                    "tp2": f"{tp2:.{d}f}",
                    "tp3": f"{tp3:.{d}f}",
                    "tags": " + ".join(tags),
                }
    return best_setup


def run_metals_scan():
    session_name, in_killzone = get_session_info()
    print(f"شروع بررسی طلا و نقره ({LTF_TIMEFRAME}/{HTF_TIMEFRAME}) | سشن: {session_name}")

    data_map = {}
    htf_biases = {}

    for name, cfg in METALS.items():
        raw_htf = fetch_metal_df(cfg["ticker"], HTF_TIMEFRAME, period="30d")
        raw_ltf = fetch_metal_df(cfg["ticker"], LTF_TIMEFRAME, period="10d")
        if raw_htf is None or raw_ltf is None:
            print(f"داده {name} دریافت نشد.")
            continue
        if not is_market_open(raw_ltf):
            print(f"بازار {name} در حال حاضر بسته است.")
            continue
        data_map[name] = (raw_htf, raw_ltf)
        htf_biases[name] = get_htf_bias(add_indicators(raw_htf.iloc[:-1]))

    if not data_map:
        print("بازار فلزات فعلاً بسته است. اسکن متوقف شد.")
        return

    setups = []
    for name, (raw_htf, raw_ltf) in data_map.items():
        peer_name = "SILVER (XAG)" if name == "GOLD (XAU)" else "GOLD (XAU)"
        peer_bias = htf_biases.get(peer_name, "NEUTRAL")
        res = analyze_metal(name, METALS[name], raw_htf, raw_ltf, peer_bias, in_killzone)
        if res:
            setups.append(res)

    if not setups:
        print(f"هیچ ستاپ ۱۵ دقیقه‌ای بالای امتیاز {MIN_SCORE} روی طلا و نقره یافت نشد.")
        return

    now_str = datetime.now(timezone.utc).strftime("%H:%M UTC")
    lines = [
        f"🥇 <b>اسکنر طلا و نقره ({LTF_TIMEFRAME}/{HTF_TIMEFRAME})</b>",
        f"🕒 زمان: <code>{now_str}</code> | سشن: <b>{session_name}</b>",
        "━━━━━━━━━━━━━━━━━━━━",
    ]
    for s in setups:
        icon = "🟢 LONG" if s["direction"] == "LONG" else "🔴 SHORT"
        lines.append(
            f"<b>{s['name']}</b> ({s['ticker']}) | {icon} (امتیاز: <b>{s['score']}/100</b>)\n"
            f"🎯 Entry: <code>{s['entry']}</code>\n"
            f"🛑 SL: <code>{s['sl']}</code> (فاصله: ${s['risk_usd']} / {s['risk_pct']}%)\n"
            f"✅ TP1: <code>{s['tp1']}</code> | TP2: <code>{s['tp2']}</code> | TP3: <code>{s['tp3']}</code>\n"
            f"📌 تاییدیه‌ها: <i>{s['tags']}</i>\n"
        )
    lines.append("<i>* قیمت‌ها بر پایه فیوچرز (GC/SI) است؛ فاصله SL را روی بروکر خود تطبیق دهید.</i>")

    msg = "\n".join(lines)
    print(msg)
    send_telegram_message(msg)


if __name__ == "__main__":
    run_metals_scan()
