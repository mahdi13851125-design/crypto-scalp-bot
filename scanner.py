import os
import time
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

import ccxt
import numpy as np
import pandas as pd
import requests

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "").strip()

EXCHANGE_FALLBACKS = ['okx', 'bitget', 'gateio']
HTF_TIMEFRAME = '15m'
LTF_TIMEFRAME = '5m'
MIN_24H_VOLUME = 10_000_000
MAX_SYMBOLS_TO_SCAN = 100
TOP_N_SETUPS = 5
MIN_SCORE = 60

MIN_RISK_PCT = 0.15
MAX_RISK_PCT = 2.20
STABLECOINS = {'USDC', 'FDUSD', 'TUSD', 'DAI', 'USDE', 'PYUSD', 'USDP', 'EUR', 'USTC'}


def fmt_price(p):
    if p < 0.001:
        return f"{p:.7f}"
    elif p < 0.1:
        return f"{p:.5f}"
    elif p < 10:
        return f"{p:.4f}"
    elif p < 1000:
        return f"{p:.3f}"
    return f"{p:.2f}"


def get_usd_volume(ticker):
    if not ticker:
        return 0.0
    qv = ticker.get('quoteVolume')
    if qv is not None and float(qv) > 0:
        return float(qv)
    info = ticker.get('info') or {}
    last_p = float(ticker.get('last') or info.get('last') or 0)
    vol_ccy = float(info.get('volCcy24h') or ticker.get('baseVolume') or 0)
    if vol_ccy > 0 and last_p > 0:
        return vol_ccy * last_p
    return 0.0


def send_telegram_message(text):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("خطا: متغیرهای TELEGRAM_BOT_TOKEN یا TELEGRAM_CHAT_ID در Secrets پیدا نشدند.")
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True
    }
    r = requests.post(url, json=payload, timeout=15)
    if r.status_code != 200:
        print(f"خطا در ارسال به تلگرام: {r.text}")
    else:
        print("پیام با موفقیت به تلگرام ارسال شد.")


def fetch_df(exchange, symbol, timeframe, limit=120):
    ohlcv = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    if not ohlcv or len(ohlcv) < 60:
        return None
    return pd.DataFrame(ohlcv, columns=['ts', 'open', 'high', 'low', 'close', 'volume'])


def add_indicators(df):
    df = df.copy()
    df['ema21'] = df['close'].ewm(span=21, adjust=False).mean()
    df['ema50'] = df['close'].ewm(span=50, adjust=False).mean()
    hl = df['high'] - df['low']
    hc = (df['high'] - df['close'].shift()).abs()
    lc = (df['low'] - df['close'].shift()).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    df['atr'] = tr.rolling(14).mean()
    df['body'] = (df['close'] - df['open']).abs()
    df['vol_ma'] = df['volume'].rolling(20).mean()
    return df


def get_swings(df, window=2):
    swing_highs, swing_lows = [], []
    highs = df['high'].values
    lows = df['low'].values
    for i in range(window, len(df) - window):
        if highs[i] == np.max(highs[i - window : i + window + 1]):
            swing_highs.append((i, highs[i]))
        if lows[i] == np.min(lows[i - window : i + window + 1]):
            swing_lows.append((i, lows[i]))
    return swing_highs, swing_lows


def detect_choch(df, swing_highs, swing_lows):
    bull_choch, bear_choch = False, False
    recent = df.iloc[-3:]
    prev_close = df['close'].iloc[-4]
    if swing_highs:
        last_sh = swing_highs[-1][1]
        if prev_close <= last_sh and (recent['close'] > last_sh).any():
            bull_choch = True
    if swing_lows:
        last_sl = swing_lows[-1][1]
        if prev_close >= last_sl and (recent['close'] < last_sl).any():
            bear_choch = True
    return bull_choch, bear_choch


def find_valid_order_block(df, direction, live_price):
    sub = df.iloc[-25:].reset_index(drop=True)
    atr = sub['atr'].iloc[-1]
    for i in range(len(sub) - 2, 2, -1):
        candle = sub.iloc[i]
        candle_atr = candle['atr']
        if pd.isna(candle_atr) or candle_atr <= 0:
            continue
        if direction == 'LONG':
            if candle['close'] > candle['open'] and candle['body'] >= 1.2 * candle_atr:
                for j in range(i - 1, max(0, i - 4), -1):
                    ob = sub.iloc[j]
                    if ob['close'] < ob['open']:
                        ob_low, ob_high = ob['low'], ob['high']
                        after_ob = sub.iloc[i + 1:]
                        if len(after_ob) > 0 and (after_ob['close'] < ob_low).any():
                            break
                        if ob_low - 0.3 * atr <= live_price <= ob_high + 0.7 * atr:
                            return (ob_low, ob_high)
                        break
        else:
            if candle['close'] < candle['open'] and candle['body'] >= 1.2 * candle_atr:
                for j in range(i - 1, max(0, i - 4), -1):
                    ob = sub.iloc[j]
                    if ob['close'] > ob['open']:
                        ob_low, ob_high = ob['low'], ob['high']
                        after_ob = sub.iloc[i + 1:]
                        if len(after_ob) > 0 and (after_ob['close'] > ob_high).any():
                            break
                        if ob_low - 0.7 * atr <= live_price <= ob_high + 0.3 * atr:
                            return (ob_low, ob_high)
                        break
    return None


def check_fvg(df, direction, live_price):
    sub = df.iloc[-15:].reset_index(drop=True)
    atr = sub['atr'].iloc[-1]
    for i in range(len(sub) - 1, 1, -1):
        if direction == 'LONG':
            if sub['low'].iloc[i] > sub['high'].iloc[i - 2]:
                z_low, z_high = sub['high'].iloc[i - 2], sub['low'].iloc[i]
                if z_low - 0.4 * atr <= live_price <= z_high + 0.4 * atr:
                    return True
        else:
            if sub['high'].iloc[i] < sub['low'].iloc[i - 2]:
                z_low, z_high = sub['high'].iloc[i], sub['low'].iloc[i - 2]
                if z_low - 0.4 * atr <= live_price <= z_high + 0.4 * atr:
                    return True
    return False


def analyze_symbol(exchange, symbol, btc_bias):
    raw_htf = fetch_df(exchange, symbol, HTF_TIMEFRAME, limit=120)
    raw_ltf = fetch_df(exchange, symbol, LTF_TIMEFRAME, limit=100)
    if raw_htf is None or raw_ltf is None:
        return None

    live_price = raw_ltf['close'].iloc[-1]
    df_htf = add_indicators(raw_htf.iloc[:-1].reset_index(drop=True))
    df_ltf = add_indicators(raw_ltf.iloc[:-1].reset_index(drop=True))

    atr = df_ltf['atr'].iloc[-1]
    if pd.isna(atr) or atr <= 0:
        return None

    h_last = df_htf.iloc[-1]
    htf_bull = h_last['close'] > h_last['ema21'] and h_last['ema21'] > h_last['ema50']
    htf_bear = h_last['close'] < h_last['ema21'] and h_last['ema21'] < h_last['ema50']

    swing_highs, swing_lows = get_swings(df_ltf.iloc[:-3], window=2)
    if not swing_highs or not swing_lows:
        return None

    recent = df_ltf.iloc[-3:]
    last_sh = swing_highs[-1][1]
    last_sl = swing_lows[-1][1]

    bull_sweep = any((recent['low'] < last_sl) & (recent['close'] > last_sl))
    bear_sweep = any((recent['high'] > last_sh) & (recent['close'] < last_sh))
    bull_choch, bear_choch = detect_choch(df_ltf, swing_highs, swing_lows)
    vol_spike = (recent['volume'] > 1.5 * recent['vol_ma']).any()

    best_setup = None
    for direction in ['LONG', 'SHORT']:
        score = 0
        tags = []
        ob_zone = find_valid_order_block(df_ltf, direction, live_price)
        has_fvg = check_fvg(df_ltf, direction, live_price)

        if direction == 'LONG':
            if bull_choch: score += 25; tags.append("CHoCH")
            if bull_sweep: score += 20; tags.append("Sweep")
            if ob_zone:    score += 20; tags.append("OB")
            if htf_bull:   score += 15; tags.append("15m Bull")
            if has_fvg:    score += 10; tags.append("FVG")
            if vol_spike:  score += 5;  tags.append("Vol")
            if btc_bias == 'LONG': score += 5; tags.append("BTC")

            sl_candidates = [recent['low'].min(), last_sl]
            if ob_zone: sl_candidates.append(ob_zone[0])
            sl = min(sl_candidates) - (0.35 * atr)
            risk = live_price - sl
            risk_pct = (risk / live_price) * 100
            if risk <= 0 or not (MIN_RISK_PCT <= risk_pct <= MAX_RISK_PCT):
                continue
            tp1, tp2, tp3 = live_price + 1.5 * risk, live_price + 2.5 * risk, live_price + 3.5 * risk
        else:
            if bear_choch: score += 25; tags.append("CHoCH")
            if bear_sweep: score += 20; tags.append("Sweep")
            if ob_zone:    score += 20; tags.append("OB")
            if htf_bear:   score += 15; tags.append("15m Bear")
            if has_fvg:    score += 10; tags.append("FVG")
            if vol_spike:  score += 5;  tags.append("Vol")
            if btc_bias == 'SHORT': score += 5; tags.append("BTC")

            sl_candidates = [recent['high'].max(), last_sh]
            if ob_zone: sl_candidates.append(ob_zone[1])
            sl = max(sl_candidates) + (0.35 * atr)
            risk = sl - live_price
            risk_pct = (risk / live_price) * 100
            if risk <= 0 or not (MIN_RISK_PCT <= risk_pct <= MAX_RISK_PCT):
                continue
            tp1, tp2, tp3 = live_price - 1.5 * risk, live_price - 2.5 * risk, live_price - 3.5 * risk

        if score >= MIN_SCORE:
            if best_setup is None or score > best_setup['score']:
                best_setup = {
                    'symbol': symbol.replace(':USDT', ''),
                    'direction': direction,
                    'score': score,
                    'entry': live_price,
                    'sl': sl,
                    'tp1': tp1,
                    'tp2': tp2,
                    'tp3': tp3,
                    'risk_pct': round(risk_pct, 2),
                    'tags': ' + '.join(tags)
                }
    return best_setup


def connect_exchange():
    for ex_id in EXCHANGE_FALLBACKS:
        try:
            ex_class = getattr(ccxt, ex_id)
            ex = ex_class({'enableRateLimit': True, 'options': {'defaultType': 'swap'}})
            markets = ex.load_markets()
            tickers = ex.fetch_tickers()
            print(f"اتصال موفق به صرافی {ex_id.upper()}")
            return ex, markets, tickers, ex_id.upper()
        except Exception as e:
            print(f"عدم اتصال به {ex_id}: {e}")
    raise RuntimeError("اتصال به هیچ‌یک از صرافی‌ها برقرار نشد.")


def build_telegram_report(top_setups, btc_bias, ex_name):
    now_str = datetime.now(timezone.utc).strftime("%H:%M UTC")
    lines = [
        f"⚡ <b>اسکنر اسکلپ کریپتو ({LTF_TIMEFRAME}/{HTF_TIMEFRAME} - {ex_name})</b>",
        f"🕒 زمان: <code>{now_str}</code> | جهت BTC: <b>{btc_bias}</b>",
        "━━━━━━━━━━━━━━━━━━━━"
    ]
    for i, s in enumerate(top_setups, 1):
        icon = "🟢 LONG" if s['direction'] == 'LONG' else "🔴 SHORT"
        lines.append(
            f"<b>{i}. {s['symbol']}</b> | {icon} (امتیاز: <b>{s['score']}/100</b>)\n"
            f"🎯 Entry: <code>{fmt_price(s['entry'])}</code>\n"
            f"🛑 SL: <code>{fmt_price(s['sl'])}</code> ({s['risk_pct']}%)\n"
            f"✅ TP1: <code>{fmt_price(s['tp1'])}</code> | TP2: <code>{fmt_price(s['tp2'])}</code> | TP3: <code>{fmt_price(s['tp3'])}</code>\n"
            f"📌 تاییدیه‌ها: <i>{s['tags']}</i>\n"
        )
    return "\n".join(lines)


def run_scalp_scan():
    start_t = time.time()
    exchange, markets, tickers, ex_name = connect_exchange()

    btc_sym = 'BTC/USDT:USDT' if 'BTC/USDT:USDT' in markets else 'BTC/USDT'
    df_btc = add_indicators(fetch_df(exchange, btc_sym, HTF_TIMEFRAME, limit=100).iloc[:-1])
    btc_bias = 'LONG' if df_btc['close'].iloc[-1] > df_btc['ema21'].iloc[-1] else 'SHORT'

    candidates = []
    for sym, m in markets.items():
        if not m.get('active') or not m.get('swap') or m.get('quote') != 'USDT':
            continue
        if m.get('base') in STABLECOINS:
            continue
        vol = get_usd_volume(tickers.get(sym))
        if vol >= MIN_24H_VOLUME:
            candidates.append((sym, vol))

    if not candidates:
        for sym, m in markets.items():
            if m.get('active') and m.get('swap') and m.get('quote') == 'USDT' and m.get('base') not in STABLECOINS:
                candidates.append((sym, 0))

    candidates.sort(key=lambda x: x[1], reverse=True)
    if MAX_SYMBOLS_TO_SCAN:
        candidates = candidates[:MAX_SYMBOLS_TO_SCAN]

    print(f"شروع اسکن {len(candidates)} ارز (BTC {HTF_TIMEFRAME}: {btc_bias})...")

    setups = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(analyze_symbol, exchange, sym, btc_bias): sym for sym, _ in candidates}
        for fut in as_completed(futures):
            try:
                res = fut.result()
                if res:
                    setups.append(res)
            except Exception:
                continue

    elapsed = round(time.time() - start_t, 1)
    if not setups:
        print(f"اسکن در {elapsed} ثانیه تمام شد. هیچ ستاپ بالای {MIN_SCORE} یافت نشد.")
        return

    setups.sort(key=lambda x: x['score'], reverse=True)
    top_setups = setups[:TOP_N_SETUPS]
    print(f"{len(top_setups)} ستاپ برتر در {elapsed} ثانیه پیدا شد.")

    send_telegram_message(build_telegram_report(top_setups, btc_bias, ex_name))


if __name__ == "__main__":
    run_scalp_scan()
