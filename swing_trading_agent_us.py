import yfinance as yf
import pandas as pd
import ta
import time
import os
import requests
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

# =========================================
# SETTINGS
# =========================================

ACCOUNT_SIZE      = 30000
RISK_PER_TRADE    = 0.01
RR_RATIO          = 2.0           # backtest 2014-26: 2R wins more often than 2.5R for nearly the same profit
MAX_ATR_STOP      = 3.0
MIN_ATR_STOP      = 2.5           # stop never closer than 2.5x ATR — tighter stops got shaken out by normal noise
MAX_POSITION_PCT  = 0.15          # max 15% of account per trade
SCORE_THRESHOLD   = 22
# Score bar raised in weaker markets (on top of smaller size), as in the India agent
REGIME_THRESHOLD_BUMP = {"bull": 0, "caution": 3, "bear": 5}
REGIME_BREADTH_FLOOR  = {"bull": 40, "caution": 40, "bear": 15}   # % of S&P sample above EMA50
TOP_PICKS         = 5
MAX_PER_SECTOR    = 2

# Feature flags
EXPAND_UNIVERSE   = True          # Fetch S&P 500 dynamically (adds ~350 extra stocks)
NEWS_SENTIMENT    = True          # Score news headlines per pick
CHECK_15MIN       = True          # Confirm setup on 15-min chart before alerting
PORTFOLIO_FILE    = "positions.csv"
TRADE_LOG_FILE    = "trade_log.csv"
MAX_HOLD_DAYS     = 30            # close a signal as EXPIRED if neither stop nor target hit within this many calendar days
MIN_PERF_SAMPLE   = 8             # min unique closed signals before a setup/sector win rate is shown to Claude

# Portfolio risk limits
MAX_PORTFOLIO_HEAT  = 0.60        # max 60% of account deployed at once
MAX_SECTOR_HEAT     = 0.20        # max 20% of account in any one sector

TELEGRAM_TOKEN    = os.environ.get("TELEGRAM_TOKEN", "")
CHAT_ID           = os.environ.get("CHAT_ID", "")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
CLAUDE_MODEL      = "claude-opus-5-5"
CLAUDE_EFFORT     = "high"

# Entry is the live price, scored on completed daily bars. Skip a signal whose live price
# has already run this far above the signal close, or fallen this far below it.
MAX_CHASE_PCT     = 0.03
MAX_FADE_PCT      = 0.04
# A breakout that has already given back this much of its signal close is failing, not a
# better price; pullback setups keep MAX_FADE_PCT, since buying the dip is their point.
MAX_FADE_PCT_BREAKOUT = 0.02
BREAKOUT_SETUPS   = {"ATH Breakout", "Squeeze Breakout", "Volume Breakout"}
ET               = ZoneInfo("America/New_York")
US_CLOSE_ET       = (16, 0)       # a daily bar is complete after this time

# =========================================
# COMPLETED DAILY BARS
# =========================================

def completed_bars(df):
    """
    Return (bars, live_bar). During market hours yfinance's last daily row is today's
    unfinished bar: its volume covers only part of the session, so relative volume,
    candle shape and breakouts measured on it are wrong. Score on completed bars only;
    live_bar (or None) still gives the current price and today's low.
    """
    if df is None or df.empty:
        return df, None
    now  = datetime.now(ET)
    last = pd.Timestamp(df.index[-1])
    last_date = (last.tz_convert(ET) if last.tzinfo else last).date()
    session_over = (now.hour, now.minute) >= US_CLOSE_ET
    if last_date == now.date() and not session_over:
        return df.iloc[:-1], df.iloc[-1]
    return df, None

# =========================================
# TELEGRAM
# =========================================

def send_telegram(msg):
    try:
        url  = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
        resp = requests.post(url, data={"chat_id": CHAT_ID, "text": msg}, timeout=10)
        if not resp.ok:
            print(f"⚠️ Telegram error: {resp.status_code}")
    except Exception as e:
        print(f"⚠️ Telegram failed: {e}")

# =========================================
# BATCH DOWNLOAD HELPER
# =========================================
#
# The dynamic universe (see below) pulls in the full S&P 500 on top of the
# curated list — several hundred tickers. Downloading each one individually
# (the original approach) means several hundred separate network round trips
# per scan, which gets slower and more rate-limit-prone as the universe grows.
# This helper fetches many tickers in a handful of batched/threaded calls
# instead, and is reused for the main universe scan, market breadth, and
# sector rotation/strength checks.

def batch_download(tickers, period="2y", interval="1d", chunk_size=150):
    """
    Download OHLCV history for many tickers in as few yf.download() calls as
    possible. Returns dict {symbol: DataFrame} with flat OHLCV columns
    (dropna'd), only for symbols that returned usable data.
    """
    result  = {}
    tickers = list(dict.fromkeys(tickers))  # dedupe, preserve order
    for i in range(0, len(tickers), chunk_size):
        chunk = tickers[i:i + chunk_size]
        try:
            raw = yf.download(
                chunk, period=period, interval=interval,
                group_by="ticker", threads=True, progress=False,
            )
        except Exception as e:
            print(f"  ⚠️ batch download failed for chunk starting {chunk[0]}: {e}")
            continue
        if raw is None or raw.empty:
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            for sym in chunk:
                try:
                    sub = raw[sym].dropna(how="all")
                    if not sub.empty:
                        result[sym] = sub
                except Exception:
                    continue
        else:
            # yfinance collapses to single-level columns when a chunk has only 1 ticker
            sym = chunk[0]
            sub = raw.dropna(how="all")
            if not sub.empty:
                result[sym] = sub
    return result

# =========================================
# DYNAMIC UNIVERSE
# =========================================

# GICS sector name -> sector ETF code used in our system
GICS_TO_ETF = {
    "Information Technology":  "XLK",
    "Financials":               "XLF",
    "Energy":                   "XLE",
    "Health Care":              "XLV",
    "Industrials":              "XLI",
    "Utilities":                "XLU",
    "Materials":                "XLB",
    "Real Estate":              "XLRE",
    "Consumer Discretionary":   "XLY",
    "Consumer Staples":         "XLP",
    "Communication Services":   "XLC",
}

WIKI_SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
# GitHub's raw CSV mirror of the S&P 500 constituent list — used as a fallback
# if the Wikipedia table fetch/parse fails (structure changes, blocked UA, etc.)
FALLBACK_SP500_CSV = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"

def _parse_sp500_table(df, base_sector_map, extended):
    """Shared parsing logic: df must have Symbol / GICS Sector [/ GICS Sub-Industry]."""
    added = 0
    for _, row in df.iterrows():
        sym  = str(row.get("Symbol", "")).strip().replace(".", "-")
        gics = str(row.get("GICS Sector", "")).strip()
        sub  = str(row.get("GICS Sub-Industry", "")).strip()
        if not sym or sym.lower() == "nan" or sym in extended:
            continue
        # Route semiconductors/biotech to their dedicated ETFs (matches how
        # the curated list already treats e.g. NVDA->SMH, LLY->XBI) instead
        # of lumping every new IT/Health Care name into XLK/XLV.
        if "Semiconductor" in sub:
            etf = "SMH"
        elif "Biotechnology" in sub:
            etf = "XBI"
        else:
            etf = GICS_TO_ETF.get(gics, "OTHER")
        extended[sym] = etf
        added += 1
    return added

def get_dynamic_universe(base_sector_map):
    """
    Fetch S&P 500 constituents and return an extended sector_map that combines
    the curated base_sector_map with the broader S&P 500.

    Tries Wikipedia first (with a real browser User-Agent — Wikimedia can 403
    the default urllib/pandas UA with no headers), then falls back to a GitHub-
    hosted CSV mirror of the same list if that fails for any reason. Any failure
    here should never crash the scan — worst case we fall back to the curated
    list — but we print loudly so a silent 139-only universe doesn't go unnoticed.
    """
    print("\nFetching S&P 500 universe...")
    extended = dict(base_sector_map)   # start with curated list
    before   = len(extended)

    # ---- Attempt 1: Wikipedia constituents table ----
    try:
        headers = {"User-Agent": "Mozilla/5.0 (compatible; swing-trading-agent-us/1.0)"}
        resp = requests.get(WIKI_SP500_URL, headers=headers, timeout=15)
        resp.raise_for_status()
        tables = pd.read_html(resp.text, attrs={"id": "constituents"})
        df = tables[0]
        added = _parse_sp500_table(df, base_sector_map, extended)
        print(f"  Wikipedia OK — Curated: {before} | Added: {added} | Total: {len(extended)}")
        return extended
    except Exception as e:
        print(f"  ⚠️ Wikipedia fetch/parse failed ({type(e).__name__}: {e}) — trying fallback source...")

    # ---- Attempt 2: GitHub CSV mirror ----
    try:
        df = pd.read_csv(FALLBACK_SP500_CSV)
        df = df.rename(columns={"Sector": "GICS Sector", "Sub-Industry": "GICS Sub-Industry"})
        added = _parse_sp500_table(df, base_sector_map, extended)
        print(f"  Fallback CSV OK — Curated: {before} | Added: {added} | Total: {len(extended)}")
        return extended
    except Exception as e:
        print(f"  ⚠️ Fallback CSV also failed ({type(e).__name__}: {e}) — using curated list only ({before} stocks)")

    return extended

# =========================================
# VIX REGIME
# =========================================

def get_vix():
    try:
        df = yf.download("^VIX", period="5d", interval="1d", progress=False)
        df = df.dropna()
        df.columns = df.columns.get_level_values(0)
        vix = float(df['Close'].iloc[-1])
        print(f"VIX: {vix:.1f}")
        return vix
    except Exception:
        return 18.0

# =========================================
# MARKET BREADTH
# =========================================

def get_market_breadth():
    sp500_sample = [
        "AAPL","MSFT","NVDA","AMZN","META","GOOGL","BRK-B","LLY","JPM","V",
        "XOM","UNH","MA","JNJ","PG","HD","MRK","ABBV","CVX","KO",
        "PEP","AVGO","COST","WMT","BAC","CRM","TMO","ORCL","ACN","MCD",
        "CSCO","ABT","LIN","DHR","NEE","TXN","PM","WFC","UNP","RTX",
        "BMY","AMGN","QCOM","HON","INTU","IBM","GE","CAT","SPGI","ELV"
    ]
    above_50 = 0
    total    = 0
    frames = batch_download(sp500_sample, period="6mo", interval="1d")
    for sym in sp500_sample:
        try:
            df = frames.get(sym)
            if df is None or df.empty:
                continue
            df, _ = completed_bars(df.dropna())
            if df.empty or len(df) < 50:
                continue
            df['EMA50'] = ta.trend.ema_indicator(df['Close'], window=50)
            if float(df['Close'].iloc[-1]) > float(df['EMA50'].iloc[-1]):
                above_50 += 1
            total += 1
        except Exception:
            continue
    if total == 0:
        return 50
    pct = round((above_50 / total) * 100, 1)
    print(f"Market Breadth: {above_50}/{total} above EMA50 = {pct}%")
    return pct

# =========================================
# SECTOR ROTATION
# =========================================

def get_sector_rotation():
    """
    Computes 1-day, 1-week and 1-month returns per sector ETF (sector momentum),
    plus a volume-trend flag used to mark "hot" sectors. Also piggybacks the
    long-term EMA200 "sector strength" check onto the same download (strength_cache
    below), so sector_is_strong() no longer needs a separate fresh download per stock.

    Returns a 3-tuple:
      hot_sectors    - set of ETF tickers flagged as currently hot (rotation bonus)
      sector_perf    - dict {etf: {"name","ret_1d","ret_1w","ret_1m","vol_trend"}} —
                       used to attach sector momentum (SectorDay/SectorWeek) to picks
      strength_cache - dict {etf: bool} — close > EMA200, i.e. long-term sector strength
    """
    sector_etfs = {
        "XLK":"Technology",   "XLF":"Financials",
        "XLE":"Energy",       "XLV":"Healthcare",
        "XLI":"Industrials",  "XLU":"Utilities",
        "XLB":"Materials",    "XLRE":"Real Estate",
        "XLY":"Consumer Disc","XLP":"Consumer Staples",
        "XLC":"Communication","SMH":"Semiconductors",
        "ITA":"Defense",      "TAN":"Solar",
        "URA":"Nuclear",      "XBI":"Biotech",
    }
    hot_sectors    = set()
    sector_perf    = {}
    strength_cache = {}

    # One batched download for all sector ETFs (1y so EMA200 strength can be derived
    # from the same data — previously a separate fresh download per stock).
    etf_frames = batch_download(list(sector_etfs.keys()), period="1y", interval="1d")

    for etf, name in sector_etfs.items():
        try:
            df = etf_frames.get(etf)
            if df is None or df.empty:
                continue
            df, _ = completed_bars(df.dropna())   # partial-day volume would skew vol_trend
            if df.empty or len(df) < 21:
                continue
            ret_1d = float(df['Close'].pct_change(1).iloc[-1])
            ret_1w = float(df['Close'].pct_change(5).iloc[-1])
            ret_1m = float(df['Close'].pct_change(21).iloc[-1])
            avg_r  = float(df['Volume'].iloc[-5:].mean())
            avg_o  = float(df['Volume'].iloc[-21:-5].mean())
            vol_tr = avg_r / avg_o if avg_o > 0 else 1
            sector_perf[etf] = {
                "name": name, "ret_1d": ret_1d, "ret_1w": ret_1w,
                "ret_1m": ret_1m, "vol_trend": vol_tr
            }
            if len(df) >= 200:
                ema200 = ta.trend.ema_indicator(df['Close'], window=200)
                strength_cache[etf] = float(df['Close'].iloc[-1]) > float(ema200.iloc[-1])
            else:
                strength_cache[etf] = True
        except Exception:
            continue

    if not sector_perf:
        return hot_sectors, sector_perf, strength_cache

    all_1w = [v['ret_1w'] for v in sector_perf.values()]
    all_1m = [v['ret_1m'] for v in sector_perf.values()]
    med_1w = sorted(all_1w)[len(all_1w)//2]
    med_1m = sorted(all_1m)[len(all_1m)//2]
    print("\nSector Rotation:")
    for etf, d in sorted(sector_perf.items(), key=lambda x: x[1]['ret_1w'], reverse=True):
        is_hot = d['ret_1w'] > med_1w and d['ret_1m'] > med_1m and d['vol_trend'] > 0.9
        if is_hot:
            hot_sectors.add(etf)
        flag = "🔥" if is_hot else "  "
        print(f"  {flag} {etf:5} {d['name']:20} 1D:{d['ret_1d']:+.1%} 1W:{d['ret_1w']:+.1%} 1M:{d['ret_1m']:+.1%}")
    return hot_sectors, sector_perf, strength_cache

# =========================================
# CANDLE QUALITY
# =========================================

def candle_quality_score(df):
    score = 0
    try:
        c1 = df.iloc[-1]
        c2 = df.iloc[-2]
        c3 = df.iloc[-3]
        atr         = float(df['ATR'].iloc[-1]) if 'ATR' in df.columns else float(c1['High'] - c1['Low'])
        today_range = float(c1['High'] - c1['Low'])
        today_body  = abs(float(c1['Close'] - c1['Open']))
        today_upper = float(c1['High']) - max(float(c1['Close']), float(c1['Open']))
        close_pos   = ((float(c1['Close']) - float(c1['Low'])) / today_range) if today_range > 0 else 0.5

        if close_pos > 0.70:                                      score += 2
        elif close_pos > 0.50:                                    score += 1
        elif close_pos < 0.30:                                    score -= 2

        if today_range > 0 and today_upper / today_range > 0.40:  score -= 1
        if today_body > atr * 0.5:                                score += 1
        if float(c1['Open']) > float(c2['Close']) * 1.005:        score += 1
        if float(c1['Close']) > float(c2['High']):                score += 1

        bull = sum([
            float(c1['Close']) > float(c1['Open']),
            float(c2['Close']) > float(c2['Open']),
            float(c3['Close']) > float(c3['Open']),
        ])
        if bull == 3:    score += 1
        elif bull <= 1:  score -= 1

        if today_range > 0 and today_body / today_range < 0.10:   score -= 1  # doji
    except Exception:
        pass
    return score

# =========================================
# FUNDAMENTAL FILTER
# =========================================

SKIP_FUNDAMENTAL = {
    "SMH","SOXX","ITA","XAR","TAN","ICLN","URA","URNM",
    "ARKX","QTUM","XBI","XLU","XLI","GLD","IAU","SLV",
    "COPX","UFO","XLK","XLF","XLE","XLV","XLB","XLRE",
    "XLY","XLP","XLC","DRAM"
}

def passes_fundamental_filter(symbol):
    if symbol in SKIP_FUNDAMENTAL:
        return True
    try:
        info = yf.Ticker(symbol).info
        if not info:
            return True
        eps    = info.get("trailingEps", None)
        de     = info.get("debtToEquity", None)
        mktcap = info.get("marketCap", None)
        rev    = info.get("totalRevenue", None)
        if eps    is not None and eps    < -5:             return False
        if de     is not None and de     > 300:            return False
        if mktcap is not None and mktcap < 1_000_000_000: return False
        if rev    is not None and rev    <= 0:             return False
        return True
    except Exception:
        return True

# =========================================
# MARKET TREND
# =========================================

def get_market_regime():
    """
    Returns (regime, label, risk_multiplier), as in the India agent:
      'bull'    — S&P above EMA50 + EMA200 → full size
      'caution' — above EMA200 only        → half size, higher score bar
      'bear'    — below EMA200             → quarter size, highest score bar; the
                                             sector-strength check (sector ETF above
                                             its EMA200) leaves only sectors with
                                             their own uptrend.
    This used to be a yes/no "cash only" switch, which stopped all scanning whenever
    the S&P dipped under its EMA50 (no signals at all from mid-Nov 2026) and missed
    sectors still trending on their own.
    """
    df = yf.download("^GSPC", period="2y", interval="1d", progress=False)
    df = df.dropna()
    df.columns = df.columns.get_level_values(0)
    df, _ = completed_bars(df)
    if df.empty:
        return 'bear', 'Data error', 0
    df['EMA50']  = ta.trend.ema_indicator(df['Close'], window=50)
    df['EMA200'] = ta.trend.ema_indicator(df['Close'], window=200)
    latest = df.iloc[-1]
    close  = float(latest['Close'])
    e50    = float(latest['EMA50'])
    e200   = float(latest['EMA200'])
    print(f"S&P: {close:.0f} | EMA50: {e50:.0f} | EMA200: {e200:.0f}")
    if close > e50 and close > e200:
        return 'bull',    "Bullish (above EMA50 + EMA200)", 1.0
    if close > e200:
        return 'caution', "Caution (below EMA50, above EMA200) — half size", 0.5
    return 'bear',        "Bear market (below EMA200) — sector leaders only, ¼ size", 0.25

# =========================================
# SECTOR STRENGTH (long-term)
# =========================================

def sector_is_strong(etf_symbol):
    try:
        df = yf.download(etf_symbol, period="1y", interval="1d", progress=False)
        df = df.dropna()
        df.columns = df.columns.get_level_values(0)
        df, _ = completed_bars(df)
        if df.empty:
            return True
        df['EMA200'] = ta.trend.ema_indicator(df['Close'], window=200)
        return float(df['Close'].iloc[-1]) > float(df['EMA200'].iloc[-1])
    except Exception:
        return True

# =========================================
# EARNINGS FILTER
# =========================================

def is_near_earnings(symbol, days=12):
    # Note: yfinance's earnings calendar is a known weak spot — Yahoo doesn't always
    # populate it, and lookups occasionally raise (network hiccup, rate limit,
    # unexpected schema). We distinguish two cases:
    #   1. Lookup succeeds but there's genuinely no calendar data -> not a failure,
    #      don't skip.
    #   2. Lookup itself raises -> we couldn't verify earnings status at all -> FAIL
    #      CLOSED and skip the stock, rather than silently letting a possibly
    #      pre-earnings stock through.
    if symbol in SKIP_FUNDAMENTAL:
        return False
    try:
        cal = yf.Ticker(symbol).calendar
        if not cal:
            return False
        if isinstance(cal, dict):
            earn_dates = cal.get('Earnings Date', [])
            if not earn_dates:
                return False
            earn_date = pd.Timestamp(earn_dates[0]).date()
        else:
            if 'Earnings Date' not in cal.index:
                return False
            earn_date = pd.Timestamp(cal.loc['Earnings Date'].iloc[0]).date()
        # Look ahead only. A result already out is a known event, and post-earnings
        # moves are some of the best swing setups; the old abs() skipped them for 12 days.
        days_until = (earn_date - datetime.now(ET).date()).days
        if 0 <= days_until <= days:
            print(f"⚠️ {symbol} earnings in {days_until} days — skip")
            return True
        return False
    except Exception as e:
        print(f"⚠️ {symbol}: earnings lookup failed ({e}) — skipping to be safe")
        return True

# =========================================
# NEWS SENTIMENT
# =========================================

BULLISH_WORDS = [
    "upgrade", "beat", "beats", "record", "breakout", "surge", "surges",
    "growth", "strong", "buy", "bullish", "outperform", "raises", "raised",
    "expands", "partnership", "contract", "wins", "launch", "profit",
    "revenue beat", "guidance raised", "buyback", "dividend increase"
]
BEARISH_WORDS = [
    "downgrade", "miss", "misses", "cut", "cuts", "warning", "weak",
    "loss", "losses", "sell", "probe", "fine", "recall", "investigation",
    "layoff", "layoffs", "guidance cut", "revenue miss", "bankruptcy",
    "lawsuit", "fraud", "halt", "suspended"
]

def get_news_sentiment(symbol):
    """
    Fetch recent news headlines via yfinance and score them.
    Returns (score_int, label_str, headlines_list).
    Fail-open: returns (0, 'Neutral', []) on any error.
    """
    if symbol in SKIP_FUNDAMENTAL:
        return 0, "N/A", []
    try:
        ticker = yf.Ticker(symbol)
        news   = ticker.news
        if not news:
            return 0, "Neutral", []

        score     = 0
        headlines = []
        for article in news[:6]:
            # yfinance changed its news schema to nest fields under
            # article["content"]["title"] instead of a flat article["title"].
            # Handle both shapes so this doesn't silently go blank again if
            # the schema shifts back/forward.
            title = article.get("title") or article.get("content", {}).get("title", "")
            if not title:
                continue
            low = title.lower()
            for w in BULLISH_WORDS:
                if w in low:
                    score += 1
            for w in BEARISH_WORDS:
                if w in low:
                    score -= 1
            headlines.append(title)

        if score >= 2:
            label = "Positive"
        elif score <= -2:
            label = "Negative"
        elif score == 1:
            label = "Slightly Positive"
        elif score == -1:
            label = "Slightly Negative"
        else:
            label = "Neutral"

        return score, label, headlines[:3]

    except Exception:
        return 0, "Neutral", []

# =========================================
# 15-MIN CONFIRMATION
# =========================================

def completed_15m_bars(df):
    """Drop the last 15-min bar if it is still forming (its volume is only partial)."""
    last = pd.Timestamp(df.index[-1])
    now  = pd.Timestamp.now(tz=last.tz) if last.tzinfo else pd.Timestamp.now(tz=ET).tz_localize(None)
    return df.iloc[:-1] if last + pd.Timedelta(minutes=15) > now else df


def time_of_day_volume_ratio(df, n_bars=3):
    """
    Volume of the last n completed 15-min bars against the same clock times on earlier
    days. Intraday volume is U-shaped (heavy at the open and close, light at midday), so
    comparing mid-session bars with the last 20 bars, which include the opening rush,
    made almost every stock look "thin". Returns None when there are fewer than 2
    earlier days to compare with.
    """
    recent = df.iloc[-n_bars:]
    days   = df.index.normalize()
    today  = days[-1]
    cur, ref = 0.0, 0.0
    for ts, vol in recent['Volume'].items():
        same_slot = df[(df.index.time == ts.time()) & (days < today)]['Volume']
        if len(same_slot) < 2:
            return None
        cur += float(vol)
        ref += float(same_slot.mean())
    return cur / ref if ref > 0 else None


def passes_15min_check(symbol, daily_entry):
    """
    Confirm the daily setup is still valid on the 15-min chart.
    `daily_entry` is the signal (last completed) close, so drift measures the move since it.
    Checks: price proximity, MACD direction, RSI range, volume.
    Returns (passed: bool, reason: str).
    Fail-open: returns (True, 'Data unavailable') on any error.
    """
    try:
        df = yf.download(symbol, period="5d", interval="15m", progress=False)
        if df is None or df.empty or len(df) < 30:
            return True, "Data unavailable"

        df = df.dropna()
        df.columns = df.columns.get_level_values(0)
        if len(df) < 30:
            return True, "Insufficient bars"

        current_price = float(df['Close'].iloc[-1])   # live price, from the forming bar

        # 1. Price proximity: must be within 3% of the daily entry zone
        drift = (current_price - daily_entry) / daily_entry
        if drift > 0.03:
            return False, f"Price ran +{drift:.1%} above entry — chasing risk"
        if drift < -0.04:
            return False, f"Price dropped {drift:.1%} below entry — setup breaking"

        df = completed_15m_bars(df)                    # indicators on finished bars only

        # 2. MACD on 15-min must be bullish (above signal line)
        macd_line   = ta.trend.macd(df['Close'], window_slow=26, window_fast=12)
        macd_signal = ta.trend.macd_signal(df['Close'], window_slow=26, window_fast=12, window_sign=9)
        macd_ok     = float(macd_line.iloc[-1]) > float(macd_signal.iloc[-1])

        # 3. RSI on 15-min: momentum zone 45-78
        rsi    = ta.momentum.rsi(df['Close'], window=14)
        rsi_v  = float(rsi.iloc[-1])
        rsi_ok = 45 < rsi_v < 78

        # 4. Last 45 min of volume vs the same time of day on earlier days (at least 80%)
        vol_ratio = time_of_day_volume_ratio(df)
        if vol_ratio is None:   # not enough history: fall back to the last 20 bars
            avg_vol   = float(df['Volume'].iloc[-20:].mean())
            vol_ratio = float(df['Volume'].iloc[-3:].mean()) / avg_vol if avg_vol > 0 else 1.0
        vol_ok = vol_ratio >= 0.8

        fails = []
        if not macd_ok:  fails.append("15m MACD bearish")
        if not rsi_ok:   fails.append(f"15m RSI={rsi_v:.0f}")
        if not vol_ok:   fails.append(f"15m vol thin ({vol_ratio:.0%} of usual for this time)")

        if len(fails) >= 2:
            return False, " | ".join(fails)
        elif fails:
            return True, f"⚠️ Minor: {fails[0]}"
        else:
            return True, f"✅ RSI={rsi_v:.0f}, MACD bullish, vol OK"

    except Exception as e:
        return True, f"Check skipped ({e})"

# =========================================
# PORTFOLIO RISK
# =========================================

def get_portfolio_positions():
    """
    Read current open positions from positions.csv.
    Format: symbol, shares, entry_price, sector
    Returns dict keyed by symbol.
    """
    pos_file = Path(PORTFOLIO_FILE)
    if not pos_file.exists():
        return {}

    positions = {}
    try:
        with open(pos_file, newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                sym = row.get('symbol', '').strip().upper()
                if not sym:
                    continue
                try:
                    positions[sym] = {
                        'shares':  float(row.get('shares', 0)),   # INDmoney allows fractional shares
                        'entry':   float(row.get('entry_price', 0)),
                        'sector':  row.get('sector', 'OTHER').strip(),
                    }
                except (ValueError, KeyError):
                    continue
    except Exception as e:
        print(f"⚠️ Could not read {PORTFOLIO_FILE}: {e}")

    return positions

def get_portfolio_heat(positions):
    """
    Calculate total deployed capital and per-sector exposure.
    Returns (total_pct, sector_pct_dict, summary_str).
    """
    if not positions:
        return 0.0, {}, "No open positions"

    total_invested = 0.0
    sector_invested = {}

    for sym, pos in positions.items():
        value = pos['shares'] * pos['entry']
        total_invested += value
        sec = pos['sector']
        sector_invested[sec] = sector_invested.get(sec, 0.0) + value

    total_pct  = total_invested / ACCOUNT_SIZE
    sector_pct = {sec: v / ACCOUNT_SIZE for sec, v in sector_invested.items()}

    lines = [f"Portfolio heat: {total_pct:.0%} deployed (${total_invested:,.0f})"]
    for sec, pct in sorted(sector_pct.items(), key=lambda x: -x[1]):
        bar = "🔴" if pct > MAX_SECTOR_HEAT else "🟡" if pct > MAX_SECTOR_HEAT * 0.7 else "🟢"
        lines.append(f"  {bar} {sec}: {pct:.0%}")

    return total_pct, sector_pct, "\n".join(lines)

def pick_blocked_by_portfolio(pick, positions, sector_pct):
    """
    Return (blocked: bool, reason: str).
    Blocks if: symbol already held, sector over limit, or total heat too high.
    """
    sym    = pick['Symbol']
    sec    = pick['Sector']
    invest = pick['Invested']

    # Already holding this symbol
    if sym in positions:
        return True, f"{sym} already in portfolio"

    # Adding this pick would push sector over limit
    cur_sec_pct  = sector_pct.get(sec, 0.0)
    new_sec_pct  = cur_sec_pct + (invest / ACCOUNT_SIZE)
    if new_sec_pct > MAX_SECTOR_HEAT:
        return True, f"{sec} sector would be {new_sec_pct:.0%} > {MAX_SECTOR_HEAT:.0%} limit"

    return False, ""

# =========================================
# TRADE LOGGING
# =========================================

TRADE_LOG_FIELDS = [
    'date', 'symbol', 'sector', 'setup', 'score',
    'entry', 'stop', 'target', 'size', 'invested',
    'risk_usd', 'reward_usd', 'rr',
    'news_sentiment', 'confirmed_15m',
    'outcome', 'outcome_date', 'exit_price', 'pnl_usd', 'pnl_pct'
]

def get_open_signal_symbols():
    """Symbols with a logged signal that has not closed yet.

    The scan leaves these out: they were already alerted and the log tracks them at the
    original entry and stop. Re-alerting one as a fresh BUY at the live price (CCI, four
    times on 16-Dec) showed an entry, stop and size that nothing was tracking.
    """
    if not Path(TRADE_LOG_FILE).exists():
        return set()
    try:
        with open(TRADE_LOG_FILE, newline='') as f:
            return {r['symbol'] for r in csv.DictReader(f)
                    if r.get('symbol') and not (r.get('outcome') or '').strip()}
    except Exception as e:
        print(f"⚠️ Could not read trade log: {e}")
        return set()

def log_picks(picks, confirmed_map, sentiment_map):
    """Append picks to trade_log.csv.

    Skips a symbol that already has an open signal (no outcome yet) — re-logging it
    every run made one stop-out count as many losses in the win-rate stats.
    """
    log_file   = Path(TRADE_LOG_FILE)
    today_str  = datetime.now().strftime('%Y-%m-%d')
    file_exists = log_file.exists()

    # Load existing entries to avoid duplicates
    existing  = set()
    open_syms = set()
    if file_exists:
        try:
            with open(log_file, newline='') as f:
                for row in csv.DictReader(f):
                    existing.add((row.get('date',''), row.get('symbol','')))
                    if not row.get('outcome', '').strip():
                        open_syms.add(row.get('symbol',''))
        except Exception:
            pass

    logged = 0
    with open(log_file, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=TRADE_LOG_FIELDS)
        if not file_exists:
            writer.writeheader()

        for pick in picks:
            sym = pick['Symbol']
            if (today_str, sym) in existing or sym in open_syms:
                continue  # already logged today, or an earlier signal is still open
            rr = round(pick['Reward$'] / pick['Risk$'], 2) if pick['Risk$'] > 0 else 0
            writer.writerow({
                'date':           today_str,
                'symbol':         sym,
                'sector':         pick['Sector'],
                'setup':          pick['Setup'],
                'score':          pick['Score'],
                'entry':          pick['Entry'],
                'stop':           pick['Stop'],
                'target':         pick['Target'],
                'size':           pick['Size'],
                'invested':       int(pick['Invested']),
                'risk_usd':       int(pick['Risk$']),
                'reward_usd':     int(pick['Reward$']),
                'rr':             rr,
                'news_sentiment': sentiment_map.get(sym, ('', 'N/A', []))[1],
                'confirmed_15m':  'Yes' if confirmed_map.get(sym, (True,''))[0] else 'No',
                'outcome':        '',
                'outcome_date':   '',
                'exit_price':     '',
                'pnl_usd':        '',
                'pnl_pct':        '',
            })
            logged += 1

    print(f"📋 Logged {logged} new picks to {TRADE_LOG_FILE} ({len(picks) - logged} already open/logged)")

def update_trade_outcomes():
    """
    For every open trade in trade_log.csv (outcome == ''), walk the daily bars
    after the signal date and record the first stop or target hit (stop checked
    first when both fall in one bar; gaps fill at the open). Signals that hit
    neither within MAX_HOLD_DAYS are closed as EXPIRED at the latest close.
    """
    log_file = Path(TRADE_LOG_FILE)
    if not log_file.exists():
        return

    rows     = []
    updated  = 0
    today    = datetime.now()

    try:
        with open(log_file, newline='') as f:
            rows = list(csv.DictReader(f))
    except Exception as e:
        print(f"⚠️ Could not read trade log: {e}")
        return

    # One download per symbol, covering its oldest open signal
    open_rows = [r for r in rows if not r.get('outcome', '').strip() and r.get('symbol')]
    earliest  = {}
    for r in open_rows:
        d = r.get('date', '')
        if d and (r['symbol'] not in earliest or d < earliest[r['symbol']]):
            earliest[r['symbol']] = d
    bars = {}
    for sym, d in earliest.items():
        try:
            df = yf.download(sym, start=d, interval="1d", progress=False)
            if df is None or df.empty:
                continue
            df = df.dropna()
            df.columns = df.columns.get_level_values(0)
            bars[sym] = df
        except Exception as e:
            print(f"  ⚠️ {sym} outcome check failed: {e}")

    for row in open_rows:
        sym    = row['symbol']
        entry  = float(row.get('entry', 0) or 0)
        stop   = float(row.get('stop', 0) or 0)
        target = float(row.get('target', 0) or 0)
        size   = int(float(row.get('size', 0) or 0))
        df     = bars.get(sym)

        if entry <= 0 or df is None:
            continue

        try:
            sig_date = pd.Timestamp(row['date'])
            # Bars after the signal day only — the signal-day bar includes prices from before the alert
            after = df[df.index.normalize() > sig_date]
            outcome, exit_price, exit_date = '', None, None
            for ts, bar in after.iterrows():
                o, hi, lo = float(bar['Open']), float(bar['High']), float(bar['Low'])
                if lo <= stop:
                    outcome, exit_price = 'STOPPED', min(o, stop)
                elif hi >= target:
                    outcome, exit_price = 'TARGET HIT', max(o, target)
                if outcome:
                    exit_date = ts
                    break

            close = float(df['Close'].iloc[-1])
            if not outcome and (today - sig_date).days >= MAX_HOLD_DAYS and not after.empty:
                outcome, exit_price, exit_date = 'EXPIRED', close, after.index[-1]

            if outcome:
                exit_price = round(exit_price, 2)
                pnl_usd = round((exit_price - entry) * size, 2)
                pnl_pct = round((exit_price - entry) / entry * 100, 2)
                row['outcome']      = outcome
                row['outcome_date'] = exit_date.strftime('%Y-%m-%d')
                row['exit_price']   = exit_price
                row['pnl_usd']      = pnl_usd
                row['pnl_pct']      = pnl_pct
                updated += 1
                emoji = {"TARGET HIT": "✅", "STOPPED": "❌"}.get(outcome, "⌛")
                print(f"  {emoji} {sym}: {outcome} | P&L ${pnl_usd:+.0f} ({pnl_pct:+.1f}%)")
            else:
                # Still open — update unrealized P&L
                unreal = round((close - entry) * size, 2)
                unreal_pct = round((close - entry) / entry * 100, 2)
                print(f"  🔄 {sym}: open | price ${close:.2f} | unrealized ${unreal:+.0f} ({unreal_pct:+.1f}%)")

        except Exception as e:
            print(f"  ⚠️ {sym} outcome check failed: {e}")
            continue

    if updated > 0:
        # Write all rows back (with updated outcomes)
        try:
            with open(log_file, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=TRADE_LOG_FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            print(f"📋 Updated {updated} trade outcome(s) in {TRADE_LOG_FILE}")
        except Exception as e:
            print(f"⚠️ Could not write trade log: {e}")

def print_trade_stats():
    """Print a simple win-rate / P&L summary from closed trades."""
    log_file = Path(TRADE_LOG_FILE)
    if not log_file.exists():
        return

    try:
        with open(log_file, newline='') as f:
            rows = list(csv.DictReader(f))
    except Exception:
        return

    # A win is any signal that closed in profit — about a third of trades expire in profit
    # without touching the target, so counting only TARGET HIT understates the hit rate
    closed  = [r for r in rows if r.get('outcome', '').strip() in ('TARGET HIT', 'STOPPED', 'EXPIRED')
               and r.get('setup') != 'Momentum Dip']
    expired = sum(1 for r in closed if r['outcome'].strip() == 'EXPIRED')
    if not closed:
        return

    wins  = [r for r in closed if float(r.get('pnl_pct') or 0) > 0]
    total = len(closed)
    win_r = len(wins) / total * 100

    try:
        pnls  = [float(r['pnl_usd']) for r in closed if r.get('pnl_usd')]
        net   = sum(pnls)
        avg   = net / len(pnls) if pnls else 0
        print(f"\n📈 Trade History: {total} closed | Win rate: {win_r:.0f}% | Net P&L: ${net:+,.0f} | Avg: ${avg:+.0f} | Expired: {expired}")
    except Exception:
        print(f"\n📈 Trade History: {total} closed | Win rate: {win_r:.0f}% | Expired: {expired}")

# =========================================
# SELL ALERTS FOR HELD POSITIONS
# =========================================

SELL_ALERTS_FILE = "sell_alerts.csv"
SELL_ALERT_FIELDS = ['symbol', 'entry_price', 'reason', 'alert_date']

def check_held_positions():
    """
    Send a Telegram SELL alert when a stock in positions.csv hits its stop, its target,
    or has been held MAX_HOLD_DAYS. Stop/target/buy date come from optional positions.csv
    columns (stop, target, date), else from the stock's latest alert in trade_log.csv when
    its entry is within 5% of the position's, else are estimated (buy date = the first run
    that saw the position). Each alert is sent once (recorded in sell_alerts.csv, which also
    holds the SEEN dates) — remove the row from positions.csv after selling.
    """
    pos_file = Path(PORTFOLIO_FILE)
    if not pos_file.exists():
        return
    try:
        with open(pos_file, newline='') as f:
            held = [r for r in csv.DictReader(f) if r.get('symbol', '').strip()]
    except Exception as e:
        print(f"⚠️ Could not read {PORTFOLIO_FILE}: {e}")
        return

    # Latest alert per symbol from the trade log
    signals = {}
    if Path(TRADE_LOG_FILE).exists():
        with open(TRADE_LOG_FILE, newline='') as f:
            for r in csv.DictReader(f):
                sym = r.get('symbol', '')
                if sym and r.get('date', '') >= signals.get(sym, {}).get('date', ''):
                    signals[sym] = r

    sent = []
    if Path(SELL_ALERTS_FILE).exists():
        with open(SELL_ALERTS_FILE, newline='') as f:
            sent = list(csv.DictReader(f))
    sent_keys = {(s['symbol'], s['entry_price'], s['reason']) for s in sent}
    seen      = {(s['symbol'], s['entry_price']): s['alert_date'] for s in sent if s['reason'] == 'SEEN'}

    today     = datetime.now()
    held_keys = set()
    new_sent  = []
    for row in held:
        sym   = row['symbol'].strip().upper()
        entry = float(row.get('entry_price') or 0)
        if entry <= 0:
            continue
        key = (sym, row['entry_price'].strip())
        held_keys.add(key)
        if key not in seen:
            seen[key] = today.strftime('%Y-%m-%d')
            new_sent.append({'symbol': sym, 'entry_price': key[1], 'reason': 'SEEN', 'alert_date': seen[key]})
        sig = signals.get(sym, {})
        if abs(float(sig.get('entry') or 0) - entry) > entry * 0.05:
            sig = {}   # that alert's prices don't match this buy — don't borrow its stop/target
        stop   = float(row.get('stop') or sig.get('stop') or 0)
        target = float(row.get('target') or sig.get('target') or 0)
        bought = (row.get('date') or sig.get('date') or seen[key]).strip()
        # Momentum Dip buys (Sep–Oct 2026) were meant to be held at most 10 trading days
        max_hold = 14 if sig.get('setup') == 'Momentum Dip' and not row.get('date') else MAX_HOLD_DAYS

        try:
            # Start a month before the buy: room for the ATR estimate, and never an empty range
            df = yf.download(sym, start=(pd.Timestamp(bought) - timedelta(days=30)).strftime('%Y-%m-%d'),
                             interval="1d", progress=False)
            df = df.dropna()
            df.columns = df.columns.get_level_values(0)
        except Exception as e:
            print(f"  ⚠️ {sym} position check failed: {e}")
            continue
        if df.empty:
            continue

        estimated = ""
        if stop <= 0 or target <= 0:
            # No stop/target known — use the scanner's rules from today's ATR
            atr    = float((df['High'] - df['Low']).tail(14).mean())
            stop   = stop or round(entry - MIN_ATR_STOP * atr, 2)
            target = target or round(entry + RR_RATIO * (entry - stop), 2)
            estimated = " (estimated)"

        # Bars after the buy day; when only the first-seen date is known, include that day too
        idx   = df.index.normalize()
        after = df[idx >= pd.Timestamp(bought)] if bought == seen[key] else df[idx > pd.Timestamp(bought)]
        price = float(df['Close'].iloc[-1])
        days  = (today - pd.Timestamp(bought)).days

        reason = ""
        if not after.empty and float(after['Low'].min()) <= stop:
            reason, why = "STOP", f"Stop ${stop:.2f}{estimated} was hit"
        elif not after.empty and float(after['High'].max()) >= target:
            reason, why = "TARGET", f"Target ${target:.2f}{estimated} was hit"
        elif days >= max_hold:
            reason, why = "TIME", f"Held {days} days (max {max_hold}) without stop or target"

        pnl_pct = (price - entry) / entry * 100
        print(f"  {'🔔' if reason else '🔄'} {sym}: ${price:.2f} ({pnl_pct:+.1f}%) | stop ${stop:.2f} | target ${target:.2f}"
              f"{' | ' + reason if reason else ''}")
        if not reason or (sym, row['entry_price'].strip(), reason) in sent_keys:
            continue

        shares = float(row.get('shares') or 0)
        emoji  = {"STOP": "🛑", "TARGET": "🎯", "TIME": "⏰"}[reason]
        send_telegram(
            f"{emoji} SELL {sym} — {reason}\n"
            f"{why}\n"
            f"Price   : ${price:.2f}\n"
            f"Entry   : ${entry:.2f}\n"
            f"P&L     : {pnl_pct:+.1f}% (${(price - entry) * shares:+,.0f})\n"
            f"After selling, remove {sym} from positions.csv"
        )
        new_sent.append({'symbol': sym, 'entry_price': row['entry_price'].strip(),
                         'reason': reason, 'alert_date': today.strftime('%Y-%m-%d')})
        time.sleep(0.3)

    # Keep alerts only for positions still held, so a later re-buy gets fresh alerts
    keep = [s for s in sent if (s['symbol'], s['entry_price']) in held_keys] + new_sent
    if keep != sent:
        with open(SELL_ALERTS_FILE, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=SELL_ALERT_FIELDS)
            writer.writeheader()
            writer.writerows(keep)

# =========================================
# MAIN TECHNICAL SCANNER
# =========================================

def check_stock(symbol, df, spy_df, hot_sectors, sector_perf, active_sector_map, risk_pct=RISK_PER_TRADE,
                threshold=SCORE_THRESHOLD):
    # `df` is now a pre-fetched, per-symbol OHLCV frame sliced out of a single batched
    # universe download (see batch_download()/run_agent()) instead of a fresh
    # individual yf.download() call per stock — the main perf change for the
    # dynamic (S&P 500-sized) universe.
    try:
        if df is None or df.empty or len(df) < 250:
            return None
        df, live_bar = completed_bars(df.dropna())
        if df.empty or len(df) < 250:
            return None
        df = df.copy()   # indicator columns are added below; don't write into the batch frame

        signal_close = float(df['Close'].iloc[-1])
        live_price   = float(live_bar['Close']) if live_bar is not None else signal_close
        price = live_price
        if price < 5.0:
            return None

        # The setup is judged on the last completed bar; skip it if the live price has
        # already run away from that close (chasing) or broken down from it.
        drift = (live_price - signal_close) / signal_close
        if drift > MAX_CHASE_PCT or drift < -MAX_FADE_PCT:
            return None

        avg_dv = float(df['Close'].iloc[-20:].mean() * df['Volume'].iloc[-20:].mean())
        if avg_dv < 2_000_000:
            return None

        # ---- Indicators ----
        df['EMA10']  = ta.trend.ema_indicator(df['Close'], window=10)
        df['EMA20']  = ta.trend.ema_indicator(df['Close'], window=20)
        df['EMA50']  = ta.trend.ema_indicator(df['Close'], window=50)
        df['EMA200'] = ta.trend.ema_indicator(df['Close'], window=200)
        df['RSI']    = ta.momentum.rsi(df['Close'], window=14)
        df['AvgVol'] = df['Volume'].rolling(20).mean()
        df['HH20']   = df['High'].rolling(20).max()
        df['High52'] = df['High'].rolling(252).max()

        df['TR'] = (
            df['High'] - df['Low']
        ).combine(abs(df['High'] - df['Close'].shift(1)), max
        ).combine(abs(df['Low']  - df['Close'].shift(1)), max)
        df['ATR'] = df['TR'].rolling(14).mean()

        df['ADX'] = ta.trend.adx(df['High'], df['Low'], df['Close'], window=14)
        adx_val   = float(df['ADX'].iloc[-1]) if not pd.isna(df['ADX'].iloc[-1]) else 20.0

        df['BB_upper'] = ta.volatility.bollinger_hband(df['Close'], window=20, window_dev=2)
        df['BB_lower'] = ta.volatility.bollinger_lband(df['Close'], window=20, window_dev=2)
        df['BB_width'] = (df['BB_upper'] - df['BB_lower']) / df['Close']
        bb_squeeze = False
        if len(df) >= 60:
            pct20      = float(df['BB_width'].iloc[-60:].quantile(0.20))
            bb_squeeze = float(df['BB_width'].iloc[-1]) < pct20

        df['OBV']       = ta.volume.on_balance_volume(df['Close'], df['Volume'])
        df['OBV_EMA20'] = ta.trend.ema_indicator(df['OBV'], window=20)
        obv_rising      = float(df['OBV'].iloc[-1]) > float(df['OBV_EMA20'].iloc[-1])
        obv_slope       = float(df['OBV'].iloc[-1]) - float(df['OBV'].iloc[-10])
        obv_trend_pos   = obv_slope > 0

        macd_line   = ta.trend.macd(df['Close'], window_slow=26, window_fast=12)
        macd_signal = ta.trend.macd_signal(df['Close'], window_slow=26, window_fast=12, window_sign=9)
        macd_hist   = ta.trend.macd_diff(df['Close'], window_slow=26, window_fast=12, window_sign=9)

        macd_now      = float(macd_line.iloc[-1])
        macd_sig_now  = float(macd_signal.iloc[-1])
        macd_prev     = float(macd_line.iloc[-2])
        macd_sig_prev = float(macd_signal.iloc[-2])
        macd_hist_now = float(macd_hist.iloc[-1])
        macd_hist_prv = float(macd_hist.iloc[-2])

        macd_crossed_up  = macd_prev < macd_sig_prev and macd_now > macd_sig_now
        macd_above_sig   = macd_now > macd_sig_now
        macd_hist_rising = macd_hist_now > macd_hist_prv and macd_hist_now > 0

        s3  = df['Close'].pct_change(63).iloc[-1]
        s6  = df['Close'].pct_change(126).iloc[-1]
        s12 = df['Close'].pct_change(252).iloc[-1]
        n3  = spy_df['Close'].pct_change(63).iloc[-1]
        n6  = spy_df['Close'].pct_change(126).iloc[-1]
        n12 = spy_df['Close'].pct_change(252).iloc[-1]
        rs  = sum([s3 > n3, s6 > n6, s12 > n12])

        latest = df.iloc[-1]
        prev   = df.iloc[-2]
        score  = 0

        if rs >= 2:  score += 2
        if rs == 3:  score += 1

        if latest['EMA10']  > latest['EMA20']:  score += 2
        if latest['EMA20']  > latest['EMA50']:  score += 2
        if latest['EMA50']  > latest['EMA200']: score += 2
        if latest['Close']  > latest['EMA50']:  score += 1
        if latest['Close']  > latest['EMA200']: score += 2

        rsi      = float(latest['RSI'])
        rsi_prev = float(prev['RSI'])
        if rsi > 60 and rsi_prev < 60:         score += 2
        elif 55 < rsi < 75:                     score += 2
        elif 40 < rsi < 55 and rsi > rsi_prev: score += 1
        elif rsi > 80:                          score -= 2
        elif rsi < 40:                          score -= 1

        if latest['Close'] > prev['HH20']:  score += 2
        ath_dist = latest['Close'] / latest['High52']
        if ath_dist > 0.90:                 score += 2
        elif ath_dist > 0.80:              score += 1

        rvol = 0.0
        if latest['AvgVol'] > 0:
            rvol = latest['Volume'] / latest['AvgVol']
            if rvol > 2.0:    score += 2
            elif rvol > 1.5:  score += 1

        if latest['ATR'] > df['ATR'].iloc[-5]:  score += 1

        dist = (latest['Close'] - latest['EMA20']) / latest['EMA20']
        if dist < 0.05:    score += 2
        elif dist < 0.08:  score += 1
        elif dist > 0.20:  score -= 1

        if len(df) >= 60 and len(spy_df) >= 60:
            sr = float(df['Close'].squeeze().pct_change(60).iloc[-1])
            nr = float(spy_df['Close'].squeeze().pct_change(60).iloc[-1])
            if sr > nr * 1.5:  score += 2
            elif sr > nr:      score += 1

        recent_high = df['High'].iloc[-10:].max()
        if latest['Close'] < recent_high * 0.85:  score -= 2

        # ---- OVEREXTENSION / "STRAIGHT UP, NEEDS COOL-OFF" ----
        # Mirrors the India agent's check: catches the case a human reviewer
        # flags on sight ("looks nice but straight up here, would be better
        # with 1-2 days cool off") that the rest of the scorer actually
        # rewards — fresh RSI cross, rising MACD hist, rising OBV, and a
        # volume breakout all fire on exactly this kind of sharp, un-rested
        # move. This looks at the last 3 sessions directly instead of
        # relying on those proxies.
        last3 = df.iloc[-3:]
        up_days_3 = int((last3['Close'] > last3['Open']).sum())
        move_3d = float((latest['Close'] - df['Close'].iloc[-4]) / df['Close'].iloc[-4]) if len(df) >= 4 else 0.0
        no_pullback_1d = float(latest['Close']) > float(prev['Close']) and float(prev['Close']) > float(df['Close'].iloc[-3])

        overextended = False
        if move_3d > 0.08 and up_days_3 >= 2:
            overextended = True
        if up_days_3 == 3 and move_3d > 0.06:
            overextended = True

        # Institutional breakout exception: when volume is 3x+ normal AND stock is
        # near/at its 52-week high, the move is likely real institutional buying — not
        # retail chasing. Applying the overextension penalty here would have filtered
        # out CRM/BE-style gap-and-hold breakouts. Skip the penalty in this case.
        is_institutional_breakout = rvol > 3.0 and ath_dist > 0.92

        if not is_institutional_breakout:
            if overextended:
                score -= 3
            elif no_pullback_1d and move_3d > 0.05:
                score -= 1

        if obv_rising and obv_trend_pos:               score += 2
        elif obv_rising:                                score += 1
        elif not obv_trend_pos and not obv_rising:      score -= 2

        if macd_crossed_up:                             score += 2
        elif macd_above_sig and macd_hist_rising:       score += 2
        elif macd_above_sig:                            score += 1
        elif not macd_above_sig and macd_hist_now < 0: score -= 1

        if adx_val > 30:    score += 2
        elif adx_val > 20:  score += 1
        elif adx_val < 15:  score -= 2

        if bb_squeeze:  score += 3

        candle_score = candle_quality_score(df)
        score += candle_score

        stock_sector = active_sector_map.get(symbol, "OTHER")
        if stock_sector in hot_sectors:  score += 2

        # ---- SETUP TYPE (determined before threshold so we can adjust it) ----
        if bb_squeeze and latest['Close'] > prev['HH20']:
            setup_type = "Squeeze Breakout"
        elif latest['Close'] > prev['HH20'] and rvol > 2.0:
            setup_type = "Volume Breakout"
        elif dist < 0.05 and rsi > 50:
            setup_type = "EMA20 Pullback"
        elif ath_dist > 0.95:
            setup_type = "ATH Breakout"
        elif bb_squeeze:
            setup_type = "Squeeze Setup"
        else:
            setup_type = "Trend Continuation"

        # Breakout setups (Volume, ATH, Squeeze) already embed hard price/volume
        # evidence in their definition — they don't need as many confirmatory points
        # from the EMA-stack and RS scoring to be valid. Lowering their bar by 4
        # points (22 → 18) catches early-stage breakouts that haven't yet built a
        # clean EMA stack but have the volume and price proof.
        # `threshold` is SCORE_THRESHOLD plus the market-regime bump (see run_agent).
        if setup_type in BREAKOUT_SETUPS:
            effective_threshold = threshold - 4
        else:
            effective_threshold = threshold

        if setup_type in BREAKOUT_SETUPS and drift < -MAX_FADE_PCT_BREAKOUT:
            return None   # the breakout is failing intraday

        # Momentum alert: high-volume breakout near 52w high with a minimum sanity
        # score — flagged even if it doesn't reach the effective_threshold. Sent as
        # a separate "⚡ MOMENTUM ALERT" so the user knows it's higher risk.
        is_momentum_alert = (
            rvol > 2.5 and
            float(latest['Close']) > float(prev['HH20']) and
            ath_dist > 0.90 and
            float(latest['Close']) > float(latest['EMA50']) and
            score >= 12
        )

        if score < effective_threshold and not is_momentum_alert:
            return None

        # ---- POSITION SIZING ----
        # Entry at the live price; the stop also respects today's low so far.
        entry          = live_price
        atr            = float(latest['ATR'])
        ten_bar_low    = float(df['Low'].iloc[-10:].min())
        if live_bar is not None:
            ten_bar_low = min(ten_bar_low, float(live_bar['Low']))
        atr_stop       = entry - (MAX_ATR_STOP * atr)
        stop           = min(max(ten_bar_low, atr_stop), entry - MIN_ATR_STOP * atr)
        risk           = entry - stop

        if risk <= 0 or risk > entry * 0.12:
            return None

        max_by_dollars = int((ACCOUNT_SIZE * MAX_POSITION_PCT) / entry)
        size           = min(int((ACCOUNT_SIZE * risk_pct) / risk), max_by_dollars)
        if size <= 0:
            return None

        target   = entry + (risk * RR_RATIO)
        invested = round(entry * size, 0)
        acct_pct = round((invested / ACCOUNT_SIZE) * 100, 1)

        if candle_score >= 3:    candle_label = "Strong"
        elif candle_score >= 1:  candle_label = "Good"
        elif candle_score == 0:  candle_label = "Neutral"
        else:                    candle_label = "Weak"

        if macd_crossed_up:   macd_label = "Fresh cross"
        elif macd_above_sig:  macd_label = "Bullish"
        else:                  macd_label = "Bearish"

        obv_label = "Confirming" if obv_rising and obv_trend_pos else \
                    "Rising"     if obv_rising else "Diverging"

        adx_label = f"{adx_val:.0f} ({'Strong' if adx_val > 30 else 'Moderate' if adx_val > 20 else 'Weak'})"

        if overextended:
            extension_label = f"⚠️ Extended ({move_3d:+.1%}/3d, {up_days_3}/3 up) — consider 1-2 day cool-off"
        elif no_pullback_1d and move_3d > 0.05:
            extension_label = f"Slightly stretched ({move_3d:+.1%}/3d)"
        else:
            extension_label = "OK"

        # ---- SECTOR MOMENTUM (day/week) for this pick's sector ----
        sp = sector_perf.get(stock_sector, {}) if sector_perf else {}
        sector_day_str  = f"{sp['ret_1d']:+.1%}" if 'ret_1d' in sp else "n/a"
        sector_week_str = f"{sp['ret_1w']:+.1%}" if 'ret_1w' in sp else "n/a"

        return {
            "Symbol":     symbol,
            "Sector":     stock_sector,
            "Score":      score,
            "Setup":      setup_type,
            "Candle":     candle_label,
            "MACD":       macd_label,
            "OBV":        obv_label,
            "ADX":        adx_label,
            "SectorDay":  sector_day_str,
            "SectorWeek": sector_week_str,
            "Squeeze":    "Yes" if bb_squeeze else "No",
            "Extension":  extension_label,
            "RVOL":       round(rvol, 1),
            "RSI":        round(rsi, 1),
            "Move3d":     f"{move_3d:+.1%}",
            "MomentumAlert": is_momentum_alert and score < effective_threshold,
            "Entry":    round(entry, 2),
            "SignalClose": round(signal_close, 2),
            "Stop":     round(float(stop), 2),
            "Target":   round(float(target), 2),
            "Size":     size,
            "Invested": invested,
            "AcctPct":  acct_pct,
            "Risk$":    round(risk * size, 0),
            "Reward$":  round((float(target) - entry) * size, 0),
        }

    except Exception as e:
        print(f"  ⚠️ {symbol}: {e}")
        return None

# =========================================
# STOCK UNIVERSE (curated base)
# =========================================

sector_map = {
    # Semiconductors
    "NVDA":"SMH",  "AMD":"SMH",   "AVGO":"SMH",  "TSM":"SMH",
    "AMAT":"SMH",  "LRCX":"SMH",  "KLAC":"SMH",  "ASML":"SMH",
    "ARM":"SMH",   "MRVL":"SMH",  "ONTO":"SMH",  "ENTG":"SMH",
    "SMH":"SMH",   "SOXX":"SOXX", "SMCI":"SMH",
    "SNDK":"SMH",  "WDC":"SMH",   "MU":"SMH",    "STX":"SMH",
    "DRAM":"SMH",
    # Technology / Software
    "PLTR":"XLK",  "MSFT":"XLK",  "AMZN":"XLK",  "NOW":"XLK",
    "CRM":"XLK",   "ADBE":"XLK",  "INTU":"XLK",  "APP":"XLK",
    "CRWD":"XLK",  "PANW":"XLK",  "ZS":"XLK",    "FTNT":"XLK",
    "OKTA":"XLK",  "S":"XLK",     "SNOW":"XLK",
    "DDOG":"XLK",  "NET":"XLK",   "ORCL":"XLK",  "MDB":"XLK",
    "GTLB":"XLK",  "ANET":"XLK",  "DELL":"XLK",  "HPE":"XLK",
    "AXON":"XLK",  "CORT":"XLK",  "IONQ":"XLK",  "RGTI":"XLK",
    "QUBT":"XLK",  "ADSK":"XLK",  "SHOP":"XLK",  "MNDY":"XLK",
    "GDDY":"XLK",
    # Communication
    "GOOGL":"XLC", "META":"XLC",  "RBLX":"XLC",  "NFLX":"XLC",
    "DUOL":"XLC",
    # Consumer Discretionary
    "TSLA":"XLY",  "UBER":"XLY",  "LYFT":"XLY",  "DECK":"XLY",
    "ONON":"XLY",  "LULU":"XLY",  "MELI":"XLY",  "SE":"XLY",
    "EXPE":"XLY",
    # Utilities / Power
    "NEE":"XLU",   "ICLN":"XLU",  "VST":"XLU",   "CEG":"XLU",
    "NRG":"XLU",
    # Solar
    "FSLR":"TAN",  "ENPH":"TAN",  "SEDG":"TAN",  "TAN":"TAN",
    # Industrials
    "VRT":"XLI",   "ETN":"XLI",   "GEV":"XLI",   "PWR":"XLI",
    "ACHR":"XLI",  "GE":"XLI",    "BA":"XLI",
    # Real Estate
    "EQIX":"XLRE", "DLR":"XLRE",  "AMT":"XLRE",
    # Defense
    "LMT":"ITA",   "RTX":"ITA",   "NOC":"ITA",   "GD":"ITA",
    "KTOS":"ITA",  "LDOS":"ITA",  "HII":"ITA",   "TDG":"ITA",
    "ITA":"ITA",   "XAR":"XAR",   "RKLB":"ITA",  "ASTS":"ITA",
    "LUNR":"ITA",
    # Nuclear
    "CCJ":"URA",   "NXE":"URA",   "LEU":"URA",   "SMR":"URA",
    "OKLO":"URA",  "URA":"URA",   "URNM":"URA",
    # Biotech / Healthcare
    "LLY":"XBI",   "NVO":"XBI",   "VKTX":"XBI",  "RXRX":"XBI",
    "ROIV":"XBI",  "XBI":"XBI",
    # Financials
    "GS":"XLF",    "JPM":"XLF",   "V":"XLF",     "MA":"XLF",
    "PYPL":"XLF",  "AFRM":"XLF",  "HOOD":"XLF",  "IBKR":"XLF",
    "SOFI":"XLF",  "NU":"XLF",    "COF":"XLF",   "COIN":"XLF",
    # Consumer Staples
    "COST":"XLP",  "WMT":"XLP",   "CELH":"XLP",
    # Energy
    "XOM":"XLE",   "CVX":"XLE",   "MPC":"XLE",
    # Commodities / Materials
    "GLD":"GLD",   "IAU":"GLD",   "SLV":"SLV",
    "COPX":"XLB",  "WPM":"XLB",   "GOLD":"XLB",  "MP":"XLB",
    "ALB":"XLB",   "SQM":"XLB",
}

# =========================================
# SIGNAL PERFORMANCE (reads trade_log.csv)
# =========================================

def _r_multiple(rows):
    """R of each closed row from its prices: (exit - entry) / (entry - stop)."""
    entry = pd.to_numeric(rows["entry"], errors="coerce")
    stop  = pd.to_numeric(rows["stop"], errors="coerce")
    exitp = pd.to_numeric(rows["exit_price"], errors="coerce")
    risk  = (entry - stop).where(lambda r: r > 0)
    return (exitp - entry) / risk


def get_recent_performance(n_days: int = 60) -> dict:
    """
    Read trade_log.csv and compute signal quality stats for the last n_days.

    Logs every signal the bot generated — not only the trades the user took.
    This measures the screener's accuracy, which Claude uses to weight setups.
    Reports win rate and average R (profit / initial risk), since a win rate alone
    hides how big the wins and losses are.
    """
    path = Path(TRADE_LOG_FILE)
    if not path.exists():
        return {}
    try:
        df = pd.read_csv(path)
        if df.empty or "outcome" not in df.columns:
            return {}

        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        cutoff  = datetime.now() - timedelta(days=n_days)
        recent  = df[df["date"] >= cutoff].copy()
        closed  = recent[recent["outcome"].isin(["TARGET HIT", "STOPPED", "EXPIRED"])].copy()
        # A win is any signal that closed in profit, including ones that expired above entry
        closed["won"] = pd.to_numeric(closed["pnl_pct"], errors="coerce").fillna(0) > 0
        closed["R"]   = _r_multiple(closed)
        # Momentum Dip signals (Sep–Oct 2026) used a different exit, so they don't reflect this scanner
        closed  = closed[closed["setup"] != "Momentum Dip"]
        # Older logs re-logged the same open signal each run; those copies all close on
        # the same day with the same result, so count each such exit once
        closed  = closed.sort_values("date").drop_duplicates(["symbol", "outcome", "outcome_date"])

        def stats(rows):
            total = len(rows)
            wins  = int(rows["won"].sum())
            r     = rows["R"].dropna()
            return {
                "trades":   total,
                "wins":     wins,
                "win_rate": round(wins / total, 2) if total > 0 else None,
                "avg_r":    round(float(r.mean()), 2) if len(r) else None,
            }

        by_setup  = {g: stats(gdf) for g, gdf in closed.groupby("setup")  if len(gdf) >= MIN_PERF_SAMPLE}
        by_sector = {g: stats(gdf) for g, gdf in closed.groupby("sector") if len(gdf) >= MIN_PERF_SAMPLE}

        last5  = closed.sort_values("outcome_date").tail(5)
        streak = " → ".join(
            f"{r:+.1f}R" if pd.notna(r) else ("✅W" if w else "❌L")
            for r, w in zip(last5["R"], last5["won"])
        ) if not last5.empty else "No closed trades yet"

        return {
            "window_days":    n_days,
            "total_signals":  len(recent),
            "overall":        stats(closed),
            "by_setup":       by_setup,
            "by_sector":      by_sector,
            "recent_streak":  streak,
        }
    except Exception as e:
        print(f"  ⚠️ Performance read failed: {e}")
        return {}


# =========================================
# CLAUDE REASONING LAYER
# =========================================

CLAUDE_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "market_read": {"type": "string"},
        "picks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "symbol":     {"type": "string"},
                    "conviction": {"type": "string", "enum": ["high", "medium", "low"]},
                    "reason":     {"type": "string"},
                },
                "required": ["symbol", "conviction", "reason"],
                "additionalProperties": False,
            },
        },
        "skip": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["symbol", "reason"],
                "additionalProperties": False,
            },
        },
        "overall_confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "confidence_reason":  {"type": "string"},
    },
    "required": ["market_read", "picks", "skip", "overall_confidence", "confidence_reason"],
    "additionalProperties": False,
}


def claude_reason(candidates: list, market_ctx: dict, perf: dict) -> dict:
    """
    Send candidates + market context + recent signal performance to Claude.
    Claude ranks the picks by conviction, flags ones to skip, and gives a
    one-paragraph market read. Returns a parsed dict; empty dict on failure.

    The user won't take every alert — Claude's job is to help them prioritise
    and to explain the 'why' using actual recent results from trade_log.
    """
    if not ANTHROPIC_API_KEY:
        print("  ⚠️ ANTHROPIC_API_KEY not set — skipping Claude reasoning")
        return {}

    try:
        import anthropic
    except ImportError:
        print("  ⚠️ anthropic package not installed — pip install anthropic")
        return {}

    # ---- Build performance context string ----
    def fmt(v):
        avg = f"{v['avg_r']:+.2f}R avg, " if v.get("avg_r") is not None else ""
        return f"{avg}{int(v['win_rate']*100)}% closed in profit ({v['wins']}/{v['trades']})"

    perf_lines = []
    if perf:
        overall = perf.get("overall", {})
        perf_lines.append(
            f"Overall (last {perf.get('window_days', 60)}d): "
            + (fmt(overall) if overall.get("win_rate") is not None else "Not enough data yet")
        )
        for grp_name, grp_data in [("setup type", perf.get("by_setup", {})),
                                    ("sector",     perf.get("by_sector", {}))]:
            if grp_data:
                perf_lines.append(f"By {grp_name}:")
                for s, v in sorted(grp_data.items(), key=lambda x: -(x[1].get("avg_r") or 0)):
                    perf_lines.append(f"  {s}: {fmt(v)}")
        perf_lines.append(f"Last 5 closed: {perf.get('recent_streak', 'N/A')}")

    # ---- Build candidates string ----
    cand_lines = []
    for i, c in enumerate(candidates, 1):
        cand_lines.append(
            f"{i}. {c['Symbol']} [{c['Sector']}] | {c['Setup']} | "
            f"Score:{c['Score']} RVOL:{c['RVOL']}x RSI:{c['RSI']} "
            f"MACD:{c['MACD']} OBV:{c['OBV']} ADX:{c['ADX']} "
            f"Entry:${c['Entry']} Stop:${c['Stop']} Target:${c['Target']} "
            f"Extension:{c['Extension']} "
            f"Sector 1D:{c['SectorDay']} 1W:{c['SectorWeek']}"
        )

    prompt = f"""You are a professional swing trading analyst reviewing today's scan for US stocks.
The user reviews these alerts and decides which trades to actually take; they do not enter every signal.
Your job is to help them prioritise and explain why, using the performance data below.

Each signal's plan: stop at least {MIN_ATR_STOP}x ATR below entry, target {RR_RATIO}R, closed after {MAX_HOLD_DAYS} days.

MARKET CONDITIONS:
- S&P 500  : {market_ctx.get('regime', 'Bullish')}
- VIX      : {market_ctx.get('vix_label', 'N/A')}
- Breadth  : {market_ctx.get('breadth_label', 'N/A')} ({market_ctx.get('breadth', 'N/A')}% above EMA50)
- Hot sectors: {market_ctx.get('hot_str', 'None')}

RECENT SIGNAL PERFORMANCE (screener results, not the user's P&L; unique signals; R = profit divided by
the initial risk; setups/sectors with fewer than {MIN_PERF_SAMPLE} closed signals are left out as too small to judge):
{chr(10).join(perf_lines) if perf_lines else 'No performance data yet — first scan.'}

TODAY'S CANDIDATES ({len(candidates)} stocks, ranked by score; scored on completed daily bars, entry at the live price):
{chr(10).join(cand_lines)}

How to answer:
- picks: your top 3-5 by conviction, each with a 1-2 sentence reason that cites actual indicator values
  and, where it applies, the performance data.
- skip: candidates you would avoid (sector exhaustion, poor setup history, overextension), one sentence each.
  Skip on setup/sector history only when that group is clearly worse than the overall average R. If every
  group is weak, history doesn't separate the candidates, so judge on the indicators instead.
  Skipped stocks are moved to the back of the list and shown with your reason as a caution.
- market_read: 2 sentences on the current market tone and what it means for swing trades today.
- overall_confidence with a one-sentence confidence_reason.
"""

    try:
        client   = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        # Structured output guarantees valid JSON in the schema. Server-side fallback re-runs
        # the request on another model if this one declines it, instead of returning nothing.
        response = client.beta.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={
                "effort": CLAUDE_EFFORT,
                "format": {"type": "json_schema", "schema": CLAUDE_OUTPUT_SCHEMA},
            },
            messages=[{"role": "user", "content": prompt}],
        )
        if response.stop_reason == "refusal":
            print("  ⚠️ Claude declined the request — continuing without Claude ranking")
            return {}
        if response.stop_reason == "max_tokens":
            print("  ⚠️ Claude hit max_tokens — continuing without Claude ranking")
            return {}
        text = next((b.text for b in response.content if b.type == "text"), "")
        return json.loads(text)
    except json.JSONDecodeError as e:
        print(f"  ⚠️ Claude JSON parse error: {e}")
        return {}
    except anthropic.APIConnectionError as e:
        print(f"  ⚠️ Claude API unreachable: {e}")
        return {}
    except anthropic.APIStatusError as e:
        print(f"  ⚠️ Claude API error {e.status_code}: {e.message}")
        return {}
    except Exception as e:
        print(f"  ⚠️ Claude call failed: {e}")
        return {}


# =========================================
# TOP MOVERS INJECTION
# =========================================

def get_top_movers(n: int = 40) -> list:
    """
    Fetch today's top-gaining US stocks from the Yahoo Finance day-gainers
    screener. Returns a list of ticker symbols that gained >3% on the day
    and aren't already in the curated universe — injects them so the scanner
    can catch breakouts that aren't in the S&P 500 or the hardcoded list.
    """
    try:
        url = "https://query1.finance.yahoo.com/v1/finance/screener/predefined/saved"
        params  = {"scrIds": "day_gainers", "count": n, "formatted": "false"}
        headers = {"User-Agent": "Mozilla/5.0"}
        r = requests.get(url, params=params, headers=headers, timeout=10)
        if not r.ok:
            print(f"  ⚠️ Top movers fetch HTTP {r.status_code}")
            return []
        quotes = r.json().get("finance", {}).get("result", [{}])[0].get("quotes", [])
        movers = [
            q["symbol"] for q in quotes
            if q.get("regularMarketChangePercent", 0) > 3.0
            and q.get("regularMarketVolume", 0) > 500_000
            and "." not in q.get("symbol", ".")   # skip ADRs like BRK.B
        ]
        print(f"  📈 Top movers today: {movers[:20]}")
        return movers
    except Exception as e:
        print(f"  ⚠️ Top movers fetch failed: {e}")
        return []


# =========================================
# MAIN
# =========================================

def run_agent():

    print(f"\n{'='*55}")
    print(f"US Pro Scan — {datetime.now().strftime('%d %b %Y %H:%M:%S')}")
    print(f"{'='*55}")

    # ---- Step 0: Check open trade outcomes from prior runs ----
    print("\nChecking open trade outcomes...")
    update_trade_outcomes()
    print_trade_stats()

    # ---- Step 0b: SELL alerts for stocks you hold (before the market gates can return early) ----
    print("\nChecking held positions...")
    check_held_positions()

    # ---- Step 1: Market regime filters ----
    # Weaker markets scan with smaller size and a higher score bar instead of stopping.
    # The regime is shown in the scan summary / "no setups" message of every run.
    regime, regime_label, regime_multiplier = get_market_regime()
    active_threshold = SCORE_THRESHOLD + REGIME_THRESHOLD_BUMP[regime]
    if regime != 'bull':
        print(f"⚠️ {regime.capitalize()} mode — threshold raised to {active_threshold}, size ×{regime_multiplier}")

    vix = get_vix()
    if vix > 30:
        send_telegram(
            f"⚠️ VIX={vix:.0f} — extreme fear mode\n"
            f"Swing setups fail at high rates when VIX >30.\n"
            f"Skipping scan — stay in cash.\n"
            f"{datetime.now().strftime('%d %b %Y %H:%M')}"
        )
        return

    # Combine regime + VIX multipliers for the final position size
    effective_risk = RISK_PER_TRADE * regime_multiplier * (0.5 if vix > 25 else 1.0)
    # One decimal: rounded to a whole number, 24.6 read "Normal (25)" and 25.1 "Elevated (25)"
    vix_label      = f"Elevated ({vix:.1f}) — half size" if vix > 25 else f"Normal ({vix:.1f})"

    print("\nChecking market breadth...")
    breadth = get_market_breadth()
    # In bear mode low breadth is expected, so the floor drops to 15% to still catch
    # sector-specific rallies; bull/caution keep the 40% floor.
    breadth_floor = REGIME_BREADTH_FLOOR[regime]
    if breadth < breadth_floor:
        msg = (
            f"⚠️ Market breadth WEAK ({breadth}%)\n"
            f"Only {breadth}% of S&P stocks healthy (floor {breadth_floor}% in {regime} mode).\n"
            f"Skipping — too risky.\n"
            f"{datetime.now().strftime('%d %b %Y %H:%M')}"
        )
        send_telegram(msg)
        return

    breadth_label = "Strong" if breadth >= 60 else "Mixed" if breadth >= 40 else "Weak"

    print("\nChecking sector rotation...")
    hot_sectors, sector_perf, sector_strength_cache = get_sector_rotation()

    # ---- Step 2: Build universe ----
    active_sector_map = get_dynamic_universe(sector_map) if EXPAND_UNIVERSE else dict(sector_map)

    # Inject today's top movers so stocks outside the S&P 500 or curated list
    # still get scanned on their breakout day (e.g. mid-caps, recent IPOs).
    print("\nFetching today's top movers...")
    for sym in get_top_movers(40):
        if sym not in active_sector_map:
            active_sector_map[sym] = "OTHER"

    all_stocks = list(dict.fromkeys(active_sector_map.keys()))

    # ---- Step 3: Portfolio risk snapshot ----
    positions          = get_portfolio_positions()
    total_heat, sector_pct, heat_summary = get_portfolio_heat(positions)
    print(f"\n{heat_summary}")

    if total_heat >= MAX_PORTFOLIO_HEAT:
        msg = (
            f"🔴 Portfolio fully deployed ({total_heat:.0%}) — no new entries\n"
            f"Max heat: {MAX_PORTFOLIO_HEAT:.0%}\n"
            f"{datetime.now().strftime('%d %b %Y %H:%M')}"
        )
        send_telegram(msg)
        return

    # ---- Step 4: SPY reference ----
    spy_df = yf.download("^GSPC", period="1y", interval="1d", progress=False)
    if spy_df is None or spy_df.empty:
        return
    spy_df = spy_df.dropna()
    spy_df.columns = spy_df.columns.get_level_values(0)
    spy_df, _ = completed_bars(spy_df)   # same bars as the stocks, for relative strength

    # ---- Step 5: Scan ----
    picks         = []
    sector_counts = {}
    skipped_fund  = 0
    skipped_sec   = 0
    skipped_earn  = 0
    skipped_corr  = 0
    skipped_port  = 0
    open_signals  = get_open_signal_symbols()
    skipped_open  = 0

    print(f"\nScanning {len(all_stocks)} stocks ({len(open_signals)} with an open signal are left out)...")

    # Batch-download 2y price history for the ENTIRE (now S&P-500-sized) universe in
    # one pass (a handful of chunked/threaded calls) instead of one download per
    # stock inside the loop below — the main perf change needed once EXPAND_UNIVERSE
    # started pulling in ~450+ tickers instead of the original 139.
    print("Batch-downloading price history for the full universe...")
    stock_frames = batch_download(all_stocks, period="2y", interval="1d")
    print(f"  Got price data for {len(stock_frames)}/{len(all_stocks)} symbols.")

    for stock in all_stocks:
        if stock in open_signals:
            skipped_open += 1
            continue
        if not passes_fundamental_filter(stock):
            skipped_fund += 1
            continue
        # Small pacing only around the remaining individual per-symbol calls below
        # (.info was just called above; .calendar is called by is_near_earnings).
        # Price data itself is already batched, so this no longer needs to be
        # 0.8s per stock like before.
        time.sleep(0.15)

        etf = active_sector_map.get(stock, "OTHER")
        # Bear mode promises sector leaders only, and leadership is checked on the sector
        # ETF; a stock with no sector (mostly injected top movers, e.g. WOR 16-Dec) has
        # nothing to check, so it used to pass unchecked.
        if regime == 'bear' and etf == "OTHER":
            skipped_sec += 1
            continue
        if etf not in {"OTHER","GLD","SLV"}:
            if etf not in sector_strength_cache:
                sector_strength_cache[etf] = sector_is_strong(etf)
            if not sector_strength_cache[etf]:
                skipped_sec += 1
                continue

        if is_near_earnings(stock):
            skipped_earn += 1
            continue

        result = check_stock(stock, stock_frames.get(stock), spy_df, hot_sectors, sector_perf, active_sector_map, risk_pct=effective_risk,
                             threshold=active_threshold)

        if result:
            # Portfolio concentration check
            blocked, block_reason = pick_blocked_by_portfolio(result, positions, sector_pct)
            if blocked:
                print(f"  {stock}: portfolio block — {block_reason}")
                skipped_port += 1
                continue

            sec = result['Sector']
            if sector_counts.get(sec, 0) >= MAX_PER_SECTOR:
                print(f"  {stock}: sector {sec} full ({MAX_PER_SECTOR}) — skip")
                skipped_corr += 1
                continue
            sector_counts[sec] = sector_counts.get(sec, 0) + 1

            print(
                f"  ✅ {result['Symbol']:6} [{result['Sector']:5}]"
                f" score:{result['Score']:3}"
                f" setup:{result['Setup']:20}"
                f" MACD:{result['MACD']:12}"
                f" OBV:{result['OBV']:12}"
                f" ADX:{result['ADX']}"
            )
            picks.append(result)

    print(f"\n{'='*55}")
    print(f"Scanned:{len(all_stocks)} Fund❌:{skipped_fund} "
          f"Sector❌:{skipped_sec} Earn❌:{skipped_earn} "
          f"Corr❌:{skipped_corr} Port❌:{skipped_port} Open:{skipped_open} ✅:{len(picks)}")
    print(f"{'='*55}")

    if not picks:
        send_telegram(
            f"🔍 US Scan — {datetime.now().strftime('%d %b %Y %H:%M')}\n"
            f"S&P: {regime_label} | Breadth:{breadth_label} ({breadth}%)\n"
            f"No setups cleared the score bar ({active_threshold}+, breakouts {active_threshold - 4}+) — wait for next scan."
        )
        return

    # ---- Step 6: Separate quality picks from momentum-only alerts ----
    regular_picks = sorted(
        [p for p in picks if not p.get('MomentumAlert')],
        key=lambda x: (x['Score'], x['Reward$']), reverse=True
    )
    momentum_only = sorted(
        [p for p in picks if p.get('MomentumAlert')],
        key=lambda x: x['RVOL'], reverse=True
    )
    # Give Claude up to 10 candidates to reason over (more context = better ranking)
    candidates = regular_picks[:10]

    hot_str = ", ".join(sorted(hot_sectors)) if hot_sectors else "None"
    pos_str = f"{len(positions)} open" if positions else "None"

    # ---- Step 6b: Read recent signal performance from trade_log ----
    print("\nReading recent signal performance from trade log...")
    perf = get_recent_performance(60)
    if perf and perf.get("overall", {}).get("trades", 0) > 0:
        ov = perf["overall"]
        wr = ov.get("win_rate")
        print(f"  Last 60d: {int(wr*100)}% win rate over {ov['trades']} closed signals" if wr else "  No closed signals yet")

    # ---- Step 6c: Claude reasoning layer ----
    market_ctx = {
        "regime":        regime_label,
        "vix_label":     vix_label,
        "breadth_label": breadth_label,
        "breadth":       breadth,
        "hot_str":       hot_str,
    }
    claude_output = {}
    if candidates:
        print(f"\nAsking Claude to reason over {len(candidates)} candidates...")
        claude_output = claude_reason(candidates, market_ctx, perf)
        if claude_output:
            print(f"  🧠 Market read: {claude_output.get('market_read','')[:80]}...")
            print(f"  🧠 Claude picks: {[p['symbol'] for p in claude_output.get('picks',[])]}")
            print(f"  🧠 Claude skip : {[s['symbol'] for s in claude_output.get('skip',[])]}")

    # ---- Step 6d: Re-rank top_picks by Claude's conviction order ----
    # Claude's skips used to be deleted outright, which cut alerts to 2-3 on days when
    # it leaned on thin win-rate samples. Now skipped stocks only move to the back of
    # the queue and carry Claude's reason as a caution, so open slots still get filled.
    claude_picks_map = {}
    skip_map         = {}
    if claude_output and claude_output.get("picks"):
        claude_order     = [p["symbol"] for p in claude_output["picks"]]
        claude_picks_map = {p["symbol"]: p for p in claude_output["picks"]}
        skip_map         = {s["symbol"]: s["reason"] for s in claude_output.get("skip", [])}
        # Reorder candidates to match Claude's ranking; append any Claude didn't mention
        ordered  = [c for sym in claude_order for c in candidates if c['Symbol'] == sym]
        rest     = [c for c in candidates if c['Symbol'] not in set(claude_order)]
        rest.sort(key=lambda c: c['Symbol'] in skip_map)   # stable: unflagged first, score order kept
        top_picks = (ordered + rest)[:TOP_PICKS]
    else:
        top_picks = candidates[:TOP_PICKS]

    # ---- Step 6e: News + 15-min on final top picks + momentum alerts ----
    sentiment_map = {}
    confirmed_map = {}
    all_checked   = top_picks + momentum_only[:3]
    print(f"\nRunning post-scan checks on {len(all_checked)} picks ({len(top_picks)} quality + {min(len(momentum_only),3)} momentum)...")
    for pick in all_checked:
        sym = pick['Symbol']
        if NEWS_SENTIMENT:
            ns, nl, nh = get_news_sentiment(sym)
            sentiment_map[sym] = (ns, nl, nh)
            print(f"  📰 {sym} news: {nl} (score {ns:+d})")
            time.sleep(0.3)
        # Skip 15-min for momentum alerts — they're already in motion
        if CHECK_15MIN and not pick.get('MomentumAlert'):
            ok, reason = passes_15min_check(sym, pick['SignalClose'])
            confirmed_map[sym] = (ok, reason)
            print(f"  {'✅' if ok else '❌'} {sym} 15m: {reason}")
            time.sleep(0.5)

    # ---- Step 7: Log picks ----
    log_picks(top_picks, confirmed_map, sentiment_map)

    # ---- Step 8: Telegram alerts ----

    # Market summary — include Claude's market read and confidence
    market_read  = claude_output.get("market_read", "") if claude_output else ""
    conf_label   = (
        f"{claude_output.get('overall_confidence','').upper()} — {claude_output.get('confidence_reason','')}"
        if claude_output else "N/A (Claude disabled)"
    )
    claude_summary = f"\n🧠 {market_read}\n🎯 Confidence: {conf_label}" if market_read else ""

    send_telegram(
        f"📊 US PRO SCAN — {datetime.now().strftime('%d %b %Y %H:%M')}\n"
        f"{'='*34}\n"
        f"S&P    : {regime_label}\n"
        f"VIX    : {vix_label}\n"
        f"Breadth: {breadth_label} ({breadth}%)\n"
        f"Hot    : {hot_str}\n"
        f"Portfolio: {pos_str} | Heat: {total_heat:.0%}\n"
        f"Universe : {len(all_stocks)} stocks scanned\n"
        f"Open signals: {len(open_signals)} (not re-sent)\n"
        f"Quality  : {len(regular_picks)} new setups | Momentum: {len(momentum_only)} alerts"
        f"{claude_summary}"
    )

    # --- Quality picks (Claude-ranked) ---
    for pick in top_picks:
        sym = pick['Symbol']
        rr  = round(pick['Reward$'] / pick['Risk$'], 1) if pick['Risk$'] > 0 else 0

        ns, nl, headlines = sentiment_map.get(sym, (0, "N/A", []))
        news_emoji = "📰✅" if ns >= 2 else "📰⚠️" if ns <= -2 else "📰"
        news_block = f"{news_emoji} News   : {nl}"
        if headlines:
            news_block += f"\n  → {headlines[0][:60]}"

        ok15, reason15 = confirmed_map.get(sym, (True, "Not checked"))
        conf_block = f"{'✅' if ok15 else '⚠️'} 15m    : {reason15}"

        # Claude conviction block
        c_pick = claude_picks_map.get(sym, {})
        if c_pick:
            icon = {"high": "🟢", "medium": "🟡", "low": "🔴"}.get(c_pick.get("conviction",""), "⚪")
            claude_block = f"\n🧠 {icon} {c_pick.get('conviction','').upper()}: {c_pick.get('reason','')}"
        else:
            claude_block = ""

        news_warn = "\n⚠️ NEGATIVE NEWS — review headlines before entering" if ns <= -2 else ""
        ext_warn  = f"\n{pick['Extension']}" if pick['Extension'].startswith("⚠️") else ""   # already has its ⚠️
        caution   = f"\n⚠️ Claude caution: {skip_map[sym]}" if sym in skip_map else ""
        # The size already includes the regime/VIX cut — say so, so it isn't reduced twice
        size_mult = effective_risk / RISK_PER_TRADE
        size_note = (f"\nℹ️ Size already cut to ×{size_mult:g} ({regime} market"
                     f"{', high VIX' if vix > 25 else ''}) — buy the quantity shown"
                     if size_mult < 1 else "")

        msg = (
            f"{'='*34}\n"
            f"🚀 {sym}  [{pick['Sector']}]\n"
            f"Setup   : {pick['Setup']}\n"
            f"Score   : {pick['Score']}"
            f"{claude_block}\n"
            f"RVOL    : {pick['RVOL']}x | RSI: {pick['RSI']} | Move: {pick['Move3d']}\n"
            f"Candle  : {pick['Candle']}\n"
            f"MACD    : {pick['MACD']}\n"
            f"OBV     : {pick['OBV']}\n"
            f"ADX     : {pick['ADX']}\n"
            f"Squeeze : {pick['Squeeze']}\n"
            f"Extension: {pick['Extension']}\n"
            f"Sector Mom: 1D {pick['SectorDay']} | 1W {pick['SectorWeek']}\n"
            f"{news_block}\n"
            f"{conf_block}\n"
            f"Entry   : ${pick['Entry']} (signal close ${pick['SignalClose']})\n"
            f"Stop    : ${pick['Stop']}\n"
            f"Target  : ${pick['Target']}\n"
            f"👉 BUY  : {pick['Size']} shares ≈ ${int(pick['Invested']):,} ({pick['AcctPct']}% of capital)\n"
            f"Max loss: ${int(pick['Risk$']):,} if the stop is hit\n"
            f"Reward  : ${int(pick['Reward$']):,} at target (1:{rr})\n"
            f"Max hold: {MAX_HOLD_DAYS} days — sell if neither stop nor target hit"
            f"{size_note}"
            f"{caution}"
            f"{news_warn}"
            f"{ext_warn}\n"
            f"{'='*34}"
        )
        send_telegram(msg)
        time.sleep(0.5)

    # --- Claude-flagged candidates that didn't make the cut ---
    sent     = {p['Symbol'] for p in top_picks}
    left_out = [(sym, why) for sym, why in skip_map.items() if sym not in sent]
    if left_out:
        skip_lines = "\n".join(f"  • {sym}: {why}" for sym, why in left_out)
        send_telegram(f"⚠️ Claude flagged — not sent (lower priority):\n{skip_lines}")
        time.sleep(0.3)

    # --- Momentum-only alerts (clearly labeled higher-risk) ---
    for pick in momentum_only[:3]:
        sym = pick['Symbol']
        rr  = round(pick['Reward$'] / pick['Risk$'], 1) if pick['Risk$'] > 0 else 0

        ns, nl, headlines = sentiment_map.get(sym, (0, "N/A", []))
        news_emoji = "📰✅" if ns >= 2 else "📰⚠️" if ns <= -2 else "📰"
        news_block = f"{news_emoji} News: {nl}"
        if headlines:
            news_block += f"\n  → {headlines[0][:60]}"
        news_warn = "\n⚠️ NEGATIVE NEWS — review before entering" if ns <= -2 else ""
        # Momentum alerts are below the quality bar: buy half the normal quantity
        half      = max(pick['Size'] // 2, 1)
        half_risk = pick['Risk$'] * half / pick['Size'] if pick['Size'] else 0

        msg = (
            f"{'='*34}\n"
            f"⚡ MOMENTUM ALERT — {sym}  [{pick['Sector']}]\n"
            f"⚠️ Below quality threshold — HIGHER RISK / SMALLER SIZE\n"
            f"{'='*34}\n"
            f"Setup    : {pick['Setup']}\n"
            f"Score    : {pick['Score']} (quality bar: {active_threshold})\n"
            f"RVOL     : {pick['RVOL']}x | RSI: {pick['RSI']} | Move: {pick['Move3d']}\n"
            f"Extension: {pick['Extension']}\n"
            f"Sector Mom: 1D {pick['SectorDay']} | 1W {pick['SectorWeek']}\n"
            f"{news_block}\n"
            f"Entry   : ${pick['Entry']}\n"
            f"Stop    : ${pick['Stop']}\n"
            f"Target  : ${pick['Target']}\n"
            f"👉 BUY  : {half} shares ≈ ${int(half * pick['Entry']):,} (half size — momentum alert)\n"
            f"Max loss: ${int(half_risk):,} if the stop is hit | RR 1:{rr}\n"
            f"Max hold: {MAX_HOLD_DAYS} days — sell if neither stop nor target hit"
            f"{news_warn}\n"
            f"{'='*34}"
        )
        send_telegram(msg)
        time.sleep(0.5)

# =========================================
# RUN
# =========================================

def is_market_hours():
    now_utc  = datetime.utcnow()
    if now_utc.weekday() > 4:
        return False
    time_val = now_utc.hour * 60 + now_utc.minute
    return (12 * 60) <= time_val <= (21 * 60 + 30)

if __name__ == "__main__":
    # NOTE: this used to self-loop every 30 min inside a single process until market
    # close. Combined with the workflow's 5 separate cron triggers spread across the
    # day, the FIRST trigger's loop already covered the entire trading day by itself
    # -- so each subsequent cron trigger started a redundant, fully-overlapping second
    # (third, fourth...) copy of the same day-long loop. That's very likely the source
    # of duplicate Telegram alerts, ~5x the intended Yahoo Finance API load, and the
    # trade_log.csv git-push races seen in practice (multiple overlapping processes
    # committing around the same time). Scheduling now lives ENTIRELY in the 5 cron
    # entries in .github/workflows/run_agent.yml -- this script does exactly one
    # scan-and-exit per invocation.
    print("🚀 US Professional Swing Trading Agent")
    print(f"Started at {datetime.utcnow().strftime('%H:%M UTC')}")

    if is_market_hours():
        run_agent()
    else:
        print("Outside market hours — skipping this run.")

    print("✅ Done.")
